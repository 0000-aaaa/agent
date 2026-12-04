import json
from datetime import datetime
from types import SimpleNamespace

import pytest
from openai import OpenAIError
from openai.types.chat import ChatCompletionMessage

from assignment_agent.agent.parsers import MAX_TOOL_ROUNDS, OnlineParser, ParseError
from assignment_agent.agent.runtime import DEEPSEEK_MODEL
from assignment_agent.domain.models import TZ, Draft
from assignment_agent.storage.sqlite import TaskStore
from assignment_agent.tools.preview import AssignmentTools

NOW = datetime(2026, 12, 4, 17, tzinfo=TZ)


@pytest.fixture
def parser(tmp_path):
    store = TaskStore(tmp_path / "model.sqlite3")
    return OnlineParser(
        api_key="not-a-real-key", model=DEEPSEEK_MODEL, tools=AssignmentTools(store)
    )


def respond(parser, monkeypatch, *messages, progress=None):
    seen = []
    responses = iter(messages)

    def fake_create(**kwargs):
        seen.append({**kwargs, "messages": list(kwargs["messages"])})
        if progress is not None:
            seen[-1]["progress"] = list(progress)
        message = next(responses)
        if not isinstance(message, ChatCompletionMessage):
            message = ChatCompletionMessage(role="assistant", content=message)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(parser.client.chat.completions, "create", fake_create)
    return seen


def tool_message(*calls, reasoning_content=None):
    return ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "reasoning_content": reasoning_content,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
                for call_id, name, arguments in calls
            ],
        }
    )


def test_online_model_adapter_parses_structured_response(parser, monkeypatch):
    expected = {
        "action": "create",
        "course": "微积分",
        "title": "习题五",
        "deadline": "2026-12-05T20:00:00+08:00",
        "estimated_minutes": 120,
    }
    requests = respond(parser, monkeypatch, json.dumps(expected))
    analysis = parser.parse("微积分的习题五明天交，预计两小时", "明晚八点", NOW)
    result = analysis.fields
    assert result.deadline == datetime(2026, 12, 5, 20, tzinfo=TZ)
    assert result.estimated_minutes == 120
    [request] = requests
    assert request["model"] == DEEPSEEK_MODEL
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert request["tool_choice"] == "auto"
    assert {tool["function"]["name"] for tool in request["tools"]} == {
        "find_assignment",
        "list_course_assignments",
    }
    payload = json.loads(request["messages"][1]["content"])
    assert payload["clarification"] == "明晚八点"
    assert payload["reference_time"] == "2026-12-04T17:00:00+08:00"
    assert not analysis.tool_events


def test_model_tools_are_executed_and_results_returned_in_order(parser, monkeypatch):
    store = parser.tools.store
    store.save(Draft("create", "微积分", "习题五：积分应用", NOW, 30))
    progress = []
    calls = respond(
        parser,
        monkeypatch,
        tool_message(("call_1", "find_assignment", '{"course":"微积分","title":"习题五"}')),
        tool_message(
            ("call_2", "list_course_assignments", '{"course":"微积分"}'), reasoning_content="r"
        ),
        '{"action":"reschedule","course":"微积分","title":"习题五：积分应用",'
        '"deadline":"2026-12-06T21:00:00+08:00"}',
        progress=progress,
    )
    analysis = parser.parse(
        "微积分习题五延期到后天晚上九点", "", NOW, on_tool_progress=progress.append
    )
    assert analysis.fields.title == "习题五：积分应用"
    assert [event.name for event in analysis.tool_events] == [
        "find_assignment",
        "list_course_assignments",
    ]
    assert calls[1]["messages"][2]["tool_calls"][0]["id"] == "call_1"
    assert calls[1]["messages"][3]["tool_call_id"] == "call_1"
    assert json.loads(calls[1]["messages"][3]["content"]) == {"assignment": None}
    latest = calls[2]["messages"]
    assert latest[-2]["reasoning_content"] == "r"
    assert latest[-1]["tool_call_id"] == "call_2"
    assert json.loads(latest[-1]["content"]) == {"titles": ["习题五：积分应用"], "truncated": False}
    assert [(item.step, item.summary is None) for item in progress] == [
        (1, True),
        (1, False),
        (2, True),
        (2, False),
    ]
    assert calls[0]["progress"] == []
    assert calls[1]["progress"] == progress[:2]
    assert calls[2]["progress"] == progress
    assert all(item.elapsed_ms >= 0 for item in progress[1::2])
    assert store.list_tasks()[0].deadline == NOW


def test_unknown_and_malformed_calls_never_reach_store(parser, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid calls must not query or write")

    for method in ("find", "list_pending_for_course", "save", "complete"):
        monkeypatch.setattr(parser.tools.store, method, forbidden)
    requests = respond(
        parser,
        monkeypatch,
        tool_message(
            ("call_1", "save", '{"course":"微积分"}'),
            ("call_2", "find_assignment", '{"course":"微积分","title":"习题五","typo":1}'),
            ("call_3", "list_course_assignments", "{"),
        ),
        '{"action":"unknown"}',
    )
    parser.parse("无关通知", "", NOW)
    results = requests[-1]["messages"][-3:]
    assert [msg["tool_call_id"] for msg in results] == ["call_1", "call_2", "call_3"]
    assert [json.loads(msg["content"])["error"] for msg in results] == [
        "unknown_tool",
        "invalid_arguments",
        "invalid_arguments",
    ]


def test_tool_round_limit_requires_a_final_response(parser, monkeypatch):
    requests = respond(
        parser,
        monkeypatch,
        *(
            tool_message((f"call_{i}", "list_course_assignments", '{"course":"微积分"}'))
            for i in range(MAX_TOOL_ROUNDS + 1)
        ),
    )
    with pytest.raises(ParseError, match="工具调用次数已达上限"):
        parser.parse("测试通知", "", NOW)
    assert [request["tool_choice"] for request in requests] == ["auto"] * MAX_TOOL_ROUNDS + ["none"]


def test_course_tool_only_lists_pending_titles_and_caps_results(parser):
    store = parser.tools.store
    for i in range(7):
        store.save(Draft("create", "微积分", f"习题{i}", NOW, 30))
    store.complete(store.find("微积分", "习题0").id)
    store.save(Draft("create", "高等代数", "习题0", NOW, 30))
    result, _ = parser.tools.registry.dispatch("list_course_assignments", '{"course":"微积分"}')
    assert result == {"titles": [f"习题{i}" for i in range(1, 6)], "truncated": True}


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        '{"action":"delete"}',
        '{"action":"create","deadline":"2026-12-05T20:00:00"}',
        '{"action":"create","deadline":1796472000}',
        '{"action":"create","estimated_minutes":"120"}',
        '{"action":"create","estimated_minutes":0}',
        None,
    ],
)
def test_invalid_model_output_is_rejected(parser, monkeypatch, content):
    respond(parser, monkeypatch, content)
    with pytest.raises(ParseError, match="未返回有效"):
        parser.parse("测试通知", "", NOW)


def test_model_service_failure_is_reported_without_private_details(parser, monkeypatch):
    def fail(**_kwargs):
        raise OpenAIError("raw provider error")

    monkeypatch.setattr(parser.client.chat.completions, "create", fail)
    with pytest.raises(ParseError, match="模型调用失败") as error:
        parser.parse("测试通知", "", NOW)
    assert "raw provider error" not in str(error.value)
