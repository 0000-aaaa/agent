import json
import sqlite3
from contextlib import closing
from datetime import datetime, time
from types import SimpleNamespace

import pytest
from openai import OpenAIError
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessage

from assignment_agent.agent.chat import ChatAgent, ChatReply, ChatTurn
from assignment_agent.agent.runtime import DEEPSEEK_MODEL, ToolRuntime
from assignment_agent.domain.models import TZ, Draft
from assignment_agent.domain.undo import requests_undo
from assignment_agent.extensions.skills.loader import NOTICE_IMPORT
from assignment_agent.storage.sqlite import TaskStore
from assignment_agent.tools.chat import ChatTools

NOW = datetime(2026, 12, 4, 17, tzinfo=TZ)
DUE = "2026-12-05T20:00:00+08:00"


@pytest.fixture
def store(tmp_path):
    return TaskStore(tmp_path / "chat.sqlite3")


def dispatch(tools, name, **args):
    return tools.registry.dispatch(name, json.dumps(args, ensure_ascii=False))


def test_chat_tools_change_and_restore_the_same_row(store):
    tools = ChatTools(store, NOW, time(18), 120, evidence=("数据库实验一明晚八点交",))
    new = {"course": "数据库", "title": "实验一", "deadline": DUE, "deadline_quote": "明晚八点"}
    _, created = dispatch(tools, "create_assignment", **new)
    assert created.changed
    [original] = store.list_tasks()
    assert original.estimated_minutes == 60
    archived = dispatch(tools, "delete_assignment", task_id=original.id)[1]
    assert archived.changed and not store.list_tasks()
    assert dispatch(tools, "get_study_plan")[0]["sessions"] == []
    assert dispatch(tools, "create_assignment", **new)[0]["error"] == "conflict"
    new_turn = ChatTools(store, NOW, time(18), 120)
    assert (
        dispatch(new_turn, "restore_assignment", task_id=original.id)[0]["error"]
        == "lookup_required"
    )
    page, _ = dispatch(new_turn, "search_assignments", task_id=original.id, status="archived")
    assert page["assignments"][0]["archived"]
    assert dispatch(new_turn, "restore_assignment", task_id=original.id)[1].changed
    assert dispatch(
        new_turn, "update_assignment", task_id=original.id, title="新名称", completed=True
    )[1].changed
    [updated] = store.list_tasks()
    assert (updated.id, updated.title, updated.completed) == (original.id, "新名称", True)
    assert updated.deadline == original.deadline
    assert dispatch(new_turn, "get_study_plan")[0]["sessions"] == []
    assert dispatch(new_turn, "update_assignment", task_id=original.id, completed=False)[1].changed
    assert dispatch(new_turn, "get_study_plan")[0]["session_count"] == 1


def test_chat_rejects_bad_arguments_and_stale_observations(store):
    original = store.save(Draft("create", "数据库", "实验一", datetime.fromisoformat(DUE), 60))
    tools = ChatTools(store, NOW, time(18), 120)
    assert (
        dispatch(tools, "update_assignment", task_id=original.id, completed=True)[0]["error"]
        == "lookup_required"
    )
    dispatch(tools, "find_assignment", course=original.course, title=original.title)
    for bad_deadline in ("明晚", "2026-12-06T21:00:00", 1796472000):
        assert (
            dispatch(tools, "update_assignment", task_id=original.id, deadline=bad_deadline)[0][
                "error"
            ]
            == "invalid_arguments"
        )
    store.update(original, title="其他会话的新标题")
    assert dispatch(tools, "delete_assignment", task_id=original.id)[0]["error"] == "conflict"
    assert store.list_tasks()[0].title == "其他会话的新标题"


def test_legacy_database_upgrades_without_losing_records(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE tasks(
            id INTEGER PRIMARY KEY, course TEXT, title TEXT, course_key TEXT, title_key TEXT,
            deadline TEXT, estimated_minutes INTEGER, completed INTEGER, version INTEGER,
            UNIQUE(course_key, title_key)
        )""")
        db.execute("INSERT INTO tasks VALUES (17, 'CS', 'Lab', 'cs', 'lab', ?, 40, 1, 3)", (DUE,))
    store = TaskStore(path)
    [existing] = store.list_tasks()
    assert existing.content is None
    assert (existing.id, existing.completed, existing.version, existing.archived) == (
        17,
        True,
        3,
        False,
    )
    store.update(existing, archived=True)
    reopened = TaskStore(path)
    assert not reopened.list_tasks()
    [archived] = reopened.search(course=None, keyword=None, status="archived", limit=1)
    assert archived.id == 17 and archived.archived


def test_committed_write_is_reported_when_model_fails_before_reply(store, monkeypatch):
    runtime = ToolRuntime(api_key="mock-key", model=DEEPSEEK_MODEL)
    agent = ChatAgent(runtime, store)
    seen = []

    def fake_create(**kwargs):
        messages = kwargs["messages"]
        seen.append(list(messages))
        if messages[-1]["role"] == "tool":
            assert messages[-1]["tool_call_id"] == "new_task"
            assert json.loads(messages[-1]["content"])["changed"]
            raise OpenAIError("mock error")
        output = ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "new_task",
                        "type": "function",
                        "function": {
                            "name": "create_assignment",
                            "arguments": json.dumps(
                                {
                                    "course": "CS",
                                    "title": "Lab",
                                    "deadline": DUE,
                                    "deadline_quote": "明晚八点",
                                }
                            ),
                        },
                    }
                ],
            }
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=output)])

    monkeypatch.setattr(runtime.client.chat.completions, "create", fake_create)
    reply = agent.respond(
        "加一个作业，明晚八点交",
        [ChatTurn("刚才聊了什么", agent._incomplete("没连上", ()))],
        now=NOW,
        daily_start=time(18),
        daily_minutes=120,
        request_id="once",
    )
    assert "模型调用失败" in reply.message and "已写入" in reply.message
    assert "mock error" not in reply.message
    assert len(seen) == 2 and seen[0][-2]["role"] == "assistant"
    assert reply.tool_events[0].changed and store.list_tasks()[0].title == "Lab"
    [receipt] = TaskStore(store.path).receipts(request_id="once")
    assert receipt.before is None and receipt.after.title == "Lab"
    replay = agent.respond(
        "加一个作业，明晚八点交",
        [],
        now=NOW,
        daily_start=time(18),
        daily_minutes=120,
        request_id="once",
    )
    assert replay.receipts == (receipt,) and len(seen) == 2


def test_new_deadline_must_quote_the_users_clock_time(store):
    evidence = ("数据库实验一后天晚上交，有一点难", "九点", "周一12点交")
    tools = ChatTools(store, NOW, time(18), 120, evidence=evidence)
    nine_pm = "2026-12-06T21:00:00+08:00"

    def create(deadline=nine_pm, **quote):
        args = {"course": "数据库", "title": "实验一", "deadline": deadline, **quote}
        return dispatch(tools, "create_assignment", **args)[0]

    for quote in ({}, {"deadline_quote": "后天晚上"}):
        assert create(**quote)["error"] == "deadline_time_unconfirmed"
    assert create(deadline_quote="一点")["error"] == "deadline_time_mismatch"
    late = create(deadline="2026-12-06T23:59:00+08:00", deadline_quote="九点")
    assert late["error"] == "deadline_time_mismatch"
    for quote in ("后天晚上九点", "难九点"):
        assert create(deadline_quote=quote)["error"] == "deadline_quote_not_verbatim"
    two_am = create(deadline="2026-12-07T02:00:00+08:00", deadline_quote="2点")
    assert two_am["error"] == "deadline_quote_not_verbatim"
    assert not store.list_tasks()
    assert create(deadline_quote="九点")["changed"]
    [task] = store.list_tasks()

    def move(**fields):
        return dispatch(tools, "update_assignment", task_id=task.id, **fields)

    assert move(title="实验一报告")[1].changed
    assert move(deadline="2026-12-07T21:00:00+08:00")[1].changed
    assert move(deadline="2026-12-07T20:00:00+08:00")[0]["error"] == "deadline_time_unconfirmed"


def test_assistant_proposal_counts_only_when_the_user_simply_agrees(store):
    settings = {"now": NOW, "daily_start": time(18), "daily_minutes": 120}

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            args = {
                "course": "数据库",
                "title": "实验二",
                "deadline": "2026-12-06T23:59:00+08:00",
                "deadline_quote": "23:59",
            }
            _, event = registry.dispatch("create_assignment", json.dumps(args))
            return "处理完毕", (event,)

    agent = ChatAgent(FakeRuntime(), store)
    asked = [ChatTurn("数据库实验二周末交", ChatReply("周末几点？可以先按周日 23:59 记录。"))]
    unsure = agent.respond("不确定，你看着办", asked, **settings)
    assert unsure.tool_events[0].error_code == "deadline_quote_not_verbatim"
    echoed = ChatReply("通知里写着周日 23:59 截止。", skills=(NOTICE_IMPORT.title,))
    from_notice = agent.respond("好的", [ChatTurn("看看数据库通知", echoed)], **settings)
    assert from_notice.tool_events[0].error_code == "deadline_quote_not_verbatim"
    assert not store.list_tasks()
    assert agent.respond("好的", asked, **settings).receipts


def test_runtime_accumulates_usage_across_requests(store, monkeypatch):
    runtime = ToolRuntime(api_key="mock-key", model=DEEPSEEK_MODEL)
    replies = iter(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "plan",
                        "type": "function",
                        "function": {"name": "get_study_plan", "arguments": "{}"},
                    }
                ],
            },
            {"role": "assistant", "content": "没有作业"},
        ]
    )

    def fake_create(**_kwargs):
        message = ChatCompletionMessage.model_validate(next(replies))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=CompletionUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        )

    monkeypatch.setattr(runtime.client.chat.completions, "create", fake_create)
    registry = ChatTools(store, NOW, time(18), 120).registry
    answer, events = runtime.run(
        [{"role": "user", "content": "看计划"}], registry, max_rounds=2, max_calls=2
    )
    assert answer == "没有作业" and [event.name for event in events] == ["get_study_plan"]
    usage = runtime.usage
    assert (usage.requests, usage.prompt_tokens, usage.completion_tokens) == (2, 200, 40)


def test_model_can_choose_real_id_from_current_turn_but_cannot_guess_id(store):
    a = store.save(Draft("create", "数据库", "实验一", datetime.fromisoformat(DUE), 60))
    b = store.save(Draft("create", "计网", "实验一", datetime.fromisoformat(DUE), 60))
    tools = ChatTools(store, NOW, time(18), 120)
    assert dispatch(tools, "delete_assignment", task_id=b.id)[0]["error"] == "lookup_required"
    page, _ = dispatch(tools, "search_assignments", keyword="实验一")
    assert {row["task_id"] for row in page["assignments"]} == {a.id, b.id}
    assert dispatch(tools, "delete_assignment", task_id=999)[0]["error"] == "lookup_required"
    assert dispatch(tools, "delete_assignment", task_id=b.id)[1].changed
    assert store.list_tasks() == [a]


def test_undo_restores_fields_and_keeps_audit_history(store):
    a = store.save(Draft("create", "AI Agent", "原名", datetime.fromisoformat(DUE), 60))
    store.update(a, title="新名", completed=True, request_id="change")
    [change] = store.receipts(request_id="change")
    tools = ChatTools(
        store, NOW, time(18), 120, undo_allowed=True, undo_expected_id=change.id, request_id="undo"
    )
    assert requests_undo("请帮我撤销最近一次修改")
    assert not requests_undo("把这份作业撤销完成")
    assert not requests_undo("怎么撤销最近一次修改？")
    assert dispatch(tools, "undo_last_change")[1].changed
    [restored] = store.list_tasks()
    assert (restored.id, restored.title, restored.completed, restored.version) == (
        a.id,
        "原名",
        False,
        3,
    )
    [undo, original] = store.receipts(limit=2)
    assert undo.undo_of == original.id and original.undone
    assert "新名 → 原名" in undo.summary
    assert dispatch(tools, "undo_last_change")[0]["error"] == "undo_not_requested"


def test_undo_refuses_to_change_another_sessions_newer_operation(store):
    a = store.save(Draft("create", "AI Agent", "原名", datetime.fromisoformat(DUE), 60))
    [last] = store.receipts()
    store.update(a, title="另一窗口的修改")
    tools = ChatTools(store, NOW, time(18), 120, undo_allowed=True, undo_expected_id=last.id)
    assert dispatch(tools, "undo_last_change")[0]["error"] == "conflict"
    assert store.list_tasks()[0].title == "另一窗口的修改"


def test_failed_receipt_insert_rolls_back_task_write(store):
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("""CREATE TRIGGER reject_receipt BEFORE INSERT ON operations
                      BEGIN SELECT RAISE(ABORT, 'no receipt'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        store.save(Draft("create", "AI Agent", "原名", datetime.fromisoformat(DUE), 60))
    assert not store.list_tasks() and not store.receipts()


def test_undo_latest_can_walk_back_versioned_operations(store):
    a = store.save(Draft("create", "AI Agent", "原名", datetime.fromisoformat(DUE), 60))
    b = store.update(a, title="新名")
    store.update(b, estimated_minutes=90)
    for action in ("update", "update", "create"):
        expected = store.latest_undoable_id()
        receipt = store.undo_latest(request_id=None, expected_id=expected)
        assert next(row for row in store.receipts() if row.id == receipt.undo_of).action == action
    assert not store.list_tasks()
    [archived] = store.search(course=None, keyword=None, status="archived", limit=1)
    assert (archived.id, archived.title, archived.estimated_minutes) == (a.id, "原名", 60)
