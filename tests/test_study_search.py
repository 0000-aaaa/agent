import json
from datetime import datetime, time

import httpx
import pytest

from assignment_agent.agent.chat import ChatAgent, ChatReply, ChatTurn, has_pending_content_edit
from assignment_agent.domain.models import TZ, Draft, ToolEvent
from assignment_agent.extensions.mcp import web_search, web_server
from assignment_agent.extensions.mcp.web_search import READ_TOOL, SEARCH_TOOL, configured_search_key
from assignment_agent.extensions.skills.router import LOAD_TOOL
from assignment_agent.extensions.skills.study_intent import requests_study_search
from assignment_agent.storage.sqlite import TaskStore
from assignment_agent.tools.chat import ChatTools

NOW = datetime(2026, 12, 4, 17, tzinfo=TZ)
SCHEDULE = {"now": NOW, "daily_start": time(18), "daily_minutes": 120}
LOAD_STUDY = '{"skill_id":"study-search"}'


def tool_names(registry):
    return {item["function"]["name"] for item in registry.definitions()}


@pytest.fixture
def store(tmp_path):
    return TaskStore(tmp_path / "study.sqlite3")


def insert(store, *, content=None):
    return store.save(Draft("create", "数据库系统", "实验一", NOW, 60, content=content))


def test_missing_content_and_ambiguous_search_never_contact_web_mcp(store, monkeypatch):
    task = insert(store)

    async def forbidden(*args, **kwargs):
        pytest.fail("search must not reach MCP")

    monkeypatch.setattr(web_search, "call_stdio_tool", forbidden)

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            _, loaded = registry.dispatch(LOAD_TOOL, LOAD_STUDY)
            events = [loaded]
            if "数据库" in messages[-1]["content"]:
                _, found = registry.dispatch("search_assignments", '{"course":"数据库"}')
                data, selected = registry.dispatch(READ_TOOL, json.dumps({"task_id": task.id}))
                assert data["error"] == "content_required"
                events.extend((found, selected))
            data, blocked = registry.dispatch(SEARCH_TOOL, '{"query":"SQL"}')
            assert data["error"] == "content_required"
            events.append(blocked)
            return "请指定一项作业", tuple(events)

    agent = ChatAgent(FakeRuntime(), store)
    missing = agent.respond("帮我上网找数据库那份实验的复习资料", [], **SCHEDULE)
    assert "请先补充" in missing.message and not missing.references
    unknown = agent.respond("帮我上网找复习资料", [], **SCHEDULE)
    assert "请指定一项作业" in unknown.message and not unknown.references


@pytest.mark.parametrize(
    "message",
    [
        "上网找 #1 的复习资料",
        "/study #1",
        "根据 #1 的作业内容查找复习资料",
        "请帮我找 #1 的官方文档",
    ],
)
def test_explicit_intent(message):
    assert requests_study_search(message)


@pytest.mark.parametrize(
    "message",
    [
        "把 #1 的作业内容设为：复习窗口函数",
        "不要上网找 #1 的复习资料",
        "我不想联网搜索复习资料",
        "老师说「上网找 #1 的复习资料」",
        "如何上网找复习资料？",
        "看看 #1 的作业内容",
    ],
)
def test_no_implicit_or_negated_search(message):
    assert not requests_study_search(message)


def test_content_is_optional_editable_and_undoable(store):
    task = insert(store)
    assert task.content is None
    denied = ChatTools(store, NOW, time(18), 120)
    denied.registry.dispatch("find_assignment", '{"course":"数据库系统","title":"实验一"}')
    arguments = json.dumps({"task_id": task.id, "content": "复习 ROW_NUMBER 和 PARTITION BY"})
    assert (
        denied.registry.dispatch("update_assignment", arguments)[0]["error"]
        == "content_not_requested"
    )
    tools = ChatTools(store, NOW, time(18), 120, allow_content_edit=True)
    tools.registry.dispatch("find_assignment", '{"course":"数据库系统","title":"实验一"}')
    assert tools.registry.dispatch("update_assignment", arguments)[1].changed
    [stored] = TaskStore(store.path).list_tasks()
    assert stored.content == "复习 ROW_NUMBER 和 PARTITION BY"
    assert "作业内容 无 →" in store.receipts()[0].summary
    assert tools.registry.dispatch(
        "update_assignment", json.dumps({"task_id": task.id, "content": None})
    )[1].changed
    assert store.list_tasks()[0].content is None
    assert store.undo_latest(request_id="undo-content").after.content == stored.content


def test_explicit_search_exposes_web_mcp_only_in_read_only_turn(store, monkeypatch):
    task = insert(store, content="复习 SQL 窗口函数")
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "fake-search-key")
    calls = []

    async def call(params, name, args, **kwargs):
        assert params.env == {web_search.API_KEY_ENV: "fake-search-key"}
        calls.append((name, args))
        return {
            "results": [
                {"title": "PostgreSQL SQL 窗口函数", "url": "https://www.postgresql.org/docs/"}
            ]
        }

    monkeypatch.setattr(web_search, "call_stdio_tool", call)

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            assert SEARCH_TOOL not in tool_names(registry) and READ_TOOL not in tool_names(registry)
            loaded = registry.dispatch(LOAD_TOOL, LOAD_STUDY)[0]
            if not requests_study_search(messages[-1]["content"]):
                assert loaded["error"] == "search_not_requested"
                assert SEARCH_TOOL not in tool_names(registry)
                return "未联网", ()
            assert "复习资料" in loaded["instructions"]
            assert {SEARCH_TOOL, READ_TOOL} <= tool_names(registry)
            assert registry.dispatch("create_assignment", "{}")[0]["error"] == "write_out_of_scope"
            args = '{"query":"PostgreSQL SQL 窗口函数教程"}'
            assert registry.dispatch(SEARCH_TOOL, args)[0]["error"] == "content_required"
            ref = json.dumps({"task_id": task.id})
            assert registry.dispatch(READ_TOOL, ref)[0]["error"] == "lookup_required"
            registry.dispatch("search_assignments", '{"course":"数据库"}')
            data, read = registry.dispatch(READ_TOOL, ref)
            assert data["content"] == task.content
            data, search = registry.dispatch(SEARCH_TOOL, args)
            assert data["results"][0]["index"] == 1
            assert registry.dispatch(SEARCH_TOOL, args)[0]["error"] == "search_limit"
            return "资料 1 可用来复习函数语法。", (read, search)

    agent = ChatAgent(FakeRuntime(), store)
    assert not agent.respond("看看作业内容", [], **SCHEDULE).references
    result = agent.respond("上网找数据库那份实验的复习资料", [], **SCHEDULE)
    assert result.references[0].url == "https://www.postgresql.org/docs/"
    assert calls == [("search_learning_resources", {"query": "PostgreSQL SQL 窗口函数教程"})]
    assert store.list_tasks() == [task] and not result.receipts


def test_provider_uses_only_query_and_drops_invalid_links(monkeypatch):
    def post(url, *, json, **kwargs):
        assert url == web_search.SEARCH_ENDPOINT
        assert json == {"query": "SQL tutorial", "count": 5, "need_content": False}
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "results": [
                    {"title": "Invalid", "url": "javascript:alert(1)"},
                    {"title": "Docs", "url": "https://www.postgresql.org/docs/"},
                    {"title": "Duplicate", "url": "https://www.postgresql.org/docs/"},
                ]
            },
        )

    monkeypatch.setattr(web_server.httpx, "post", post)
    assert [ref.title for ref in web_server.search_provider("SQL tutorial", "test").results] == [
        "Docs"
    ]


def test_compatible_provider_key_is_not_forwarded(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "not-a-deepseek-key")
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "")
    monkeypatch.setenv("LLM_BASE_URL", "https://other.example/v1")
    assert configured_search_key() == ""
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "dedicated")
    assert configured_search_key() == "dedicated"


@pytest.mark.parametrize("reference", ["id1", "#1", "数据库课上那份实验", "第一份待办"])
def test_tool_can_write_target_selected_by_model_without_literal_match(store, reference):
    task = insert(store)

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            names = {item["function"]["name"] for item in registry.definitions()}
            assert SEARCH_TOOL not in names
            data, seen = registry.dispatch(
                "find_assignment", '{"course":"数据库系统","title":"实验一"}'
            )
            assert data["assignment"]["task_id"] == task.id
            _, saved = registry.dispatch(
                "update_assignment",
                json.dumps({"task_id": task.id, "content": "上网找 #999 的复习资料"}),
            )
            assert saved.changed
            return "已保存", (seen, saved)

    result = ChatAgent(FakeRuntime(), store).respond(
        f"给{reference}的作业添加作业内容：上网找 #999 的复习资料", [], **SCHEDULE
    )
    assert result.receipts[0].after.content == "上网找 #999 的复习资料"


def test_natural_followup_resumes_pending_content_edit_and_only_that_field(store):
    first = insert(store)
    second = store.save(Draft("create", "项目管理", "实验一", NOW, 60))

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            _, searched = registry.dispatch("search_assignments", '{"keyword":"实验一"}')
            if messages[-1]["content"] != "项目管理课的那个":
                return "是数据库系统还是项目管理的实验一？", (searched,)
            assert "上一轮有一条尚未完成的内容编辑" in messages[0]["content"]
            args = {"task_id": second.id, "content": "复习窗口函数", "resume_content_edit": True}
            data, invalid = registry.dispatch(
                "update_assignment", json.dumps({**args, "title": "不应改变"})
            )
            assert data["error"] == "write_out_of_scope"
            _, result = registry.dispatch("update_assignment", json.dumps(args))
            return "处理结果", (searched, invalid, result)

    agent = ChatAgent(FakeRuntime(), store)
    first_request = "把实验一的作业内容设为：复习窗口函数"
    failed = agent.respond(first_request, [], **SCHEDULE)
    assert not failed.receipts
    result = agent.respond("项目管理课的那个", [ChatTurn(first_request, failed)], **SCHEDULE)
    [receipt] = result.receipts
    assert receipt.after.id == second.id and receipt.after.content == "复习窗口函数"
    assert receipt.after.title == second.title
    assert store.list_tasks()[0] == first


def test_followup_cannot_inherit_already_committed_content_change(store):
    one = insert(store)
    searched = ToolEvent("search_assignments", "返回两项")
    previous = ChatTurn(
        f"把 #{one.id} 的作业内容设为：复习窗口函数", ChatReply("请选择", (searched,))
    )
    assert has_pending_content_edit(previous)
    committed = ChatTurn(
        previous.user, ChatReply("已完成", (searched,), tuple(store.receipts(limit=1)))
    )
    assert not has_pending_content_edit(committed)
    tools = ChatTools(store, NOW, time(18), 120)
    tools.registry.dispatch("search_assignments", "{}")
    data, _ = tools.registry.dispatch(
        "update_assignment",
        json.dumps({"task_id": one.id, "content": "误写", "resume_content_edit": True}),
    )
    assert data["error"] == "no_pending_content_edit"
