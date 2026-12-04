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
        "帮我找 Bob's 课程里关于搜索资料的文档，也看看 Alice's",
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
        "老师说'上网找 #1 的复习资料'，这是什么意思",
        "看下 Bob's 作业，不要上网搜索，只看 Alice's 笔记，上网找复习资料",
        "能不能联网？我只是查一下作业",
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


def test_pending_study_search_carries_over_after_disambiguation_and_respects_cancel(
    store, monkeypatch
):
    first = insert(store, content="复习 PostgreSQL 窗口函数")
    store.save(Draft("create", "计算机网络", "实验一", NOW, 60, content="TCP 拥塞控制"))
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "fake-search-key")

    async def call(params, name, args, **kwargs):
        return {
            "results": [{"title": "PostgreSQL Docs", "url": "https://www.postgresql.org/docs/"}]
        }

    monkeypatch.setattr(web_search, "call_stdio_tool", call)

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            user_text = messages[-1]["content"]
            if user_text == "上网找实验一的复习资料":
                _, loaded = registry.dispatch(LOAD_TOOL, LOAD_STUDY)
                _, searched = registry.dispatch("search_assignments", '{"keyword":"实验一"}')
                return "是数据库系统还是计算机网络的实验一？", (loaded, searched)
            if user_text == "数据库那份":
                assert "尚未完成的联网复习资料检索" in messages[0]["content"]
                _, loaded = registry.dispatch(LOAD_TOOL, LOAD_STUDY)
                registry.dispatch("search_assignments", '{"course":"数据库"}')
                _, read = registry.dispatch(READ_TOOL, json.dumps({"task_id": first.id}))
                _, searched = registry.dispatch(SEARCH_TOOL, '{"query":"PostgreSQL 窗口函数"}')
                return "资料 1 可供复习。", (loaded, read, searched)
            _, plan = registry.dispatch("get_study_plan", "{}")
            return "以下是你的计划。", (plan,)

    agent = ChatAgent(FakeRuntime(), store)
    first_reply = agent.respond("上网找实验一的复习资料", [], **SCHEDULE)
    turn1 = ChatTurn("上网找实验一的复习资料", first_reply)
    followup = agent.respond("数据库那份", [turn1], **SCHEDULE)
    assert followup.references and followup.references[0].url == "https://www.postgresql.org/docs/"

    topic_change = agent.respond("算了，看看我的学习计划", [turn1], **SCHEDULE)
    assert not topic_change.references and "本轮没有联网" not in topic_change.message

    # Switching to notices or loading another skill on a direct search request keeps boundaries tight.
    class PivotRuntime:
        def run(self, messages, registry, **kwargs):
            if "通知" in messages[-1]["content"]:
                registry.dispatch(LOAD_TOOL, '{"skill_id":"notice-import"}')
                blocked = registry.dispatch(LOAD_TOOL, LOAD_STUDY)[0]
                assert blocked["error"] == "search_not_requested"
                return "已查通知。", ()
            registry.dispatch(LOAD_TOOL, '{"skill_id":"weekly-risk"}')
            return "本周风险较低。", ()

    ChatAgent(PivotRuntime(), store).respond("算了，查计算机网络最近的通知", [turn1], **SCHEDULE)
    skipped = ChatAgent(PivotRuntime(), store).respond(
        "上网找数据库实验的复习资料，顺便看看这周有没有风险", [], **SCHEDULE
    )
    assert skipped.message.startswith("本轮没有联网。")

    from assignment_agent.extensions.skills.study_intent import permits_content_edit

    assert permits_content_edit("不要删除；把作业内容设为复习SQL")

    missing_turn = ChatTurn(
        "上网找数据库实验一的复习资料",
        ChatReply(
            "请先补充内容",
            (
                ToolEvent("search_assignments", "返回 1 项"),
                ToolEvent(READ_TOOL, "缺少内容", error_code="content_required"),
            ),
        ),
    )
    from assignment_agent.agent.chat import has_pending_study_search

    assert not has_pending_study_search(missing_turn)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://localhost/admin",
        "http://127.0.0.1:8080/secret",
        "http://127.1/admin",
        "http://0177.0.0.1/admin",
        "http://0x7f.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data",
        "http://169.254.43518/latest/meta-data",
        "http://192.168.1.1/router",
        "http://[::1]/local",
        "http://[::ffff:127.0.0.1]/local",
        "http://[64:ff9b::127.0.0.1]/admin",
        "http://224.0.0.1/",
        "http://127.0.0.1\\example.com/admin",
        "http://example.com:99999/bad-port",
        "http://example.com/\x7fdel",
        "http://foo..bar/empty-label",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://localhost.localdomain/local",
        "http://router.home.arpa/",
        "http://[2606:4700:4700::1111%25eth0]/",
        "http://example.com../",
        "http://example.com:0/",
        "http://intranet/docs",
    ],
)
def test_private_and_loopback_urls_are_rejected(bad_url):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        web_search.Reference(title="Bad", url=bad_url)


def test_web_search_provider_handles_http_network_and_format_errors(monkeypatch):
    def http_error(url, **kwargs):
        req = httpx.Request("POST", url)
        return httpx.Response(503, request=req)

    monkeypatch.setattr(web_server.httpx, "post", http_error)
    assert "HTTP 503" in (web_server.search_provider("SQL", "key").error or "")

    def network_error(url, **kwargs):
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(web_server.httpx, "post", network_error)
    assert "未能返回结果" in (web_server.search_provider("SQL", "key").error or "")

    def bad_format(url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={"unexpected": 1})

    monkeypatch.setattr(web_server.httpx, "post", bad_format)
    assert "未知格式" in (web_server.search_provider("SQL", "key").error or "")


def test_real_web_mcp_stdio_roundtrip_without_external_network():
    import asyncio
    import sys

    from mcp import StdioServerParameters

    from assignment_agent.extensions.mcp.transport import call_stdio_tool

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "assignment_agent.extensions.mcp.web_server"],
        env={web_search.API_KEY_ENV: ""},
    )
    payload = asyncio.run(
        call_stdio_tool(params, "search_learning_resources", {"query": "SQL"}, timeout=8)
    )
    response = web_search.SearchResponse.model_validate(payload)
    assert response.results == [] and response.error is not None
