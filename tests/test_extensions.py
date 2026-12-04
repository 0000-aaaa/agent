from datetime import datetime, time

from assignment_agent.agent.chat import ChatAgent
from assignment_agent.domain.models import TZ
from assignment_agent.extensions.mcp.client import DETAIL_TOOL, LIST_TOOL, CourseNoticeClient
from assignment_agent.extensions.mcp.importer import IMPORT_TOOL, register_notice_tools
from assignment_agent.extensions.skills.loader import NOTICE_IMPORT, WEEKLY_RISK, choose_skills
from assignment_agent.extensions.skills.router import LOAD_TOOL
from assignment_agent.storage.sqlite import TaskStore
from assignment_agent.tools.chat import ChatTools

NOW = datetime(2026, 12, 4, 17, tzinfo=TZ)


def test_real_stdio_import_requires_detail_and_persists_unique_source(tmp_path):
    store = TaskStore(tmp_path / "notice.sqlite3")
    client = CourseNoticeClient(NOW)
    tools = ChatTools(
        store, NOW, time(18), 120, request_id="notice", allowed_writes=frozenset({IMPORT_TOOL})
    )
    register_notice_tools(tools, client, can_import=True)
    dispatch = tools.registry.dispatch
    inputs = '{"notice_id":"db-sql-01"}'
    assert dispatch(IMPORT_TOOL, inputs)[0]["error"] == "notice_lookup_required"
    notices, _ = dispatch(LIST_TOOL, '{"course":"数据库","since":"2026-12-03"}')
    assert [notice["kind"] for notice in notices["notices"]] == [
        "assignment",
        "reschedule",
        "general",
    ]
    assert dispatch(IMPORT_TOOL, inputs)[0]["error"] == "notice_lookup_required"

    update = '{"notice_id":"db-lab-01-update"}'
    assert dispatch(DETAIL_TOOL, update)[0]["notice"]["kind"] == "reschedule"
    assert dispatch(IMPORT_TOOL, update)[0]["error"] == "not_new_assignment"
    assert not store.list_tasks()

    assert dispatch(DETAIL_TOOL, inputs)[0]["notice"]["assignment"]["title"] == "SQL 查询练习"
    assert dispatch(IMPORT_TOOL, inputs)[1].changed
    [task] = store.list_tasks()
    assert task.deadline == datetime(2026, 12, 6, 20, tzinfo=TZ) and task.estimated_minutes == 90
    reopened = TaskStore(store.path)
    assert reopened.notice_sources()[task.id].notice_id == "db-sql-01"
    assert reopened.receipts(request_id="notice")[0].after == task
    assert dispatch(IMPORT_TOOL, inputs)[0]["error"] == "already_imported"
    store.update(task, archived=True)
    assert dispatch(IMPORT_TOOL, inputs)[0]["error"] == "already_imported"
    assert not store.list_tasks()


def test_regex_routing_selects_skills_and_query_turns_cannot_write(tmp_path):
    store = TaskStore(tmp_path / "skills.sqlite3")

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            self.prompt = messages[0]["content"]
            self.names = {item["function"]["name"] for item in registry.definitions()}
            assert registry.dispatch("create_assignment", "{}")[0]["error"] == "write_out_of_scope"
            return "只查询", ()

    runtime = FakeRuntime()
    agent = ChatAgent(runtime, store, skill_routing="regex")
    settings = dict(now=NOW, daily_start=time(18), daily_minutes=120)
    read = agent.respond("只查数据库系统最近的通知，不要帮我导入。", [], **settings)
    assert read.skills == (NOTICE_IMPORT.title,) and NOTICE_IMPORT.title in runtime.prompt
    assert DETAIL_TOOL in runtime.names and IMPORT_TOOL not in runtime.names
    risk = agent.respond("这周哪些作业可能来不及做？", [], **settings)
    assert risk.skills == (WEEKLY_RISK.title,) and WEEKLY_RISK.title in runtime.prompt
    assert DETAIL_TOOL not in runtime.names and not store.list_tasks()
    assert choose_skills("新增数据库系统实验一，明晚八点截止") == ()


def test_model_routing_loads_tools_on_demand_and_scopes_writes_after_external_data(tmp_path):
    store = TaskStore(tmp_path / "router.sqlite3")
    settings = dict(now=NOW, daily_start=time(18), daily_minutes=120)

    def names(registry):
        return {item["function"]["name"] for item in registry.definitions()}

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            assert "notice-import" in messages[0]["content"] and LIST_TOOL not in names(registry)
            risk, _ = registry.dispatch(LOAD_TOOL, '{"skill_id":"weekly-risk"}')
            assert "风险" in risk["instructions"]
            assert registry.dispatch("create_assignment", "{}")[0]["error"] == "invalid_arguments"
            registry.dispatch(LOAD_TOOL, '{"skill_id":"notice-import"}')
            assert {LIST_TOOL, DETAIL_TOOL} <= names(registry)
            assert (IMPORT_TOOL in names(registry)) is self.can_import
            for name in ("create_assignment", "update_assignment", "delete_assignment"):
                assert registry.dispatch(name, "{}")[0]["error"] == "write_out_of_scope"
            web = registry.dispatch(LOAD_TOOL, '{"skill_id":"study-search"}')[0]
            assert web["error"] == "search_not_requested"
            return "已处理", ()

    runtime = FakeRuntime()
    agent = ChatAgent(runtime, store)
    runtime.can_import = False
    read = agent.respond("数据库老师最近发了啥？", [], **settings)
    assert read.skills == (WEEKLY_RISK.title, NOTICE_IMPORT.title)
    runtime.can_import = True
    assert agent.respond("看看课程群里有没有新作业，有就帮我记下来", [], **settings).skills
    assert not store.list_tasks()


def test_a_later_skill_cannot_reopen_writes_closed_by_web_content(tmp_path):
    store = TaskStore(tmp_path / "order.sqlite3")

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            assert "skill_id" in registry.dispatch(LOAD_TOOL, '{"skill_id":"study-search"}')[0]
            registry.dispatch(LOAD_TOOL, '{"skill_id":"notice-import"}')
            import_call = registry.dispatch(IMPORT_TOOL, '{"notice_id":"db-sql-01"}')[0]
            assert import_call["error"] == "write_out_of_scope"
            return "已处理", ()

    ChatAgent(FakeRuntime(), store).respond(
        "上网找数据库实验的复习资料，再查数据库通知，有新作业就帮我导入",
        [],
        now=NOW,
        daily_start=time(18),
        daily_minutes=120,
    )


def test_notice_service_failure_returns_observation(monkeypatch, tmp_path):
    client = CourseNoticeClient(NOW)

    async def fail(*_args):
        raise TimeoutError

    monkeypatch.setattr(client, "_invoke", fail)
    tools = ChatTools(TaskStore(tmp_path / "error.sqlite3"), NOW, time(18), 120)
    client.register(tools.registry)
    result, event = tools.registry.dispatch(LIST_TOOL, "{}")
    assert result == {"error": "notice_service_error"}
    assert "暂不可用" in event.summary
