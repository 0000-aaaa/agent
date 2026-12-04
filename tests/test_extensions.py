from datetime import datetime, time

from assignment_agent.agent.chat import ChatAgent
from assignment_agent.domain.models import TZ
from assignment_agent.extensions.mcp.client import DETAIL_TOOL, LIST_TOOL, CourseNoticeClient
from assignment_agent.extensions.mcp.importer import IMPORT_TOOL, register_notice_tools
from assignment_agent.extensions.skills.loader import NOTICE_IMPORT, WEEKLY_RISK, choose_skills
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


def test_skills_are_selected_and_query_turns_cannot_write(tmp_path):
    store = TaskStore(tmp_path / "skills.sqlite3")

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            self.prompt = messages[0]["content"]
            self.names = {item["function"]["name"] for item in registry.definitions()}
            assert registry.dispatch("create_assignment", "{}")[0]["error"] == "write_out_of_scope"
            return "只查询", ()

    runtime = FakeRuntime()
    agent = ChatAgent(runtime, store)
    settings = dict(now=NOW, daily_start=time(18), daily_minutes=120)
    read = agent.respond("只查数据库系统最近的通知，不要帮我导入。", [], **settings)
    assert read.skills == (NOTICE_IMPORT.title,) and NOTICE_IMPORT.title in runtime.prompt
    assert DETAIL_TOOL in runtime.names and IMPORT_TOOL not in runtime.names
    risk = agent.respond("这周哪些作业可能来不及做？", [], **settings)
    assert risk.skills == (WEEKLY_RISK.title,) and WEEKLY_RISK.title in runtime.prompt
    assert DETAIL_TOOL not in runtime.names and not store.list_tasks()
    assert choose_skills("新增数据库系统实验一，明晚八点截止") == ()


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
