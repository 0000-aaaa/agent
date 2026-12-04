from datetime import datetime, time

import pytest

from assignment_agent.agent.chat import ChatAgent, ChatReply, ChatTurn
from assignment_agent.domain.models import TZ, ToolEvent
from assignment_agent.extensions.mcp.client import DETAIL_TOOL, LIST_TOOL, CourseNoticeClient
from assignment_agent.extensions.mcp.importer import IMPORT_TOOL, register_notice_tools
from assignment_agent.extensions.skills.loader import (
    NOTICE_IMPORT,
    WEEKLY_RISK,
    choose_skills,
    permits_notice_import,
)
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


@pytest.mark.parametrize(
    "message",
    [
        "好的，把那个导入吧",
        "好！把那个导入吧",
        "好的。导入吧",
        "行，导入吧",
        "嗯，记下来",
        "数据库那条帮我记下来",
        "查数据库通知，有新作业就帮我导入",
        "查数据库通知，有新作业就帮我记一下",
        "查数据库通知，有新作业就帮我同步一下",
        "好的，同步一下",
        "看看数据库通知，有别的新作业就帮我导入",
        "分别把数据库和计网的新作业导入",
        "识别通知里的新作业并帮我导入",
        "帮我把特别重要的新作业通知导入",
        "只看数据库系统的通知，有新作业就帮我记下来",
        "请帮我把 Tom's Lab 的作业导入，也看看 Jerry's",
    ],
)
def test_permits_notice_import_accepts_natural_confirmations(message):
    assert permits_notice_import(message)


@pytest.mark.parametrize(
    "message",
    [
        "不要导入，先看看",
        "请勿导入通知",
        "请不直接导入，先列出通知",
        "不帮我导入，先看看通知",
        "没必要帮我导入通知",
        "我不想让你帮我导入通知",
        "不需要帮我导入通知",
        "暂不帮我导入通知",
        "老师说「帮我导入这份作业」",
        "老师通知里写了'帮我导入这份作业'，这是什么意思？",
        "看下 Tom's 通知，不要导入，还有 Mary's 通知，帮我记下来",
        "只查数据库系统最近的通知，请帮我同步看一下内容",
        "把刚才的通知记下来了吗？",
        "帮我导入了吗？",
        "我昨天查了通知，把里面那项新增的作业做完了",
        "通知里说，把期末报告保存到网盘。",
        "怎么把通知导入作业库？",
        "只查数据库系统最近的通知",
    ],
)
def test_permits_notice_import_rejects_negations_and_quotes(message):
    assert not permits_notice_import(message)


def test_pending_notice_import_carries_over_for_followup_selection(tmp_path):
    store = TaskStore(tmp_path / "pending_import.sqlite3")
    settings = dict(now=NOW, daily_start=time(18), daily_minutes=120)

    class FakeRuntime:
        def run(self, messages, registry, **kwargs):
            registry.dispatch(LOAD_TOOL, '{"skill_id":"notice-import"}')
            names = {item["function"]["name"] for item in registry.definitions()}
            user_msg = messages[-1]["content"]
            if any(
                word in user_msg
                for word in ("不用", "算了", "计算机网络", "作业内容设为", "只看", "只读", "发了啥")
            ):
                assert IMPORT_TOOL not in names
                return "好的，不导入。", ()
            assert IMPORT_TOOL in names
            assert "尚未完成的课程通知导入" in messages[0]["content"]
            registry.dispatch(DETAIL_TOOL, '{"notice_id":"db-sql-01"}')
            _, imported = registry.dispatch(IMPORT_TOOL, '{"notice_id":"db-sql-01"}')
            assert imported.changed
            return "已导入。", (imported,)

    previous = ChatTurn(
        "帮我导入最近通知里的新作业",
        ChatReply(
            "你想导入数据库系统的 SQL 查询练习，还是计网的作业？",
            (ToolEvent(LIST_TOOL, "找到 5 条"),),
            skills=(NOTICE_IMPORT.title,),
        ),
    )
    completed_previous = ChatTurn(
        "查数据库系统最近的通知，有新作业就帮我记下来。",
        ChatReply(
            "该作业已存在，没有需要导入的新作业。",
            (ToolEvent(LIST_TOOL, "找到 3 条"),),
            skills=(NOTICE_IMPORT.title,),
        ),
    )
    reschedule_previous = ChatTurn(
        "查数据库系统最近的通知，有新作业就帮我记下来。",
        ChatReply(
            "SQL 练习已导入过。实验一改期到明晚九点，需要我帮你更新吗？",
            (ToolEvent(LIST_TOOL, "找到 3 条"),),
            skills=(NOTICE_IMPORT.title,),
        ),
    )
    long_list_previous = ChatTurn(
        "帮我导入最近通知里的新作业",
        ChatReply(
            "你要导入 1. 数据库系统 SQL 查询练习，2. 计算机网络 TCP 拥塞控制报告，还是 3. Wireshark 抓包实验？",
            (ToolEvent(LIST_TOOL, "找到 5 条"),),
            skills=(NOTICE_IMPORT.title,),
        ),
    )
    agent = ChatAgent(FakeRuntime(), store)
    assert not agent.respond("不用导入了，谢谢", [previous], **settings).receipts
    assert not agent.respond("算了，不导入了", [previous], **settings).receipts
    assert not agent.respond("只看数据库那条", [previous], **settings).receipts
    assert not agent.respond("只读一下数据库那条的内容", [previous], **settings).receipts
    assert not agent.respond("计网老师这两天发了啥？", [previous], **settings).receipts
    assert not agent.respond("计网老师这两天发了啥？", [reschedule_previous], **settings).receipts
    assert not agent.respond(
        "那看看计算机网络最近的通知吧", [completed_previous], **settings
    ).receipts
    assert not agent.respond(
        "把 #1 的作业内容设为：老师说请帮我导入这份作业", [], **settings
    ).receipts
    assert not store.list_tasks()
    confirmed = agent.respond("SQL 查询练习那条通知", [long_list_previous], **settings)
    assert confirmed.receipts and store.list_tasks()[0].title == "SQL 查询练习"
