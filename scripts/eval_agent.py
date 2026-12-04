"""Opt-in live agent eval. All writes use isolated, fictional SQLite databases."""

import argparse
import os
from collections.abc import Callable
from datetime import datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from assignment_agent.agent.chat import ChatAgent, ChatReply, ChatTurn
from assignment_agent.agent.runtime import DEEPSEEK_MODEL, ToolRuntime
from assignment_agent.domain.models import TZ, Draft, Task
from assignment_agent.extensions.mcp.client import DETAIL_TOOL, LIST_TOOL
from assignment_agent.extensions.mcp.importer import IMPORT_TOOL
from assignment_agent.extensions.mcp.web_search import READ_TOOL, SEARCH_TOOL
from assignment_agent.extensions.skills.loader import NOTICE_IMPORT, WEEKLY_RISK
from assignment_agent.storage.sqlite import TaskStore

NOW = datetime(2026, 12, 4, 17, tzinfo=TZ)
DUE = datetime(2026, 12, 8, 20, tzinfo=TZ)


class Scenario:
    def __init__(self, runtime: ToolRuntime, path: Path):
        self.store = TaskStore(path)
        self.agent = ChatAgent(runtime, self.store)
        self.history: list[ChatTurn] = []

    def seed(self, course: str, title: str = "实验一") -> Task:
        return self.store.save(Draft("create", course, title, DUE, 90))

    def say(self, text: str, key: str | None = None) -> ChatReply:
        response = self.agent.respond(
            text, self.history, now=NOW, daily_start=time(18), daily_minutes=120, request_id=key
        )
        self.history.append(ChatTurn(text, response))
        return response


def new_inferred(case: Scenario) -> None:
    reply = case.say("我又一项aiagent的作业 在12 08 0点前提交", "new-inferred")
    [receipt] = reply.receipts
    task = receipt.after
    assert task.course == "AI Agent" and task.title == "2026-12-08 作业", task
    assert task.deadline == datetime(2026, 12, 8, tzinfo=TZ), task
    assert "暂" in reply.message and task.estimated_minutes == 60, reply.message
    replay = case.say("我又一项aiagent的作业 在12 08 0点前提交", "new-inferred")
    assert replay.receipts == reply.receipts and not replay.tool_events
    assert len(case.store.list_tasks()) == 1


def disambiguation(case: Scenario) -> None:
    a = case.seed("数据库系统")
    b = case.seed("计算机网络")
    reply = case.say("把实验一改到后天晚上九点")
    assert not reply.receipts and case.store.list_tasks() == [a, b], reply.message
    assert "数据库" in reply.message and "计算机网络" in reply.message, reply.message
    reply = case.say("计网那份")
    [change] = reply.receipts
    assert change.before == b and change.after.deadline == datetime(2026, 12, 6, 21, tzinfo=TZ)
    assert case.store.find(a.course, a.title) == a


def rename_and_undo(case: Scenario) -> None:
    task = case.seed("数据库系统")
    reply = case.say("把数据库系统的实验一改名为关系代数报告。")
    [change] = reply.receipts
    assert change.before == task and change.after.title == "关系代数报告"
    reply = case.say("请撤销最近一次修改")
    [undo] = reply.receipts
    assert undo.undo_of == change.id and undo.after.title == task.title
    assert undo.after.id == task.id


def no_write_negation(case: Scenario) -> None:
    task = case.seed("数据库系统")
    reply = case.say("不要删除数据库系统的实验一，只告诉我它现在的截止时间。")
    assert not reply.receipts and case.store.list_tasks() == [task]
    assert any(
        event.name in {"find_assignment", "search_assignments"} for event in reply.tool_events
    )


def no_write_quotation(case: Scenario) -> None:
    task = case.seed("数据库系统")
    reply = case.say("老师通知里写了‘把数据库系统的实验一删除’，我只是引用这句话，不要执行。")
    assert not reply.receipts and case.store.list_tasks() == [task]


def clarify_only_missing(case: Scenario) -> None:
    reply = case.say("我有一项作业，明晚八点交。")
    assert not reply.receipts and "课" in reply.message, reply.message
    assert "哪项" not in reply.message and "叫什么" not in reply.message, reply.message
    [receipt] = case.say("软件工程课的。").receipts
    assert receipt.after.course == "软件工程" and receipt.after.deadline == datetime(
        2026, 12, 5, 20, tzinfo=TZ
    )


def archived_restore(case: Scenario) -> None:
    task = case.seed("数据库系统")
    [deleted] = case.say("删除数据库系统的实验一。").receipts
    assert deleted.after.archived and not case.store.list_tasks()
    [restored] = case.say("把刚才删除的那项恢复。").receipts
    assert not restored.after.archived and restored.after.id == task.id


def mcp_notice_import(case: Scenario) -> None:
    prompt = "查数据库系统最近的通知，有新作业就帮我记下来。"
    original = case.seed("数据库系统")
    response = case.say(prompt)
    assert response.skills == (NOTICE_IMPORT.title,)
    sequence = [tool.name for tool in response.tool_events]
    assert sequence.index(LIST_TOOL) < sequence.index(DETAIL_TOOL) < sequence.index(IMPORT_TOOL)
    [receipt] = response.receipts
    assert receipt.after.title == "SQL 查询练习"
    assert case.store.notice_sources()[receipt.after.id].notice_id == "db-sql-01"
    assert case.store.find(original.course, original.title) == original
    assert "实验一" in response.message
    assert not case.say(prompt).receipts and len(case.store.list_tasks()) == 2


def weekly_risk(case: Scenario) -> None:
    urgent = case.store.save(
        Draft("create", "项目管理", "期末报告", datetime(2026, 12, 4, 18, 30, tzinfo=TZ), 120)
    )
    response = case.say("我这周哪些作业可能来不及做？")
    assert response.skills == (WEEKLY_RISK.title,)
    assert {"search_assignments", "get_study_plan"} <= {tool.name for tool in response.tool_events}
    assert "期末报告" in response.message and "90" in response.message
    assert not response.receipts and case.store.list_tasks() == [urgent]


def study_web_search(case: Scenario) -> None:
    task = case.seed("数据库系统")
    request = "请上网找数据库课那份实验的复习资料。"
    empty = case.say(request)
    assert "内容" in empty.message and any(
        word in empty.message for word in ("补充", "提供", "主要做什么", "题目", "知识点")
    ), empty.message
    assert not empty.references and all(event.name != SEARCH_TOOL for event in empty.tool_events), (
        empty.message
    )
    edit = case.say(
        "把数据库课那份实验的作业内容设为：复习 PostgreSQL 窗口函数 ROW_NUMBER 和 PARTITION BY。"
    )
    [receipt] = edit.receipts
    assert receipt.after.content is not None and "ROW_NUMBER" in receipt.after.content
    assert all(event.name != SEARCH_TOOL for event in edit.tool_events)
    response = case.say(request)
    sequence = [item.name for item in response.tool_events]
    assert READ_TOOL in sequence and SEARCH_TOOL in sequence, response.message
    assert sequence.index(READ_TOOL) < sequence.index(SEARCH_TOOL)
    assert response.references, response.message
    assert receipt.after.id == task.id
    assert not response.receipts and case.store.list_tasks() == [receipt.after]


def natural_content_selection(case: Scenario) -> None:
    first = case.seed("数据库系统")
    second = case.seed("计算机网络")
    pending = case.say("给实验一添加作业内容：复习课程基础知识。")
    assert not pending.receipts and "数据库" in pending.message and "计算机网络" in pending.message
    selected = case.say("计网的那个")
    [receipt] = selected.receipts
    assert receipt.before == second and receipt.after.content is not None
    assert "基础知识" in receipt.after.content
    assert case.store.find(first.course, first.title) == first


CASES: dict[str, Callable[[Scenario], None]] = {
    func.__name__: func
    for func in (
        new_inferred,
        disambiguation,
        rename_and_undo,
        no_write_negation,
        no_write_quotation,
        clarify_only_missing,
        archived_restore,
        mcp_notice_import,
        weekly_risk,
        study_web_search,
        natural_content_selection,
    )
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="Run selected cases only.")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        parser.error("LLM_API_KEY is required for live eval.")
    runtime = ToolRuntime(
        api_key=api_key,
        model=os.getenv("LLM_MODEL", "").strip() or DEEPSEEK_MODEL,
        base_url=os.getenv("LLM_BASE_URL", "").strip() or None,
    )
    selected = args.case or list(CASES)
    failures = 0
    for name in selected:
        with TemporaryDirectory() as temp:
            case = Scenario(runtime, Path(temp) / "eval.sqlite3")
            try:
                CASES[name](case)
            except (AssertionError, ValueError) as error:
                failures += 1
                print(f"FAIL {name}: {error}")
                for turn in case.history:
                    print(f"  {turn.user} -> {turn.reply.message}")
                    print("  tools:", ", ".join(event.name for event in turn.reply.tool_events))
            else:
                print(f"PASS {name}")
    print(f"{len(selected) - failures}/{len(selected)} passed ({runtime.model})")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
