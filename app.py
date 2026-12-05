import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, time, timedelta
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from assignment_agent.agent.chat import ChatAgent, ChatTurn
from assignment_agent.agent.parsers import DemoParser, NoticeParser, OnlineParser, ParseError
from assignment_agent.agent.runtime import DEEPSEEK_MODEL, ProgressListener, ToolProgress
from assignment_agent.agent.workflow import AssignmentAgent
from assignment_agent.domain.models import MAX_CONTENT_LENGTH, TZ, NoticeSource, Task
from assignment_agent.domain.planner import Plan, build_plan
from assignment_agent.storage.sqlite import TaskConflict, TaskStore, normalize_content
from assignment_agent.tools.preview import AssignmentTools

ROOT = Path(__file__).resolve().parent
WEEKDAYS = "一二三四五六日"
SOON = timedelta(hours=48)


def make_parser(store: TaskStore) -> tuple[NoticeParser, str]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    if not api_key and not model:
        return DemoParser(), "离线演示"
    if not api_key:
        raise ValueError("在线模式需要配置 LLM_API_KEY。")
    model = model or DEEPSEEK_MODEL
    parser = OnlineParser(
        api_key=api_key, model=model, base_url=base_url, tools=AssignmentTools(store)
    )
    return parser, f"在线模型 · {model}"


def format_time(value: datetime) -> str:
    return value.astimezone(TZ).strftime("%Y-%m-%d %H:%M")


def format_day(value: datetime) -> str:
    local = value.astimezone(TZ)
    return f"{local:%m-%d}（周{WEEKDAYS[local.weekday()]}）"


def remaining_text(deadline: datetime, now: datetime) -> str:
    seconds = int((deadline - now).total_seconds())
    if seconds <= 0:
        return "已逾期"
    days, rest = divmod(seconds, 86400)
    hours, minutes = divmod(rest // 60, 60)
    if days:
        return f"{days} 天 {hours} 小时"
    return f"{hours} 小时 {minutes} 分" if hours else f"{minutes} 分钟"


def task_status(task: Task, now: datetime) -> str:
    if task.completed:
        return "✅ 已完成"
    return "🔴 已逾期" if task.deadline <= now else "🟡 待完成"


def reset_notice() -> None:
    for key in ("notice", "clarification", "preview"):
        st.session_state.pop(key, None)


@contextmanager
def live_tool_trace(enabled: bool, waiting: str) -> Iterator[ProgressListener | None]:
    if not enabled:
        with st.spinner(waiting):
            yield None
        return

    slot = st.empty()
    status = slot.status("实时工具轨迹 · 等待模型", expanded=True)
    rows = {}

    def show(progress: ToolProgress) -> None:
        if progress.summary is None:
            row = rows[progress.step] = status.empty()
            row.text(f"{progress.step}. {progress.name} — 执行中…")
            status.update(label=f"实时工具轨迹 · 第 {progress.step} 步")
        else:
            rows[progress.step].text(
                f"{progress.step}. {progress.name} — {progress.summary}（{progress.elapsed_ms} ms）"
            )
            status.update(label="实时工具轨迹 · 等待模型继续")

    try:
        yield show
    finally:
        slot.empty()


def render_overview(tasks: list[Task], plan: Plan, now: datetime) -> None:
    pending = [task for task in tasks if not task.completed]
    overdue = [task for task in pending if task.deadline <= now]
    soon = [task for task in pending if now < task.deadline <= now + SOON]
    unscheduled = sum(item.minutes for item in plan.unscheduled)
    nearest = min((task.deadline for task in pending), default=None)
    cards = st.columns(4, gap="small")
    cards[0].metric(
        "📌 待完成",
        f"{len(pending)} 项",
        help=f"最近一项还剩 {remaining_text(nearest, now)}" if nearest else None,
        border=True,
    )
    cards[1].metric("⏰ 48 小时内截止", f"{len(soon)} 项", border=True)
    cards[2].metric("🔴 已逾期", f"{len(overdue)} 项", border=True)
    cards[3].metric(
        "🧮 未排完工时",
        f"{unscheduled} 分钟",
        help="按当前每日空闲设置排不进未来 7 天的剩余工时。" if unscheduled else None,
        border=True,
    )


def render_chat_turn(turn: ChatTurn) -> None:
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.text(turn.user)
    with st.chat_message("assistant", avatar="📚"):
        for skill in turn.reply.skills:
            st.badge(skill, icon="🧩", color="violet")
        st.markdown(turn.reply.message)
        if turn.reply.references:
            with st.expander("🔗 联网检索来源", expanded=True):
                for index, item in enumerate(turn.reply.references, 1):
                    st.link_button(f"{index}. {item.title}", item.url)
                    if item.snippet:
                        st.caption(item.snippet)
        for receipt in turn.reply.receipts:
            st.text(f"✅ {receipt.summary}")
        if turn.reply.tool_events:
            with st.expander("🛠 LLM 工具调用记录", expanded=True):
                for idx, event in enumerate(turn.reply.tool_events, start=1):
                    st.text(f"{idx}. {event.name} — {event.summary}")


def render_chat(
    agent: ChatAgent, now: datetime, daily_start: time, daily_minutes: int, *, show_trace: bool
) -> None:
    st.caption(
        "直接说你要查、加、改、完成或删除什么。「删除」可恢复；只想预览通知可用下方预览入口。"
    )
    with st.expander("💡 MCP 和 Skill 演示指令"):
        st.caption("课程通知来自本地演示数据，不是学校平台。")
        st.code(
            "查数据库系统最近的通知，有新作业就帮我记下来。\n"
            "我这周哪些作业可能来不及做？\n"
            "把 #2 的作业内容设为：复习 SQL 窗口函数 ROW_NUMBER 和 PARTITION BY。\n"
            "上网找 #2 的复习资料。",
            language=None,
        )
    history = st.session_state.setdefault("chat_history", [])
    if not history:
        st.info("还没有对话。试试「帮我新增数据库系统的实验一，明天晚上八点截止，预计两小时」。")
    for turn in history:
        render_chat_turn(turn)
    with st.container():
        message = st.chat_input(
            "例如：把数据库系统的实验一改到后天晚上九点，然后看看新版学习计划",
            max_chars=4000,
        )
    if not message or not message.strip():
        return
    pending_request = st.session_state.get("pending_chat_request")
    if isinstance(pending_request, dict) and pending_request.get("message") == message:
        request_id = str(pending_request["id"])
    else:
        request_id = uuid4().hex
        st.session_state["pending_chat_request"] = {"id": request_id, "message": message}
    with live_tool_trace(show_trace, "正在处理你的指令…") as on_tool_progress:
        try:
            reply = agent.respond(
                message,
                history,
                now=now,
                daily_start=daily_start,
                daily_minutes=daily_minutes,
                request_id=request_id,
                on_tool_progress=on_tool_progress,
            )
        except sqlite3.Error:
            st.error("暂时无法读取本次操作的状态。请先核对下方作业和回执，避免重复执行。")
            return
    st.session_state.pop("pending_chat_request", None)
    turn = ChatTurn(message, reply)
    history.append(turn)
    render_chat_turn(turn)


def render_intake(
    agent: AssignmentAgent, mode: str, now: datetime, *, show_trace: bool = False
) -> None:
    if mode == "离线演示":
        with st.expander("📋 可复制的离线示例", expanded=True):
            st.code(
                "课程：数据库系统；作业：实验一；截止：明天 20:00；预计：120分钟", language=None
            )
            st.code("改期；课程：数据库系统；作业：实验一；截止：后天 21:00", language=None)
            st.caption("也可以把截止字段留空，再在补充信息中填入「截止：明天 20:00」。")
    else:
        st.caption("通知、补充信息和工具查询到的相关作业摘要会发送给配置的模型服务。")

    with st.form("intake"):
        notice = st.text_area("作业通知", key="notice", max_chars=4000)
        clarification = st.text_area("补充信息（可选）", key="clarification", max_chars=1000)
        submitted = st.form_submit_button("解析通知", type="primary")
    st.button("清空输入和草稿", on_click=reset_notice)

    if submitted:
        st.session_state.pop("preview", None)
        try:
            with live_tool_trace(show_trace, "正在解析通知…") as on_tool_progress:
                st.session_state.preview = agent.preview(
                    notice, clarification, now, on_tool_progress=on_tool_progress
                )
        except ParseError as exc:
            st.warning(str(exc))
        except sqlite3.Error:
            st.error("暂时无法读取任务库；请检查本地数据库后重试。")

    preview = st.session_state.get("preview")
    if preview is None:
        return
    st.info(preview.message)
    if mode != "离线演示":
        with st.expander("🛠 LLM 工具调用记录", expanded=bool(preview.tool_events)):
            if not preview.tool_events:
                st.caption("本次模型没有调用工具。")
            for idx, event in enumerate(preview.tool_events, start=1):
                st.text(f"{idx}. {event.name} — {event.summary}")
    if (draft := preview.draft) is None:
        return
    with st.container(border=True):
        st.markdown(f"**{draft.course} / {draft.title}**")
        st.text(f"截止：{format_time(draft.deadline)} ｜ 预计耗时：{draft.estimated_minutes} 分钟")
        if draft.previous is not None:
            st.text(f"原截止时间：{format_time(draft.previous.deadline)}")
    if st.button("确认保存此草稿", type="primary"):
        try:
            agent.confirm(draft)
        except TaskConflict as exc:
            st.session_state.preview = None
            st.session_state.flash = ("warning", str(exc))
            st.rerun()
        except sqlite3.Error:
            st.error("保存失败；请检查本地数据库后重试。")
        else:
            reset_preview = "已更新原任务。" if draft.previous else "已新增任务。"
            st.session_state.preview = None
            st.session_state.flash = ("success", reset_preview)
            st.rerun()


def render_tasks(
    store: TaskStore,
    tasks: list[Task],
    now: datetime,
    *,
    sources: dict[int, NoticeSource],
) -> None:
    st.subheader("作业列表")
    if not tasks:
        st.info("还没有作业。可以在对话里直接说，或用下方的通知预览入口录入。")
        return
    rows = [
        {
            "ID": task.id,
            "课程": task.course,
            "作业": task.title,
            "作业内容": task.content or "无",
            "截止（北京时间）": format_time(task.deadline),
            "剩余": "—" if task.completed else remaining_text(task.deadline, now),
            "预计分钟": task.estimated_minutes,
            "状态": task_status(task, now),
        }
        for task in tasks
    ]
    shown = ["ID", "课程", "作业", "截止（北京时间）", "剩余", "状态"]
    if sources:
        for task, row in zip(tasks, rows, strict=True):
            source = sources.get(task.id)
            row["来源"] = f"{source.label} · {source.title} ({source.notice_id})" if source else ""
        shown.append("来源")
    # Content and estimates stay in the data but out of the way; both have their own panel.
    st.dataframe(
        rows,
        hide_index=True,
        column_order=shown,
        column_config={
            "ID": st.column_config.NumberColumn(width="small"),
            "截止（北京时间）": st.column_config.TextColumn("截止", width="small"),
            "剩余": st.column_config.TextColumn(width="small"),
            "状态": st.column_config.TextColumn(width="small"),
        },
    )
    pending = {task.id: f"{task.course} / {task.title}" for task in tasks if not task.completed}
    if pending:
        picker, action = st.columns([3, 1], vertical_alignment="bottom")
        chosen = picker.selectbox(
            "选择要完成的作业", list(pending), format_func=pending.__getitem__
        )
        if action.button("标记完成", width="stretch") and chosen is not None:
            try:
                store.complete(chosen)
            except sqlite3.Error:
                st.error("未能更新任务状态；请稍后重试。")
            else:
                st.session_state.flash = ("success", "已标记完成，并从计划中移除。")
                st.rerun()


def render_content_editor(store: TaskStore, tasks: list[Task]) -> None:
    if not tasks:
        return
    names = {task.id: f"#{task.id} {task.course} / {task.title}" for task in tasks}
    with st.expander("✏️ 编辑作业内容"):
        selected = st.selectbox("选择作业", list(names), format_func=names.__getitem__)
        task = next(item for item in tasks if item.id == selected)
        with st.form("assignment_content"):
            text = st.text_area(
                "作业内容",
                task.content or "",
                key=f"assignment_content_{task.id}_{task.version}",
                max_chars=MAX_CONTENT_LENGTH,
                placeholder="填写题目、知识点或要求；留空表示无",
            )
            submitted = st.form_submit_button("保存作业内容", type="primary")
        if submitted:
            try:
                content = normalize_content(text)
                if content == task.content:
                    st.info("作业内容没有变化。")
                    return
                store.update(task, content=content)
            except TaskConflict as exc:
                st.warning(str(exc))
            except (ValueError, sqlite3.Error):
                st.error("未能保存作业内容，请重新核对后重试。")
            else:
                st.session_state.flash = ("success", "已保存作业内容；不会自动联网。")
                st.rerun()


def render_plan(plan: Plan, daily_start: time, daily_minutes: int) -> None:
    st.subheader("未来 7 天计划（含今天）")
    st.caption(
        f"每天 {daily_start:%H:%M} 起可用 {daily_minutes} 分钟，按截止时间从早到晚分配；"
        "计划随任务和左侧设置自动重算。"
    )
    if plan.sessions:
        st.dataframe(
            [
                {
                    "日期": format_day(slot.start),
                    "课程": slot.task.course,
                    "作业": slot.task.title,
                    "时段": f"{slot.start.astimezone(TZ):%H:%M} – {slot.end.astimezone(TZ):%H:%M}",
                    "分钟": slot.minutes,
                }
                for slot in plan.sessions
            ],
            hide_index=True,
            column_config={
                "日期": st.column_config.TextColumn(width="small"),
                "时段": st.column_config.TextColumn(width="small"),
                "分钟": st.column_config.NumberColumn(format="%d 分钟", width="small"),
            },
        )
    else:
        st.info("未来 7 天没有可安排的学习时段。")
    if plan.unscheduled:
        st.warning("以下耗时无法放进当前计划。可调整空闲设置，或优先处理已逾期的作业。")
        st.dataframe(
            [
                {
                    "课程": item.task.course,
                    "作业": item.task.title,
                    "未安排分钟": item.minutes,
                    "原因": item.reason,
                }
                for item in plan.unscheduled
            ],
            hide_index=True,
            column_config={
                "未安排分钟": st.column_config.NumberColumn(format="%d 分钟", width="small"),
                "原因": st.column_config.TextColumn(width="small"),
            },
        )


def render_archive(store: TaskStore, archived: list[Task]) -> None:
    st.subheader("回收区")
    if not archived:
        st.caption("回收区是空的。对话里说「删除」只会移到这里，可以随时恢复。")
        return
    visible = archived[:8]
    labels = {task.id: f"#{task.id} {task.course} / {task.title}" for task in visible}
    for label in labels.values():
        st.text(label)
    if len(archived) > 8:
        st.caption("仅显示前 8 项；在线对话可继续查询回收区。")
    picker, action = st.columns([3, 1], vertical_alignment="bottom")
    restore_id = picker.selectbox(
        "选择要恢复的作业",
        list(labels),
        format_func=labels.__getitem__,
        key="restore_archived_select",
    )
    if action.button("恢复选中作业", width="stretch") and restore_id is not None:
        target = next(task for task in visible if task.id == restore_id)
        try:
            store.update(target, archived=False)
        except TaskConflict as exc:
            st.warning(str(exc))
        except sqlite3.Error:
            st.error("暂时无法恢复作业，请稍后重试。")
        else:
            st.session_state.flash = (
                "success",
                f"已恢复 #{target.id} {target.course} / {target.title}。",
            )
            st.rerun()


def render_receipts(store: TaskStore, receipts: list, undoable_id: int | None) -> None:
    st.subheader("最近的写入回执")
    if not receipts:
        st.caption("还没有写入记录。每次新增、改期、删除或撤销都会在这里留痕。")
        return
    for receipt in receipts:
        st.text(receipt.summary + ("（已撤销）" if receipt.undone else ""))
    if undoable_id is not None and st.button("撤销最近一次修改", key=f"undo_receipt_{undoable_id}"):
        try:
            undone = store.undo_latest(request_id=None, expected_id=undoable_id)
        except TaskConflict as exc:
            st.warning(str(exc))
        except sqlite3.Error:
            st.error("暂时无法撤销，请检查回执后重试。")
        else:
            st.session_state.flash = ("success", undone.summary)
            st.rerun()


def render_sidebar(store: TaskStore, mode: str, online: bool) -> tuple[time, int, bool]:
    saved_start, saved_minutes = store.get_schedule_settings()
    st.session_state.setdefault("daily_start", saved_start)
    st.session_state.setdefault("daily_minutes", saved_minutes)
    with st.sidebar:
        st.subheader("课程作业管家")
        st.badge(mode, icon="🛰" if online else "💾", color="blue" if online else "grey")
        show_trace = online and st.toggle(
            "实时工具轨迹",
            key="show_live_tool_trace",
            help="执行中显示工具名称、结果摘要和耗时。关闭后仍可查看最终工具记录和写入回执。",
        )
        st.divider()
        st.subheader("每日空闲设置")
        daily_start = st.time_input("每天从几点开始", key="daily_start", step=300)
        daily_minutes = int(
            st.number_input("每天可用分钟", min_value=1, max_value=480, key="daily_minutes")
        )
        if (daily_start, daily_minutes) != (saved_start, saved_minutes):
            try:
                store.save_schedule_settings(daily_start, daily_minutes)
            except (ValueError, sqlite3.Error):
                st.warning("未能保存每日空闲设置，本轮仍按当前设置排程。")
    return daily_start, daily_minutes, show_trace


def render_usage(parser: OnlineParser) -> None:
    usage = st.session_state.setdefault(
        "llm_usage", {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    )
    usage["requests"] += parser.usage.requests
    usage["prompt_tokens"] += parser.usage.prompt_tokens
    usage["completion_tokens"] += parser.usage.completion_tokens
    with st.sidebar:
        st.divider()
        st.subheader("本会话用量")
        if usage["requests"]:
            st.metric("模型调用", f"{usage['requests']} 次", border=True)
            st.caption(
                f"输入 {usage['prompt_tokens']:,} tokens ｜ 输出 {usage['completion_tokens']:,} tokens"
            )
        else:
            st.caption("本会话还没有调用模型。")
        if st.session_state.get("chat_history") and st.button("清空当前对话", width="stretch"):
            st.session_state["chat_history"] = []
            st.session_state.pop("pending_chat_request", None)
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="课程作业管家", page_icon="📚", layout="wide")
    st.title("📚 课程作业管家 Agent")
    st.caption("用自然语言管理作业，按截止时间生成学习计划。所有时间均为北京时间。")
    load_dotenv(ROOT / ".env")
    try:
        raw_path = os.getenv("ASSIGNMENT_DB_PATH", "").strip()
        db_path = (
            Path(raw_path).expanduser() if raw_path else ROOT / "data/local/assignments.sqlite3"
        )
        store = TaskStore(db_path)
        parser, mode = make_parser(store)
    except ValueError as exc:
        st.error(str(exc))
        return
    except (OSError, sqlite3.Error):
        st.error("无法打开本地任务数据库，请检查 ASSIGNMENT_DB_PATH 或目录权限。")
        return

    online = isinstance(parser, OnlineParser)
    try:
        daily_start, daily_minutes, show_trace = render_sidebar(store, mode, online)
    except sqlite3.Error:
        st.error("暂时无法读取本地偏好设置；请检查数据库后重试。")
        return
    if flash := st.session_state.pop("flash", None):
        level, message = flash
        st.warning(message) if level == "warning" else st.success(message)

    now = datetime.now(TZ)
    intake = AssignmentAgent(parser, store)
    overview = st.container()
    entry, board = st.columns([1, 1], gap="large", border=True)
    with entry:
        if isinstance(parser, OnlineParser):
            st.subheader("💬 和作业管家对话")
            render_chat(
                ChatAgent(parser, store), now, daily_start, daily_minutes, show_trace=show_trace
            )
            with st.expander("📝 仅预览通知（确认前不写入）"):
                render_intake(intake, mode, now, show_trace=show_trace)
        else:
            st.subheader("📝 录入或更新作业")
            render_intake(intake, mode, now)

    # Read after the entry column has run, so the board shows this turn's writes.
    try:
        tasks = store.list_tasks()
        archived = store.search(course=None, keyword=None, status="archived", limit=9)
        receipts = store.receipts(limit=10)
        undoable_id = store.latest_undoable_id()
        sources = store.notice_sources()
    except sqlite3.Error:
        st.error("暂时无法读取任务库；请检查本地数据库后重试。")
        return
    plan = build_plan(tasks, now, daily_start, daily_minutes)
    with overview:
        render_overview(tasks, plan, now)
    with board:
        render_tasks(store, tasks, now, sources=sources)
        render_content_editor(store, tasks)
        st.divider()
        render_plan(plan, daily_start, daily_minutes)
        st.divider()
        render_receipts(store, receipts, undoable_id)
        render_archive(store, archived)
    if isinstance(parser, OnlineParser):
        render_usage(parser)


if __name__ == "__main__":
    main()
