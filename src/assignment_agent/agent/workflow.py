from dataclasses import replace
from datetime import datetime

from assignment_agent.agent.parsers import NoticeParser
from assignment_agent.agent.runtime import ProgressListener
from assignment_agent.domain.clock import clock_times
from assignment_agent.domain.models import TZ, Draft, NoticeFields, Preview
from assignment_agent.storage.sqlite import TaskStore

DEFAULT_MINUTES = 60


class AssignmentAgent:
    """Route parsed intent to questions, task lookup, or a proposed write."""

    def __init__(self, parser: NoticeParser, store: TaskStore):
        self.parser = parser
        self.store = store

    def preview(
        self,
        notice: str,
        clarification: str,
        now: datetime,
        *,
        on_tool_progress: ProgressListener | None = None,
    ) -> Preview:
        if not notice.strip():
            return Preview("请先输入一条作业通知。")
        analysis = self.parser.parse(notice, clarification, now, on_tool_progress=on_tool_progress)
        times = clock_times(notice) | clock_times(clarification)
        return replace(
            self._build_preview(analysis.fields, evidence_times=times),
            tool_events=analysis.tool_events,
        )

    def _build_preview(
        self, fields: NoticeFields, *, evidence_times: set[tuple[int, int]]
    ) -> Preview:
        if fields.action == "unknown":
            return Preview("请一次输入一项作业，并说明是新增还是改期。")

        course, title, deadline = fields.course, fields.title, fields.deadline
        previous = self.store.find(course, title) if course and title else None
        if deadline is not None:
            local_check = deadline.astimezone(TZ)
            keeps_clock = (
                fields.action == "reschedule"
                and previous is not None
                and local_check.time() == previous.deadline.astimezone(TZ).time()
            )
            if not keeps_clock and (local_check.hour, local_check.minute) not in evidence_times:
                deadline = None

        if course is None or title is None or deadline is None:
            missing = []
            if course is None:
                missing.append("课程全名")
            if title is None:
                missing.append("作业名称")
            if deadline is None:
                missing.append("截止日期和具体时刻")
            return Preview(f"请补充：{'、'.join(missing)}。补充后重新解析，不会写入未确认的草稿。")

        local_deadline = deadline.astimezone(TZ)
        if fields.action == "create":
            if previous is not None:
                if previous.deadline == local_deadline:
                    return Preview("该作业已存在，未重复新增。")
                return Preview("同课程的同名作业已存在；如要调整截止时间，请注明「改期」后重试。")
            minutes = fields.estimated_minutes or DEFAULT_MINUTES
            message = (
                "请核对新增草稿。"
                if fields.estimated_minutes is not None
                else f"通知未给出预计耗时，草稿暂按 {DEFAULT_MINUTES} 分钟，请核对。"
            )
        else:
            if previous is None:
                return Preview("未找到要改期的作业，请核对课程全名和作业名称。")
            if previous.completed:
                return Preview("该作业已完成，当前版本不再安排改期。")
            minutes = fields.estimated_minutes or previous.estimated_minutes
            if previous.deadline == local_deadline and previous.estimated_minutes == minutes:
                return Preview("截止时间和预计耗时没有变化，无需保存。")
            course, title = previous.course, previous.title
            message = "请核对改期草稿，确认后更新原任务。"

        draft = Draft(fields.action, course, title, local_deadline, minutes, previous)
        return Preview(message, draft)

    def confirm(self, draft: Draft) -> None:
        self.store.save(draft)
