import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, time
from typing import Annotated, Literal

from pydantic import AwareDatetime, BeforeValidator, Field, StrictBool, StrictInt

from assignment_agent.domain.clock import clock_spans, clock_times, compact
from assignment_agent.domain.models import (
    TZ,
    AssignmentContent,
    Draft,
    Minutes,
    NoticeSource,
    Task,
    TaskText,
    identity,
    require_iso_datetime,
)
from assignment_agent.domain.planner import build_plan
from assignment_agent.storage.sqlite import (
    NoticeAlreadyImported,
    TaskConflict,
    TaskStore,
    normalize_content,
)
from assignment_agent.tools.common import FindArgs, IdArgs, TaskId, ToolArgs, task_details
from assignment_agent.tools.registry import ToolRegistry, ToolResult, rejected

Deadline = Annotated[AwareDatetime, BeforeValidator(require_iso_datetime)]
PAGE_SIZE = 8
PLAN_LIMIT = 12
DEADLINE_QUOTE = "原样摘录用户给出截止时刻的原话，例如“明晚八点”“23:59 前”"


class SearchArgs(ToolArgs):
    task_id: TaskId | None = None
    course: TaskText | None = None
    keyword: TaskText | None = None
    status: Literal["active", "pending", "completed", "archived"] = "active"
    offset: Annotated[StrictInt, Field(ge=0, le=10000)] = 0


class CreateArgs(FindArgs):
    deadline: Deadline
    deadline_quote: TaskText | None = Field(None, description=DEADLINE_QUOTE)
    estimated_minutes: Minutes = 60
    content: AssignmentContent | None = None


class UpdateArgs(IdArgs):
    course: TaskText | None = None
    title: TaskText | None = None
    deadline: Deadline | None = None
    deadline_quote: TaskText | None = Field(None, description=DEADLINE_QUOTE)
    estimated_minutes: Minutes | None = None
    completed: StrictBool | None = None
    content: AssignmentContent | None = None
    resume_content_edit: StrictBool = False


def same_clock(a: datetime, b: datetime) -> bool:
    """A date-only move such as “延期一天” keeps the time of day, so nothing new is invented."""
    return a.astimezone(TZ).time() == b.astimezone(TZ).time()


def describe_task(task: Task) -> dict[str, object]:
    return {
        **task_details(task),
        "task_id": task.id,
        "archived": task.archived,
        "estimated_minutes": task.estimated_minutes,
        "has_content": task.content is not None,
    }


class ChatTools:
    def __init__(
        self,
        store: TaskStore,
        now: datetime,
        daily_start: time,
        daily_minutes: int,
        *,
        request_id: str | None = None,
        undo_allowed: bool = False,
        undo_expected_id: int | None = None,
        allowed_writes: frozenset[str] | None = None,
        allow_content_edit: bool = False,
        pending_content_edit: bool = False,
        allow_multiple: bool = False,
        evidence: Sequence[str] = (),
    ):
        """`evidence` holds the messages a new deadline time must be quoted from."""
        self.store = store
        self.now = now
        self.evidence = tuple((compact(message), clock_spans(message)) for message in evidence)
        self.daily_start = daily_start
        self.daily_minutes = daily_minutes
        self.observed: dict[int, Task] = {}
        self.request_id = request_id
        self.undo_allowed = undo_allowed
        self.undo_expected_id = undo_expected_id
        self.allowed_writes = allowed_writes
        self.allow_content_edit = allow_content_edit
        self.pending_content_edit = pending_content_edit
        self.allow_multiple = allow_multiple
        self.changed_titles: dict[str, int] = {}
        self.writes = 0
        self.registry = ToolRegistry(write_guard=self._guard_write, error_handler=self._tool_error)
        register = self.registry.register
        register(
            "find_assignment",
            "按课程全名、作业全名精确查找活跃作业，返回 ID、截止时间和状态。",
            FindArgs,
            self.find_assignment,
            effect="read",
        )
        register(
            "search_assignments",
            "按作业 ID、课程名片段、作业名片段和状态查询。默认不含回收区；查回收区用 archived。结果分页。",
            SearchArgs,
            self.search_assignments,
            effect="read",
        )
        register(
            "create_assignment",
            "直接新增一项作业。需要课程、作业名和带时区的确切截止时间，并在 deadline_quote 摘录用户说出截止时刻的原话；"
            "用户没说几点时不要调用，先追问。预计耗时默认 60 分钟；作业内容 content 仅在用户明确提供时设置。",
            CreateArgs,
            self.create_assignment,
            effect="write",
        )
        register(
            "update_assignment",
            "修改本轮查询确认的作业。仅传要修改的字段；改期时同样要在 deadline_quote 摘录用户说出新时刻的原话。"
            "content 仅保存用户明确要求的内容，明确清空传 null；"
            "用户这一轮确认了上一轮待办的内容编辑目标时，传 resume_content_edit=true，仅更新 content。",
            UpdateArgs,
            self.update_assignment,
            effect="write",
        )
        register(
            "delete_assignment",
            "将本轮查询确认的作业移入可恢复的回收区，不永久删除。",
            IdArgs,
            self.delete_assignment,
            effect="write",
        )
        register(
            "restore_assignment",
            "恢复本轮以 archived 状态查询到的回收区作业。",
            IdArgs,
            self.restore_assignment,
            effect="write",
        )
        register(
            "undo_last_change",
            "用户明确要求撤销最近一次操作时，撤销该变更。无参数。",
            ToolArgs,
            self.undo_last_change,
            effect="write",
        )
        register(
            "get_study_plan",
            "按当前任务库及用户的每日空闲设置计算未来七天学习计划。不接收参数。",
            ToolArgs,
            self.get_study_plan,
            effect="read",
        )

    def _plan(self) -> dict[str, object]:
        plan = build_plan(self.store.list_tasks(), self.now, self.daily_start, self.daily_minutes)
        return {
            "sessions": [
                {
                    "course": slot.task.course,
                    "title": slot.task.title,
                    "start": slot.start.isoformat(),
                    "end": slot.end.isoformat(),
                }
                for slot in plan.sessions[:PLAN_LIMIT]
            ],
            "unscheduled": [
                {
                    "course": item.task.course,
                    "title": item.task.title,
                    "minutes": item.minutes,
                    "reason": item.reason,
                }
                for item in plan.unscheduled[:PLAN_LIMIT]
            ],
            "session_count": len(plan.sessions),
            "unscheduled_count": len(plan.unscheduled),
            "daily_start": self.daily_start.isoformat(timespec="minutes"),
            "daily_minutes": self.daily_minutes,
        }

    def find_assignment(self, args: FindArgs) -> ToolResult:
        task = self.store.find(args.course, args.title)
        if task:
            self.observed[task.id] = task
        return ToolResult(
            {"assignment": describe_task(task) if task else None},
            f"找到 #{task.id} {task.course} / {task.title}" if task else "没有精确匹配",
        )

    def search_assignments(self, args: SearchArgs) -> ToolResult:
        matches = self.store.search(
            task_id=args.task_id,
            course=args.course,
            keyword=args.keyword,
            status=args.status,
            limit=PAGE_SIZE + 1,
            offset=args.offset,
        )
        page = matches[:PAGE_SIZE]
        self.observed.update((task.id, task) for task in page)
        return ToolResult(
            {
                "assignments": [describe_task(task) for task in page],
                "next_offset": args.offset + PAGE_SIZE if len(matches) > PAGE_SIZE else None,
            },
            f"返回 {len(page)} 项作业（{args.status}）",
        )

    def get_study_plan(self, _args: ToolArgs) -> ToolResult:
        plan = self._plan()
        return ToolResult(
            plan,
            f"每日 {plan['daily_start']} 起可用 {plan['daily_minutes']} 分钟；"
            f"共 {plan['session_count']} 个时段，{plan['unscheduled_count']} 项未排完",
        )

    def _guard_write(self, name: str) -> ToolResult | None:
        if self.allowed_writes is not None and name not in self.allowed_writes:
            return rejected(
                "write_out_of_scope", "本轮只能查询或导入明确授权的新通知，不修改已有作业"
            )
        if self.writes >= 5:
            return rejected("write_limit", "本轮已达到 5 项变更上限")
        if name == "undo_last_change":
            if not self.undo_allowed or self.writes:
                return rejected("undo_not_requested", "只接受单独、明确的撤销指令")
            if self.undo_expected_id is None:
                return rejected("nothing_to_undo", "没有可撤销的变更")
        elif self.undo_allowed:
            return rejected("undo_only", "撤销请求不执行其他写入")
        return None

    @staticmethod
    def _tool_error(exc: Exception) -> ToolResult | None:
        if isinstance(exc, NoticeAlreadyImported):
            return rejected("already_imported", str(exc), task_id=exc.task_id)
        if isinstance(exc, TaskConflict):
            return rejected("conflict", str(exc), message=str(exc))
        if isinstance(exc, sqlite3.Error):
            return rejected("database_error", "数据库操作失败，未完成该操作")
        return None

    def _require_target(self, args: IdArgs, *, archived: bool = False) -> Task | ToolResult:
        task = self.observed.get(args.task_id)
        if task is None:
            return rejected("lookup_required", "先查询相同 ID，再修改")
        if archived and not task.archived:
            return rejected("not_archived", "作业不在回收区")
        if not archived and task.archived:
            return rejected("archived", "作业已在回收区，请先恢复")
        return self._second_same_title(task) or task

    def _second_same_title(self, task: Task) -> ToolResult | None:
        """One assignment per title per turn, unless the user asked for several."""
        if self.allow_multiple:
            return None
        first = self.changed_titles.get(identity(task.title))
        if first is None or first == task.id:
            return None
        return rejected(
            "ambiguous_multi_target",
            f"未写入：本轮已经修改过同名作业 #{first}，用户没有要求改多项；"
            "请列出这些同名作业并让用户确认改哪一项",
        )

    def _unquoted_deadline(self, quote: str | None, deadline: datetime) -> ToolResult | None:
        text = compact(quote or "")
        times = clock_times(text)
        if not times:
            return rejected(
                "deadline_time_unconfirmed",
                "未写入：deadline_quote 里没有用户说出的具体时刻；用户没说几点就先追问，不要自行假设",
            )
        local = deadline.astimezone(TZ)
        target = (local.hour, local.minute)
        if target not in times:
            return rejected(
                "deadline_time_mismatch",
                "未写入：deadline 的时刻和 deadline_quote 里用户说的时刻对不上；按用户原话填写截止时间",
            )
        pattern = re.compile(rf"(?<![0-9]){re.escape(text)}(?![0-9])")
        matched_verbatim = False
        for message, spans in self.evidence:
            for occurrence in pattern.finditer(message):
                matched_verbatim = True
                overlapping = [
                    span_times
                    for start, end, span_times in spans
                    if not (end <= occurrence.start() or start >= occurrence.end())
                ]
                if any(target in span_times for span_times in overlapping):
                    return None
        if matched_verbatim:
            return rejected(
                "deadline_time_mismatch",
                "未写入：deadline 的时刻和原话中完整的时刻表达对不上；请按用户完整原话核对上午/下午或分钟",
            )
        return rejected(
            "deadline_quote_not_verbatim",
            "未写入：deadline_quote 必须是用户原话里连续出现的片段（例如只摘“九点”），不要改写或拼接日期",
        )

    def _change_result(
        self, task: Task, action: str, *, tracked: tuple[str, ...] = ()
    ) -> ToolResult:
        self.writes += 1
        self.observed[task.id] = task
        # Record the title before and after, so renaming inside a turn cannot slip past the guard.
        for title in tracked:
            self.changed_titles.setdefault(identity(title), task.id)
        return ToolResult(
            {"assignment": describe_task(task), "changed": True},
            f"{action} #{task.id} {task.course} / {task.title}",
            changed=True,
        )

    def create_assignment(self, args: CreateArgs) -> ToolResult:
        if denied := self._unquoted_deadline(args.deadline_quote, args.deadline):
            return denied
        content = normalize_content(args.content)
        if content is not None and not self.allow_content_edit:
            return rejected("content_not_requested", "用户未明确提供作业内容，请省略 content")
        task = self.store.save(
            Draft(
                "create",
                args.course,
                args.title,
                args.deadline,
                args.estimated_minutes,
                content=content,
            ),
            request_id=self.request_id,
        )
        return self._change_result(task, "已新增")

    def import_notice(self, draft: Draft, source: NoticeSource) -> ToolResult:
        task = self.store.save(draft, request_id=self.request_id, source=source)
        change = self._change_result(task, "已从通知导入")
        return ToolResult(
            {**change.data, "notice_id": source.notice_id, "source": source.label},
            f"{change.summary}（来源：{source.notice_id}）",
            changed=True,
        )

    def update_assignment(self, args: UpdateArgs) -> ToolResult:
        task = self._require_target(args)
        if isinstance(task, ToolResult):
            return task
        patch = args.model_dump(
            exclude_none=True, exclude={"task_id", "resume_content_edit", "deadline_quote"}
        )
        patch.pop("content", None)
        resume = args.resume_content_edit and self.pending_content_edit
        if args.resume_content_edit and not resume:
            return rejected("no_pending_content_edit", "没有可继续的上一轮作业内容编辑")
        if resume and (patch or "content" not in args.model_fields_set):
            return rejected("write_out_of_scope", "继续上一轮编辑时只能修改作业内容")
        if "content" in args.model_fields_set:
            content = normalize_content(args.content)
        else:
            content = task.content
        if content != task.content:
            if not (self.allow_content_edit or resume):
                return rejected("content_not_requested", "未收到明确作业内容修改指令，未写入")
            patch["content"] = content
        patch = {key: value for key, value in patch.items() if getattr(task, key) != value}
        if (deadline := patch.get("deadline")) and not same_clock(deadline, task.deadline):
            if denied := self._unquoted_deadline(args.deadline_quote, deadline):
                return denied
        if not patch:
            return ToolResult(
                {"assignment": describe_task(task), "changed": False}, "没有需要修改的字段"
            )
        return self._change_result(
            self.store.update(task, request_id=self.request_id, **patch),
            "已更新",
            tracked=(task.title, str(patch.get("title", task.title))),
        )

    def delete_assignment(self, args: IdArgs) -> ToolResult:
        task = self._require_target(args)
        if isinstance(task, ToolResult):
            return task
        return self._change_result(
            self.store.update(task, archived=True, request_id=self.request_id),
            "已移入回收区",
            tracked=(task.title,),
        )

    def restore_assignment(self, args: IdArgs) -> ToolResult:
        task = self._require_target(args, archived=True)
        if isinstance(task, ToolResult):
            return task
        return self._change_result(
            self.store.update(task, archived=False, request_id=self.request_id),
            "已恢复",
            tracked=(task.title,),
        )

    def undo_last_change(self, _args: ToolArgs) -> ToolResult:
        receipt = self.store.undo_latest(
            request_id=self.request_id, expected_id=self.undo_expected_id
        )
        self.writes += 1
        return ToolResult(
            {"changed": True, "receipt": receipt.summary}, receipt.summary, changed=True
        )
