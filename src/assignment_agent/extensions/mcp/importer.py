from assignment_agent.domain.models import Draft, NoticeSource
from assignment_agent.extensions.mcp.client import CourseNoticeClient
from assignment_agent.extensions.mcp.notices import NOTICE_PROVIDER, NoticeIdArgs
from assignment_agent.tools.chat import ChatTools
from assignment_agent.tools.registry import ToolResult, rejected

IMPORT_TOOL = "import_course_notice"


def register_notice_tools(
    tools: ChatTools, client: CourseNoticeClient, *, can_import: bool
) -> None:
    client.register(tools.registry)
    if not can_import:
        return

    def import_notice(args: NoticeIdArgs) -> ToolResult:
        notice = client.observed.get(args.notice_id)
        if notice is None:
            return rejected("notice_lookup_required", "本轮须先读取该通知的正文，再导入")
        if notice.kind != "assignment":
            return rejected("not_new_assignment", "普通通知或改期通知不能自动写入")
        if notice.assignment is None:
            return rejected("incomplete_notice", "通知没有可核验的作业名称或明确截止时间")
        assignment = notice.assignment
        if assignment.deadline <= tools.now:
            return rejected("notice_expired", "通知中的作业已经截止，未自动导入")
        return tools.import_notice(
            Draft(
                "create",
                notice.course,
                assignment.title,
                assignment.deadline,
                assignment.estimated_minutes,
            ),
            NoticeSource(NOTICE_PROVIDER, notice.notice_id, notice.source, notice.title),
        )

    tools.registry.register(
        IMPORT_TOOL,
        "把本轮已读的明确新作业通知导入作业库，保留来源。仅传通知 ID；不修改已有作业。",
        NoticeIdArgs,
        import_notice,
        effect="write",
    )
