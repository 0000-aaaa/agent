import asyncio
import sys
from datetime import datetime
from typing import Any

from mcp import StdioServerParameters

from assignment_agent.extensions.mcp.notices import (
    Notice,
    NoticeDetail,
    NoticeIdArgs,
    NoticeList,
    NoticeListArgs,
)
from assignment_agent.extensions.mcp.transport import TOOL_ERRORS, call_stdio_tool
from assignment_agent.tools.registry import ToolRegistry, ToolResult, rejected

# A healthy call costs about 0.5 s; the ceiling only covers a busy machine's cold start.
TIMEOUT = 12
LIST_TOOL = "mcp__course_notices__list_course_notices"
DETAIL_TOOL = "mcp__course_notices__get_course_notice"


class CourseNoticeClient:
    def __init__(self, now: datetime):
        self.params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "assignment_agent.extensions.mcp.server", "--as-of", now.isoformat()],
        )
        self.observed: dict[str, Notice] = {}

    async def _invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return await call_stdio_tool(self.params, name, arguments, timeout=TIMEOUT)

    def list(self, args: NoticeListArgs) -> ToolResult:
        try:
            data = NoticeList.model_validate(
                asyncio.run(
                    self._invoke(
                        "list_course_notices", args.model_dump(mode="json", exclude_none=True)
                    )
                )
            )
        except TOOL_ERRORS:
            return rejected("notice_service_error", "课程通知 MCP 暂不可用")
        return ToolResult(
            data.model_dump(mode="json"), f"从课程通知 MCP 找到 {len(data.notices)} 条"
        )

    def detail(self, args: NoticeIdArgs) -> ToolResult:
        try:
            data = NoticeDetail.model_validate(
                asyncio.run(self._invoke("get_course_notice", args.model_dump(mode="json")))
            )
        except TOOL_ERRORS:
            return rejected("notice_service_error", "课程通知 MCP 暂不可用")
        notice = data.notice
        if notice is None:
            return rejected("notice_not_found", "没有找到指定通知")
        if notice.notice_id != args.notice_id:
            return rejected("notice_service_error", "MCP 返回的通知 ID 不匹配")
        self.observed[notice.notice_id] = notice
        return ToolResult(
            data.model_dump(mode="json"), f"已读取通知 {notice.notice_id}：{notice.title}"
        )

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            LIST_TOOL,
            "从本地课程通知 MCP 查询近期通知，可传课程和起始日期。",
            NoticeListArgs,
            self.list,
            effect="read",
        )
        registry.register(
            DETAIL_TOOL,
            "读取通知正文和来源，并取得可信的作业元数据（如有）。",
            NoticeIdArgs,
            self.detail,
            effect="read",
        )
