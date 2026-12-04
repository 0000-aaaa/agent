"""Local read-only MCP server; stdout is reserved for the stdio protocol."""

import argparse
from datetime import date, datetime

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from assignment_agent.domain.models import TZ, identity
from assignment_agent.extensions.mcp.notices import (
    NoticeDetail,
    NoticeId,
    NoticeList,
    NoticeSummary,
    demo_notices,
)


def build_server(now: datetime) -> FastMCP:
    app = FastMCP("course-notices", log_level="WARNING")
    notices = demo_notices(now)
    readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

    @app.tool(annotations=readonly)
    def list_course_notices(course: str | None = None, since: date | None = None) -> NoticeList:
        """List recent notices, optionally filtered by course and inclusive publication date."""
        key = identity(course or "")
        aliases = {"数据库": "数据库系统", "计网": "计算机网络"}
        key = aliases.get(key, key)
        return NoticeList(
            notices=[
                NoticeSummary.model_validate(
                    item.model_dump(exclude={"source", "body", "assignment"})
                )
                for item in notices
                if key in identity(item.course) and (since is None or item.published_on >= since)
            ]
        )

    @app.tool(annotations=readonly)
    def get_course_notice(notice_id: NoticeId) -> NoticeDetail:
        """Read a notice's text, source, type and optional assignment metadata."""
        return NoticeDetail(
            notice=next((item for item in notices if item.notice_id == notice_id), None)
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", help="ISO timestamp used to anchor the fictional data.")
    args = parser.parse_args()
    now = datetime.fromisoformat(args.as_of) if args.as_of else datetime.now(TZ)
    build_server(now).run(transport="stdio")


if __name__ == "__main__":
    main()
