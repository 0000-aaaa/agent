import asyncio
from datetime import timedelta
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from pydantic import ValidationError


class McpToolError(RuntimeError):
    """The service rejected the call or returned an invalid response."""


TOOL_ERRORS = (McpToolError, TimeoutError, OSError, ExceptionGroup, ValidationError, McpError)


async def call_stdio_tool(
    params: StdioServerParameters, name: str, arguments: dict[str, Any], *, timeout: float
) -> dict[str, Any]:
    async with asyncio.timeout(timeout):
        async with stdio_client(params) as (read, write):
            async with ClientSession(
                read, write, read_timeout_seconds=timedelta(seconds=timeout)
            ) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
                if result.isError or result.structuredContent is None:
                    raise McpToolError("MCP tool did not return structured data")
                return result.structuredContent
