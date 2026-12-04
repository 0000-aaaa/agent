"""A stdio MCP worker backed by DeepSeek's Search API."""

import os

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from assignment_agent.extensions.mcp.web_search import (
    API_KEY_ENV,
    RESULT_LIMIT,
    SEARCH_ENDPOINT,
    Reference,
    SearchKeywords,
    SearchResponse,
)


def search_provider(query: str, api_key: str) -> SearchResponse:
    if not api_key:
        return SearchResponse(results=[], error="未配置联网搜索 Key。")
    try:
        response = httpx.post(
            SEARCH_ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "count": RESULT_LIMIT, "need_content": False},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        return SearchResponse(
            results=[], error=f"DeepSeek 搜索服务返回 HTTP {exc.response.status_code}。"
        )
    except (httpx.RequestError, ValueError):
        return SearchResponse(results=[], error="DeepSeek 搜索服务未能返回结果。")
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return SearchResponse(results=[], error="搜索服务返回了未知格式。")

    refs = []
    seen = set()
    for row in rows[:RESULT_LIMIT]:
        if not isinstance(row, dict):
            continue
        try:
            ref = Reference(
                title=str(row.get("title") or "")[:200],
                url=str(row.get("url") or ""),
                snippet=str(row.get("snippet") or "")[:400],
            )
        except ValidationError:
            continue
        if ref.url not in seen:
            refs.append(ref)
            seen.add(ref.url)
    return SearchResponse(results=refs)


def main() -> None:
    server = FastMCP("study-web", log_level="WARNING")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    def search_learning_resources(query: str) -> SearchResponse:
        """Find live, public web pages and return titles, links and snippets."""
        return search_provider(SearchKeywords(query=query).query, os.getenv(API_KEY_ENV, ""))

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
