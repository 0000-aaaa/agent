import asyncio
import ipaddress
import os
import re
import sys
from collections.abc import Mapping
from typing import Annotated
from urllib.parse import urlsplit

from mcp import StdioServerParameters
from pydantic import Field, StringConstraints, field_validator

from assignment_agent.domain.models import Task
from assignment_agent.extensions.mcp.transport import TOOL_ERRORS, call_stdio_tool
from assignment_agent.tools.common import IdArgs, ToolArgs
from assignment_agent.tools.registry import ToolRegistry, ToolResult, rejected

SEARCH_TOOL = "mcp__study_web__search_learning_resources"
READ_TOOL = "get_study_assignment"
SEARCH_ENDPOINT = "https://api.deepseek.com/v1/tools/search"
API_KEY_ENV = "ASSIGNMENT_WEB_SEARCH_KEY"
RESULT_LIMIT = 5
DNS_LABEL = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
DNS_TLD = re.compile(r"^(?:[a-z]{2,}|xn--[a-z0-9-]{2,})$")
NAT64_NETWORKS = (
    ipaddress.IPv6Network("64:ff9b::/96"),
    ipaddress.IPv6Network("64:ff9b:1::/48"),
)


def configured_search_key() -> str:
    if api_key := os.getenv("WEB_SEARCH_API_KEY", "").strip():
        return api_key
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    official = (
        urlsplit(base_url).hostname == "api.deepseek.com"
        if base_url
        else not model or model.startswith("deepseek-")
    )
    return os.getenv("LLM_API_KEY", "").strip() if official else ""


class SearchKeywords(ToolArgs):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class Reference(ToolArgs):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    url: Annotated[str, Field(min_length=8, max_length=2000)]
    snippet: Annotated[str, Field(max_length=400)] = ""

    @field_validator("url")
    @classmethod
    def public_link(cls, value: str) -> str:
        if any(
            char.isspace() or ord(char) < 32 or ord(char) == 127 or char == "\\" for char in value
        ):
            raise ValueError("Invalid web link")
        parts = urlsplit(value)
        try:
            port = parts.port
        except ValueError as exc:
            raise ValueError("Invalid web link") from exc
        if port == 0:
            raise ValueError("Invalid web link")
        raw_host = parts.hostname or ""
        if raw_host.endswith("..") or "%" in raw_host:
            raise ValueError("Invalid web link")
        host = raw_host.rstrip(".").lower()
        if (
            parts.scheme not in ("http", "https")
            or not host
            or host == "localhost"
            or host.endswith((".localhost", ".local", ".localdomain", ".internal", ".home.arpa"))
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError("Invalid web link")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            labels = host.split(".")
            if (
                len(labels) < 2
                or len(host) > 253
                or not all(DNS_LABEL.fullmatch(label) for label in labels)
                or not DNS_TLD.fullmatch(labels[-1])
            ):
                raise ValueError("Invalid web link") from None
        else:
            if not _is_public_ip(ip):
                raise ValueError("Invalid web link")
        return value


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(ip.ipv4_mapped)
        if any(ip in net for net in NAT64_NETWORKS):
            return False
    return bool(
        ip.is_global
        and not (
            ip.is_multicast
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_unspecified
        )
    )


class SearchResponse(ToolArgs):
    results: Annotated[list[Reference], Field(max_length=RESULT_LIMIT)]
    error: str | None = None


class StudyWebTools:
    def __init__(self, observed: Mapping[int, Task], api_key: str):
        self.observed = observed
        self.api_key = api_key
        self.task: Task | None = None
        self.attempted = False
        self.results: tuple[Reference, ...] = ()
        self.failure: str | None = None

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            READ_TOOL,
            "按 task_id 读取本轮通过 find_assignment 或 search_assignments 查到的目标作业内容。联网前先调用。",
            IdArgs,
            self.read_assignment,
            effect="read",
        )
        registry.register(
            SEARCH_TOOL,
            "按已读作业内容提炼 1–128 字关键词，联网检索复习资料。每轮最多调用一次。",
            SearchKeywords,
            self.search,
            effect="read",
        )

    def read_assignment(self, args: IdArgs) -> ToolResult:
        task = self.observed.get(args.task_id)
        if task is None or task.archived:
            return rejected("lookup_required", "请先查询本轮实际指向的未归档作业")
        if self.task is not None and task.id != self.task.id:
            return rejected("study_target_locked", "本轮只能检索一项作业")
        self.task = task
        if not task.content:
            return rejected("content_required", self.missing_content_message(task))
        return ToolResult(
            {
                "id": task.id,
                "course": task.course,
                "title": task.title,
                "content": task.content,
            },
            f"已读取作业 #{task.id} 的内容",
        )

    @staticmethod
    def missing_content_message(task: Task) -> str:
        return f"作业 #{task.id}「{task.title}」还没有作业内容。请先补充题目或知识点，再要求搜索。"

    def search(self, args: SearchKeywords) -> ToolResult:
        if self.task is None or not self.task.content:
            return rejected("content_required", "请先读取有内容的目标作业")
        if self.attempted:
            return rejected("search_limit", "本轮已调用过联网搜索")
        self.attempted = True
        if not self.api_key:
            self.failure = "未配置 DeepSeek 搜索 Key，未联网。可在 .env 设置 WEB_SEARCH_API_KEY。"
            return rejected("search_unavailable", self.failure)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "assignment_agent.extensions.mcp.web_server"],
            env={API_KEY_ENV: self.api_key},
        )
        try:
            response = SearchResponse.model_validate(
                asyncio.run(
                    call_stdio_tool(
                        params, "search_learning_resources", args.model_dump(), timeout=16
                    )
                )
            )
        except TOOL_ERRORS:
            self.failure = "联网搜索 MCP 暂不可用。"
            return rejected("search_unavailable", self.failure)
        if response.error is not None:
            self.failure = response.error
            return rejected("search_unavailable", self.failure)
        self.results = tuple(response.results)
        return ToolResult(
            {
                "results": [
                    {
                        "index": i,
                        "title": item.title,
                        "snippet": item.snippet,
                        "site": urlsplit(item.url).hostname,
                    }
                    for i, item in enumerate(self.results, 1)
                ]
            },
            f"已联网检索，返回 {len(self.results)} 条来源",
        )
