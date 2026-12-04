import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ValidationError

from assignment_agent.domain.models import ToolEvent

ToolEffect = Literal["read", "write"]


@dataclass(frozen=True)
class ToolResult:
    data: dict[str, object]
    summary: str
    changed: bool = False


def rejected(code: str, summary: str, **details: object) -> ToolResult:
    return ToolResult({"error": code, **details}, summary)


@dataclass(frozen=True)
class RegisteredTool:
    definition: ChatCompletionToolParam
    effect: ToolEffect
    invoke: Callable[[str], ToolResult]


class ToolRegistry:
    """Keep the advertised schema, validation, and handler in a single registration."""

    def __init__(
        self,
        *,
        read_only: bool = False,
        write_guard: Callable[[str], ToolResult | None] | None = None,
        error_handler: Callable[[Exception], ToolResult | None] | None = None,
    ):
        self._tools: dict[str, RegisteredTool] = {}
        self._read_only = read_only
        self._write_guard = write_guard
        self._error_handler = error_handler

    def register[Args: BaseModel](
        self,
        name: str,
        description: str,
        arguments: type[Args],
        handler: Callable[[Args], ToolResult],
        *,
        effect: ToolEffect,
    ) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError(f"Invalid tool name: {name!r}")
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        if effect not in ("read", "write"):
            raise ValueError(f"Invalid tool effect: {effect}")
        if self._read_only and effect == "write":
            raise ValueError(f"Cannot register write tool in a read-only registry: {name}")

        def invoke(raw: str) -> ToolResult:
            try:
                args = arguments.model_validate_json(raw)
            except ValidationError:
                return rejected("invalid_arguments", "参数无效，未执行")
            return handler(args)

        definition: ChatCompletionToolParam = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": arguments.model_json_schema(),
            },
        }
        self._tools[name] = RegisteredTool(definition, effect, invoke)

    def definitions(self) -> list[ChatCompletionToolParam]:
        return [tool.definition for tool in self._tools.values()]

    def dispatch(self, name: str, arguments: str) -> tuple[dict[str, object], ToolEvent]:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": "unknown_tool"}, ToolEvent("unknown_tool", "未执行未注册工具")

        try:
            denied = (
                self._write_guard(name) if tool.effect == "write" and self._write_guard else None
            )
            reply = denied if denied is not None else tool.invoke(arguments)
        except Exception as exc:
            handled = self._error_handler(exc) if self._error_handler else None
            if handled is None:
                raise
            reply = handled
        code = reply.data.get("error")
        return reply.data, ToolEvent(
            name, reply.summary, reply.changed, error_code=code if isinstance(code, str) else None
        )
