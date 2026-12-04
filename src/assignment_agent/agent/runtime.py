import json
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import cast
from urllib.parse import urlsplit

from openai import APIStatusError, OpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from assignment_agent.domain.models import ToolEvent
from assignment_agent.tools.registry import ToolRegistry

DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_URL = "https://api.deepseek.com"


@dataclass(frozen=True)
class ToolProgress:
    step: int
    name: str
    summary: str | None = None  # None marks the start of dispatch.
    elapsed_ms: int | None = None


ProgressListener = Callable[[ToolProgress], None]


class TurnError(ValueError):
    def __init__(self, message: str, events: list[ToolEvent]):
        super().__init__(message)
        self.events = tuple(events)


class ToolRuntime:
    """Run a bounded model → tool calls → model loop."""

    def __init__(self, *, api_key: str, model: str, base_url: str | None = None):
        endpoint = base_url or (
            DEEPSEEK_URL if model.startswith("deepseek-") else "https://api.openai.com/v1"
        )
        self.client = OpenAI(api_key=api_key, base_url=endpoint, timeout=30, max_retries=0)
        self.model = model
        self.extra_body = (
            {"thinking": {"type": "disabled"}}
            if urlsplit(endpoint).hostname == "api.deepseek.com"
            else None
        )

    def run(
        self,
        messages: list[ChatCompletionMessageParam],
        registry: ToolRegistry,
        *,
        max_rounds: int,
        max_calls: int,
        json_output: bool = False,
        on_tool_progress: ProgressListener | None = None,
    ) -> tuple[str, tuple[ToolEvent, ...]]:
        messages = list(messages)
        definitions = registry.definitions()
        events: list[ToolEvent] = []
        seen_ids: set[str] = set()
        limit_message = "本轮对话的工具调用次数已达上限"

        for round_index in range(max_rounds + 1):
            allow_tools = round_index < max_rounds and len(events) < max_calls
            try:
                result = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=definitions,
                    tool_choice="auto" if allow_tools else "none",
                    response_format={"type": "json_object" if json_output else "text"},
                    extra_body=self.extra_body,
                )
            except OpenAIError as exc:
                status = f"（HTTP {exc.status_code}）" if isinstance(exc, APIStatusError) else ""
                raise TurnError(f"模型调用失败{status}，请检查 API 配置或稍后重试", events) from exc

            choice = result.choices[0] if result.choices else None
            message = choice.message if choice else None
            calls = message.tool_calls if message else None
            if not calls:
                if getattr(choice, "finish_reason", None) == "length":
                    raise TurnError("模型回复提前截断", events)
                return (message.content or "" if message else ""), tuple(events)
            if not allow_tools or len(events) + len(calls) > max_calls:
                raise TurnError(limit_message, events)
            for call in calls:
                if call.type != "function" or not call.id or call.id in seen_ids:
                    raise TurnError("模型返回了无效的工具调用", events)
                seen_ids.add(call.id)

            # Preserve provider reasoning fields when present; never show them in the UI.
            messages.append(
                cast(
                    ChatCompletionMessageParam,
                    message.model_dump(
                        include={"role", "content", "tool_calls", "reasoning_content"},
                        exclude_none=True,
                    ),
                )
            )
            for call in calls:
                step = len(events) + 1
                name = call.function.name
                if on_tool_progress is not None:
                    on_tool_progress(ToolProgress(step, name))
                started = monotonic()
                try:
                    output, event = registry.dispatch(name, call.function.arguments)
                except Exception:
                    if on_tool_progress is not None:
                        on_tool_progress(
                            ToolProgress(
                                step, name, "工具执行中断", round((monotonic() - started) * 1000)
                            )
                        )
                    raise
                events.append(event)
                if on_tool_progress is not None:
                    on_tool_progress(
                        ToolProgress(
                            step, event.name, event.summary, round((monotonic() - started) * 1000)
                        )
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )

        raise TurnError(limit_message, events)
