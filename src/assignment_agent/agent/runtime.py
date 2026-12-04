import json
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import cast
from urllib.parse import urlsplit

from openai import APIStatusError, OpenAI, OpenAIError
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
    ChatCompletionToolChoiceOptionParam,
)
from openai.types.shared_params import ResponseFormatJSONObject, ResponseFormatText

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


@dataclass
class Usage:
    """Cumulative model usage of one runtime, across every turn it has served."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def record(self, usage: CompletionUsage | None) -> None:
        self.requests += 1
        if usage is not None:
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens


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
        self.usage = Usage()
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
        events: list[ToolEvent] = []
        seen_ids: set[str] = set()
        limit_message = "本轮对话的工具调用次数已达上限"
        response_format: ResponseFormatJSONObject | ResponseFormatText = (
            {"type": "json_object"} if json_output else {"type": "text"}
        )

        for round_index in range(max_rounds + 1):
            allow_tools = round_index < max_rounds and len(events) < max_calls
            tool_choice: ChatCompletionToolChoiceOptionParam = "auto" if allow_tools else "none"
            try:
                result = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    # Re-read each round: a tool call may register more tools (see load_skill).
                    tools=registry.definitions(),
                    tool_choice=tool_choice,
                    response_format=response_format,
                    extra_body=self.extra_body,
                )
            except OpenAIError as exc:
                status = f"（HTTP {exc.status_code}）" if isinstance(exc, APIStatusError) else ""
                raise TurnError(f"模型调用失败{status}，请检查 API 配置或稍后重试", events) from exc
            self.usage.record(getattr(result, "usage", None))

            choice = result.choices[0] if result.choices else None
            message = choice.message if choice else None
            if message is None or not message.tool_calls:
                if getattr(choice, "finish_reason", None) == "length":
                    raise TurnError("模型回复提前截断", events)
                return (message.content or "" if message else ""), tuple(events)
            if not allow_tools or len(events) + len(message.tool_calls) > max_calls:
                raise TurnError(limit_message, events)
            calls: list[ChatCompletionMessageFunctionToolCall] = []
            for call in message.tool_calls:
                if (
                    not isinstance(call, ChatCompletionMessageFunctionToolCall)
                    or not call.id
                    or call.id in seen_ids
                ):
                    raise TurnError("模型返回了无效的工具调用", events)
                seen_ids.add(call.id)
                calls.append(call)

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
