import re
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal
from unicodedata import normalize
from zoneinfo import ZoneInfo

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    field_validator,
)

TZ = ZoneInfo("Asia/Shanghai")
TaskText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
MAX_CONTENT_LENGTH = 2000
AssignmentContent = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CONTENT_LENGTH)
]
Minutes = Annotated[StrictInt, Field(ge=1, le=2400)]


def require_iso_datetime(value: object) -> object:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}"
        r"(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:[0-9]{2})",
        value,
    ):
        return value
    raise ValueError("截止时间必须是带时区的 ISO 8601 日期时间")


def identity(text: str) -> str:
    """Unify width, case, and whitespace for stable task matching."""
    return " ".join(normalize("NFKC", text).split()).casefold()


class NoticeFields(BaseModel):
    """A proposal from a parser; missing fields must be handled by the workflow."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["create", "reschedule", "unknown"]
    course: TaskText | None = None
    title: TaskText | None = None
    deadline: AwareDatetime | None = None
    estimated_minutes: Minutes | None = None

    @field_validator("deadline", mode="before")
    @classmethod
    def validate_deadline(cls, value: object) -> object:
        return require_iso_datetime(value)


@dataclass(frozen=True)
class ToolEvent:
    name: str
    summary: str
    changed: bool = False
    error_code: str | None = None


@dataclass(frozen=True)
class NoticeAnalysis:
    fields: NoticeFields
    tool_events: tuple[ToolEvent, ...] = ()


@dataclass(frozen=True)
class Task:
    id: int
    course: str
    title: str
    deadline: datetime
    estimated_minutes: int
    completed: bool
    version: int
    archived: bool = False
    content: str | None = None


@dataclass(frozen=True)
class NoticeSource:
    provider: str
    notice_id: str
    label: str
    title: str


@dataclass(frozen=True)
class Draft:
    action: Literal["create", "reschedule"]
    course: str
    title: str
    deadline: datetime
    estimated_minutes: int
    previous: Task | None = None
    content: str | None = None


@dataclass(frozen=True)
class Preview:
    message: str
    draft: Draft | None = None
    tool_events: tuple[ToolEvent, ...] = ()
