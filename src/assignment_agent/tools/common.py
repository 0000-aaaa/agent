from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from assignment_agent.domain.models import TZ, Task, TaskText

TaskId = Annotated[StrictInt, Field(ge=1, le=2**63 - 1)]


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IdArgs(ToolArgs):
    task_id: TaskId


class CourseArgs(ToolArgs):
    course: TaskText


class FindArgs(CourseArgs):
    title: TaskText


def task_details(task: Task) -> dict[str, object]:
    return {
        "course": task.course,
        "title": task.title,
        "deadline": task.deadline.astimezone(TZ).isoformat(timespec="seconds"),
        "completed": task.completed,
    }
