from dataclasses import dataclass
from datetime import datetime, time, timedelta

from assignment_agent.domain.models import TZ, Task

MINUTE = timedelta(minutes=1)
HORIZON_DAYS = 7


@dataclass(frozen=True)
class Session:
    task: Task
    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        return (self.end - self.start) // MINUTE


@dataclass(frozen=True)
class Remainder:
    task: Task
    minutes: int
    reason: str


@dataclass(frozen=True)
class Plan:
    sessions: list[Session]
    unscheduled: list[Remainder]


def build_plan(tasks: list[Task], now: datetime, daily_start: time, daily_minutes: int) -> Plan:
    if daily_start.tzinfo is not None or not 1 <= daily_minutes <= 480:
        raise ValueError("use a local start time and a daily budget of 1–480 minutes")
    now = now.astimezone(TZ)
    next_minute = now.replace(second=0, microsecond=0)
    if next_minute < now:
        next_minute += MINUTE

    windows = []
    horizon_end = datetime.combine(now.date() + timedelta(days=HORIZON_DAYS), time.min, TZ)
    for offset in range(HORIZON_DAYS):
        day = now.date() + timedelta(days=offset)
        start = datetime.combine(day, daily_start.replace(second=0, microsecond=0), TZ)
        midnight = datetime.combine(day + timedelta(days=1), time.min, TZ)
        end = min(start + daily_minutes * MINUTE, midnight)
        windows.append((max(start, next_minute), end))

    sessions = []
    unscheduled = []
    upcoming = sorted(
        (task for task in tasks if not task.completed and not task.archived),
        key=lambda task: (task.deadline, task.id),
    )
    for task in upcoming:
        left = task.estimated_minutes
        if task.deadline <= now:
            unscheduled.append(Remainder(task, left, "已截止"))
            continue
        for i, (start, end) in enumerate(windows):
            minutes = min(left, (min(end, task.deadline) - start) // MINUTE)
            if minutes <= 0:
                continue
            stop = start + minutes * MINUTE
            sessions.append(Session(task, start, stop))
            windows[i] = (stop, end)
            left -= minutes
            if not left:
                break
        if left:
            reason = "截止前空闲不足" if task.deadline <= horizon_end else "未来 7 天容量不足"
            unscheduled.append(Remainder(task, left, reason))
    sessions.sort(key=lambda slot: slot.start)
    return Plan(sessions, unscheduled)
