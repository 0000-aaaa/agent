from datetime import datetime, time

from assignment_agent.domain.models import TZ, Task
from assignment_agent.domain.planner import build_plan

NOW = datetime(2026, 12, 4, 18, 30, 45, tzinfo=TZ)


def task(id_, deadline, minutes, completed=False):
    return Task(id_, "课程", f"作业{id_}", deadline, minutes, completed, 1)


def test_plan_respects_now_budget_deadlines_and_completed_tasks():
    overdue = task(1, datetime(2026, 12, 4, 18, tzinfo=TZ), 10)
    soon = task(2, datetime(2026, 12, 4, 19, 0, tzinfo=TZ), 55)
    next_day = task(3, datetime(2026, 12, 5, 23, tzinfo=TZ), 90)
    completed = task(4, datetime(2026, 12, 4, 20, tzinfo=TZ), 40, completed=True)

    plan = build_plan([next_day, overdue, completed, soon], NOW, time(18), 60)
    assert [(slot.task.id, slot.minutes) for slot in plan.sessions] == [(2, 29), (3, 60)]
    assert [(rest.task.id, rest.minutes, rest.reason) for rest in plan.unscheduled] == [
        (1, 10, "已截止"),
        (2, 26, "截止前空闲不足"),
        (3, 30, "截止前空闲不足"),
    ]
    assert plan.sessions[0].start >= NOW
    assert all(slot.end <= slot.task.deadline for slot in plan.sessions)
    assert plan.sessions[0].end <= plan.sessions[1].start


def test_overlapping_demand_splits_into_nonoverlapping_sessions():
    deadline = datetime(2026, 12, 7, 22, tzinfo=TZ)
    plan = build_plan([task(2, deadline, 40), task(1, deadline, 40)], NOW, time(20), 60)
    assert [(s.task.id, s.minutes) for s in plan.sessions] == [(1, 40), (2, 20), (2, 20)]
    assert plan.sessions[0].end == plan.sessions[1].start
    assert not plan.unscheduled


def test_seven_days_and_midnight_cap():
    far = task(1, datetime(2026, 12, 31, 20, tzinfo=TZ), 300)
    plan = build_plan([far], NOW, time(23, 45), 60)
    assert len(plan.sessions) == 7
    assert all(s.minutes == 15 and s.end.time() == time.min for s in plan.sessions)
    [remainder] = plan.unscheduled
    assert remainder.minutes == 195
    assert remainder.reason == "未来 7 天容量不足"
