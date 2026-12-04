from datetime import datetime

import pytest

from assignment_agent.agent.parsers import DemoParser
from assignment_agent.agent.workflow import AssignmentAgent
from assignment_agent.domain.models import TZ
from assignment_agent.storage.sqlite import TaskConflict, TaskStore

NOW = datetime(2026, 12, 4, 17, tzinfo=TZ)
NOTICE = "课程：数据库系统；作业：实验一；预计：120分钟"
SUPPLEMENT = "截止：明天 20:00"
UPDATE = "改期；课程：数据库系统；作业：实验一；截止：后天 21:00"


@pytest.fixture
def agent(tmp_path):
    return AssignmentAgent(DemoParser(), TaskStore(tmp_path / "assignments.sqlite3"))


def save(agent, notice=NOTICE, supplement=SUPPLEMENT):
    preview = agent.preview(notice, supplement, NOW)
    assert preview.draft is not None, preview.message
    agent.confirm(preview.draft)


def test_clarify_preview_and_reopen(agent):
    question = agent.preview(NOTICE, "", NOW)
    assert "截止日期和具体时刻" in question.message
    assert question.draft is None
    preview = agent.preview(NOTICE, SUPPLEMENT, NOW)
    assert preview.draft is not None
    assert agent.store.list_tasks() == []
    agent.confirm(preview.draft)
    [task] = TaskStore(agent.store.path).list_tasks()
    assert task.deadline == datetime(2026, 12, 5, 20, tzinfo=TZ)
    assert task.estimated_minutes == 120


def test_duplicate_explicit_reschedule_and_complete(agent):
    save(agent)
    [old] = agent.store.list_tasks()
    assert "未重复新增" in agent.preview(NOTICE, SUPPLEMENT, NOW).message
    assert "请注明「改期」" in agent.preview(NOTICE, "截止：后天 21:00", NOW).message
    save(agent, UPDATE, "")
    [new] = agent.store.list_tasks()
    assert new.id == old.id
    assert new.deadline == datetime(2026, 12, 6, 21, tzinfo=TZ)
    assert new.estimated_minutes == 120
    agent.store.complete(new.id)
    agent.store.complete(new.id)
    [finished] = TaskStore(agent.store.path).list_tasks()
    assert finished.completed and finished.version == new.version + 1
    assert agent.preview(UPDATE, "", NOW).draft is None


def test_normalized_keys_and_unknown_target(agent):
    save(agent, "课程：ＣＳ １０１；作业：Quiz １；截止：明天 20:00", "")
    assert agent.store.list_tasks()[0].estimated_minutes == 60
    result = agent.preview("改期；课程：cs 101；作业：quiz 1；截止：后天 21:00", "", NOW)
    assert result.draft is not None and result.draft.previous is not None
    assert result.draft.title == "Quiz １"
    unknown = agent.preview(UPDATE, "", NOW)
    assert unknown.draft is None and "未找到" in unknown.message
    assert len(agent.store.list_tasks()) == 1


def test_conflicting_confirmation_never_adds_or_overwrites(agent):
    preview = agent.preview(NOTICE, SUPPLEMENT, NOW)
    assert preview.draft is not None
    save(agent)
    with pytest.raises(TaskConflict):
        agent.confirm(preview.draft)
    amendment = agent.preview(UPDATE, "", NOW)
    assert amendment.draft is not None
    save(agent, UPDATE, "截止：后天 22:00")
    with pytest.raises(TaskConflict):
        agent.confirm(amendment.draft)
    [task] = agent.store.list_tasks()
    assert task.deadline.hour == 22


@pytest.mark.parametrize("deadline", ["明天", "后天 25:00", "2026-02-29 12:00", "周末"])
def test_invalid_or_vague_deadline_is_not_guessed(agent, deadline):
    preview = agent.preview(NOTICE, f"截止：{deadline}", NOW)
    assert preview.draft is None and "截止日期和具体时刻" in preview.message
