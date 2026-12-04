from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.resources.chat.completions import Completions
from openai.types.chat import ChatCompletionMessage
from streamlit.testing.v1 import AppTest

from assignment_agent.agent.chat import ChatAgent
from assignment_agent.domain.models import TZ, Draft
from assignment_agent.storage.sqlite import TaskStore

APP = Path(__file__).resolve().parents[1] / "app.py"


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_offline_assignment_content_editor(tmp_path, monkeypatch):
    db = tmp_path / "content.sqlite3"
    monkeypatch.setenv("ASSIGNMENT_DB_PATH", str(db))
    for key in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.setenv(key, "")
    store = TaskStore(db)
    task = store.save(
        Draft("create", "数据库系统", "实验一", datetime(2030, 1, 2, 20, tzinfo=TZ), 60)
    )
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert app.dataframe[0].value["作业内容"].tolist() == ["无"]
    app.text_area(key=f"assignment_content_{task.id}_{task.version}").set_value("练习窗口函数")
    click(app, "保存作业内容")
    assert app.dataframe[0].value["作业内容"].tolist() == ["练习窗口函数"]
    [updated] = store.list_tasks()
    assert updated.content == "练习窗口函数"
    app.text_area(key=f"assignment_content_{task.id}_{updated.version}").set_value("")
    click(app, "保存作业内容")
    assert store.list_tasks()[0].content is None
    click(app, "撤销最近一次修改")
    assert store.list_tasks()[0].content == "练习窗口函数"
    assert store.receipts(limit=1)[0].undo_of is not None


def test_offline_app_full_workflow(tmp_path, monkeypatch):
    db = tmp_path / "demo.sqlite3"
    monkeypatch.setenv("ASSIGNMENT_DB_PATH", str(db))
    for key in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.setenv(key, "")
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception

    app.text_area(key="notice").set_value("课程：数据库系统；作业：实验一；预计：120分钟")
    click(app, "解析通知")
    assert any("截止日期和具体时刻" in info.value for info in app.info)
    assert not TaskStore(db).list_tasks()
    app.text_area(key="clarification").set_value("截止：明天 20:00")
    click(app, "解析通知")
    assert not TaskStore(db).list_tasks()
    click(app, "确认保存此草稿")
    [original] = TaskStore(db).list_tasks()

    click(app, "清空输入和草稿")
    assert not app.text_area(key="clarification").value
    app.text_area(key="notice").set_value(
        "课程：计算机网络；作业：抓包报告；截止：后天 20:00；预计：120分钟"
    )
    click(app, "解析通知")
    click(app, "确认保存此草稿")
    assert app.dataframe[1].value["作业"].iloc[0] == "实验一"

    click(app, "清空输入和草稿")
    app.text_area(key="notice").set_value("改期；课程：数据库系统；作业：实验一；截止：后天 21:00")
    click(app, "解析通知")
    assert any("原截止时间" in text.value for text in app.text)
    click(app, "确认保存此草稿")
    tasks = TaskStore(db).list_tasks()
    assert len(tasks) == 2 and tasks[1].id == original.id
    assert app.dataframe[1].value["作业"].iloc[0] == "抓包报告"

    click(app, "标记完成")
    assert "抓包报告" not in app.dataframe[1].value["作业"].tolist()
    assert any(task.title == "抓包报告" and task.completed for task in TaskStore(db).list_tasks())


def test_online_app_displays_real_tool_dispatch_before_confirm(tmp_path, monkeypatch):
    db = tmp_path / "online.sqlite3"
    monkeypatch.setenv("ASSIGNMENT_DB_PATH", str(db))
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_BASE_URL", "")
    store = TaskStore(db)
    original_deadline = datetime(2030, 1, 1, 20, tzinfo=TZ)
    new_deadline = datetime(2030, 1, 2, 21, tzinfo=TZ)
    store.save(Draft("create", "数据库系统", "实验一", original_deadline, 45))

    def fake_create(self, *, model, messages, **kwargs):
        assert model == "deepseek-flash"
        assert self._client.base_url.host == "api.deepseek.com"
        if messages[-1]["role"] == "user":
            message = ChatCompletionMessage.model_validate(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "find_assignment",
                                "arguments": '{"course":"数据库系统","title":"实验一"}',
                            },
                        }
                    ],
                }
            )
        else:
            assert messages[-1]["tool_call_id"] == "call_1"
            assert original_deadline.isoformat() in messages[-1]["content"]
            message = ChatCompletionMessage(
                role="assistant",
                content='{"action":"reschedule","course":"数据库系统","title":"实验一",'
                '"deadline":"2030-01-02T21:00:00+08:00"}',
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(Completions, "create", fake_create)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.text_area(key="notice").set_value("数据库系统的实验一改到 1 月 2 日晚上九点")
    click(app, "解析通知")
    assert any("find_assignment — 找到 1 项作业" in text.value for text in app.text)
    [original] = store.list_tasks()
    assert original.deadline == original_deadline
    click(app, "确认保存此草稿")
    [updated] = store.list_tasks()
    assert updated.deadline == new_deadline and updated.id == original.id


@pytest.mark.parametrize("show_trace", [False, True])
def test_online_chat_commits_and_refreshes_task_list_without_confirm(
    tmp_path, monkeypatch, show_trace
):
    db = tmp_path / "chat.sqlite3"
    monkeypatch.setenv("ASSIGNMENT_DB_PATH", str(db))
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_BASE_URL", "")
    sends = []
    progress = []
    real_respond = ChatAgent.respond

    def observe(self, *args, on_tool_progress=None, **kwargs):
        assert (on_tool_progress is not None) is show_trace
        if on_tool_progress is None:
            return real_respond(self, *args, **kwargs)

        def capture(event):
            progress.append(event)
            on_tool_progress(event)

        return real_respond(self, *args, on_tool_progress=capture, **kwargs)

    def fake_create(self, *, messages, **kwargs):
        sends.append(messages[-1])
        if messages[-1]["role"] == "user":
            message = ChatCompletionMessage.model_validate(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "create_1",
                            "type": "function",
                            "function": {
                                "name": "create_assignment",
                                "arguments": '{"course":"数据库","title":"实验一",'
                                '"deadline":"2030-01-02T21:00:00+08:00",'
                                '"deadline_quote":"2030 年 1 月 2 日晚上九点"}',
                            },
                        }
                    ],
                }
            )
        else:
            assert messages[-1]["tool_call_id"] == "create_1"
            assert len(progress) == (2 if show_trace else 0)
            if show_trace:
                assert progress[0].summary is None and "已新增" in progress[1].summary
            message = ChatCompletionMessage(role="assistant", content="已新增作业。")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(Completions, "create", fake_create)
    monkeypatch.setattr(ChatAgent, "respond", observe)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    toggle = app.toggle(key="show_live_tool_trace")
    assert not toggle.value
    if show_trace:
        toggle.set_value(True).run()
    app.chat_input[0].set_value("帮我加数据库实验一，2030 年 1 月 2 日晚上九点截止").run()
    assert not app.exception
    [task] = TaskStore(db).list_tasks()
    assert task.title == "实验一"
    assert any("create_assignment — 已新增" in text.value for text in app.text)
    assert any("回执 #1：新增" in text.value for text in app.text)
    assert app.dataframe[0].value["作业"].tolist() == ["实验一"]
    assert all(button.label != "确认保存此草稿" for button in app.button)
    app.toggle(key="show_live_tool_trace").set_value(not show_trace).run()
    assert any("回执 #1：新增" in text.value for text in app.text)
    assert len(sends) == 2 and len(TaskStore(db).list_tasks()) == 1
    reopened = AppTest.from_file(str(APP), default_timeout=20).run()
    assert any("回执 #1：新增" in text.value for text in reopened.text)
    assert len(sends) == 2


def test_ui_persists_schedule_settings_and_allows_online_complete_and_restore(
    tmp_path, monkeypatch
):
    db = tmp_path / "ui_actions.sqlite3"
    monkeypatch.setenv("ASSIGNMENT_DB_PATH", str(db))
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_BASE_URL", "")
    store = TaskStore(db)
    active = store.save(
        Draft("create", "数据库系统", "实验一", datetime(2030, 1, 2, 20, tzinfo=TZ), 60)
    )
    archived = store.save(
        Draft("create", "计算机网络", "抓包实验", datetime(2030, 1, 3, 20, tzinfo=TZ), 60)
    )
    store.update(archived, archived=True)

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    app.sidebar.number_input(key="daily_minutes").set_value(90).run()
    assert store.get_schedule_settings()[1] == 90
    app.sidebar.number_input(key="daily_minutes").set_value(60).run()
    assert store.get_schedule_settings()[1] == 60
    assert app.sidebar.number_input(key="daily_minutes").value == 60

    from datetime import time as dt_time

    app.sidebar.time_input(key="daily_start").set_value(dt_time(19, 0)).run()
    assert store.get_schedule_settings()[0] == dt_time(19, 0)
    app.sidebar.time_input(key="daily_start").set_value(dt_time(20, 0)).run()
    assert store.get_schedule_settings()[0] == dt_time(20, 0)
    assert app.sidebar.time_input(key="daily_start").value == dt_time(20, 0)

    click(app, "标记完成")
    assert store.find(active.course, active.title).completed

    click(app, "恢复选中作业")
    restored = store.find(archived.course, archived.title)
    assert restored is not None and not restored.archived and restored.id == archived.id

    reopened = AppTest.from_file(str(APP), default_timeout=20).run()
    assert reopened.sidebar.number_input(key="daily_minutes").value == 60
    assert reopened.sidebar.time_input(key="daily_start").value == dt_time(20, 0)
