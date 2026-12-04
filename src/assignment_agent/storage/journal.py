import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime

from assignment_agent.domain.models import TZ, Task


@dataclass(frozen=True)
class Receipt:
    id: int
    request_id: str | None
    action: str
    before: Task | None
    after: Task
    undo_of: int | None
    undone: bool

    @property
    def summary(self) -> str:
        fields = (
            ("course", "课程"),
            ("title", "作业名"),
            ("deadline", "截止"),
            ("estimated_minutes", "预计分钟"),
            ("completed", "完成"),
            ("archived", "回收区"),
            ("content", "作业内容"),
        )

        def display(value: object) -> str:
            if value is None:
                return "无"
            if isinstance(value, datetime):
                return value.astimezone(TZ).strftime("%Y-%m-%d %H:%M")
            if isinstance(value, bool):
                return "是" if value else "否"
            text = " ".join(str(value).split())
            return text if len(text) <= 100 else text[:100] + "…"

        task = f"#{self.after.id} {self.after.course} / {self.after.title}"
        if self.before is None:
            content = f"，作业内容 {display(self.after.content)}" if self.after.content else ""
            return f"回执 #{self.id}：新增 {task}，截止 {display(self.after.deadline)}{content}"
        changes = []
        for field, label in fields:
            old, new = getattr(self.before, field), getattr(self.after, field)
            if old != new:
                changes.append(f"{label} {display(old)} → {display(new)}")
        undo = f"（撤销回执 #{self.undo_of}）" if self.undo_of is not None else ""
        return f"回执 #{self.id}{undo}：{task}；{'，'.join(changes) or '没有字段变化'}"


def create_journal(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS operations (
        id INTEGER PRIMARY KEY,
        request_id TEXT,
        action TEXT NOT NULL,
        task_id INTEGER NOT NULL,
        before_json TEXT,
        after_json TEXT NOT NULL,
        undo_of INTEGER UNIQUE,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS operations_request ON operations(request_id, id)")
    db.execute("""CREATE TABLE IF NOT EXISTS chat_requests (
        id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")


def record(
    db: sqlite3.Connection,
    action: str,
    before: Task | None,
    after: Task,
    request_id: str | None,
    *,
    undo_of: int | None = None,
) -> None:
    def snapshot(task: Task) -> str:
        return json.dumps(
            {**asdict(task), "deadline": task.deadline.isoformat()}, ensure_ascii=False
        )

    db.execute(
        """INSERT INTO operations (request_id, action, task_id, before_json, after_json, undo_of)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            request_id,
            action,
            after.id,
            snapshot(before) if before else None,
            snapshot(after),
            undo_of,
        ),
    )


def read_receipt(row: sqlite3.Row) -> Receipt:
    def snapshot(value: str) -> Task:
        data = json.loads(value)
        data["deadline"] = datetime.fromisoformat(data["deadline"])
        return Task(**data)

    return Receipt(
        row["id"],
        row["request_id"],
        row["action"],
        snapshot(row["before_json"]) if row["before_json"] else None,
        snapshot(row["after_json"]),
        row["undo_of"],
        bool(row["undone"]),
    )
