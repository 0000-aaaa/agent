import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, time
from pathlib import Path
from typing import Final

from assignment_agent.domain.models import (
    MAX_CONTENT_LENGTH,
    TZ,
    Draft,
    NoticeSource,
    Task,
    identity,
)
from assignment_agent.storage.journal import Receipt, create_journal, read_receipt, record

DEFAULT_DAILY_START = time(18, 0)
DEFAULT_DAILY_MINUTES = 120
REQUIRED_TABLES = frozenset({"tasks", "operations", "chat_requests", "notice_sources", "settings"})


class _Unchanged:
    pass


UNCHANGED: Final = _Unchanged()


def normalize_content(value: str | None) -> str | None:
    text = value.strip() if value is not None else ""
    if len(text) > MAX_CONTENT_LENGTH:
        raise ValueError(f"作业内容不能超过 {MAX_CONTENT_LENGTH} 字")
    return None if text in {"", "无"} else text


class TaskConflict(ValueError):
    """The persisted state no longer matches the draft."""


class ArchivedTaskConflict(TaskConflict):
    """A matching task is in the recycle bin."""


class NoticeAlreadyImported(TaskConflict):
    def __init__(self, task_id: int):
        self.task_id = task_id
        super().__init__(f"通知已导入为作业 #{task_id}，未重复新增。")


class TaskStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._schema_ready():
            return
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""
                    CREATE TABLE IF NOT EXISTS tasks (
                        id INTEGER PRIMARY KEY,
                        course TEXT NOT NULL,
                        title TEXT NOT NULL,
                        course_key TEXT NOT NULL,
                        title_key TEXT NOT NULL,
                        deadline TEXT NOT NULL,
                        estimated_minutes INTEGER NOT NULL CHECK(estimated_minutes BETWEEN 1 AND 2400),
                        completed INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0, 1)),
                        version INTEGER NOT NULL DEFAULT 1,
                        archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0, 1)),
                        content TEXT,
                        UNIQUE(course_key, title_key)
                    )
                """)
                columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
                if "archived" not in columns:
                    db.execute(
                        "ALTER TABLE tasks ADD COLUMN archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0, 1))"
                    )
                if "content" not in columns:
                    db.execute("ALTER TABLE tasks ADD COLUMN content TEXT")
                create_journal(db)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS notice_sources (
                        provider TEXT NOT NULL, notice_id TEXT NOT NULL,
                        task_id INTEGER NOT NULL UNIQUE REFERENCES tasks(id),
                        label TEXT NOT NULL, title TEXT NOT NULL,
                        PRIMARY KEY (provider, notice_id)
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                """)

    def _schema_ready(self) -> bool:
        if not self.path.exists():
            return False
        with closing(self._connect()) as db:
            mode = db.execute("PRAGMA journal_mode").fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                return False
            tables = {
                row["name"]
                for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            if not REQUIRED_TABLES <= tables:
                return False
            indexes = {
                row["name"]
                for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
            }
            if "operations_request" not in indexes:
                return False
            columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
            return {"archived", "content"} <= columns

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 5000")
        return db

    def get_schedule_settings(self) -> tuple[time, int]:
        with closing(self._connect()) as db:
            rows = {
                row["key"]: row["value"]
                for row in db.execute(
                    "SELECT key, value FROM settings WHERE key IN ('daily_start', 'daily_minutes')"
                )
            }
        start = DEFAULT_DAILY_START
        if raw_start := rows.get("daily_start"):
            try:
                parsed = time.fromisoformat(raw_start)
                if parsed.tzinfo is None:
                    start = parsed.replace(second=0, microsecond=0)
            except ValueError:
                pass
        minutes = DEFAULT_DAILY_MINUTES
        if raw_minutes := rows.get("daily_minutes"):
            try:
                parsed_minutes = int(raw_minutes)
                if 1 <= parsed_minutes <= 480:
                    minutes = parsed_minutes
            except ValueError:
                pass
        return start, minutes

    def save_schedule_settings(self, daily_start: time, daily_minutes: int) -> None:
        if daily_start.tzinfo is not None or not 1 <= daily_minutes <= 480:
            raise ValueError("use a local start time and a daily budget of 1–480 minutes")
        start_text = daily_start.replace(second=0, microsecond=0).isoformat(timespec="minutes")
        minutes_text = str(daily_minutes)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(
                """INSERT INTO settings (key, value) VALUES (?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                [("daily_start", start_text), ("daily_minutes", minutes_text)],
            )

    @staticmethod
    def _task(row: sqlite3.Row) -> Task:
        return Task(
            id=row["id"],
            course=row["course"],
            title=row["title"],
            deadline=datetime.fromisoformat(row["deadline"]),
            estimated_minutes=row["estimated_minutes"],
            completed=bool(row["completed"]),
            version=row["version"],
            archived=bool(row["archived"]),
            content=row["content"],
        )

    def find(self, course: str, title: str) -> Task | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM tasks WHERE course_key = ? AND title_key = ? AND archived = 0",
                (identity(course), identity(title)),
            ).fetchone()
        return self._task(row) if row is not None else None

    def list_tasks(self) -> list[Task]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM tasks WHERE archived = 0 ORDER BY completed, deadline, id"
            ).fetchall()
        return [self._task(row) for row in rows]

    def claim_request(self, request_id: str) -> bool:
        with closing(self._connect()) as db, db:
            row = db.execute(
                "INSERT INTO chat_requests(id) VALUES (?) ON CONFLICT(id) DO NOTHING RETURNING id",
                (request_id,),
            ).fetchone()
            return row is not None

    def receipts(self, *, request_id: str | None = None, limit: int = 12) -> list[Receipt]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT op.*, EXISTS(SELECT 1 FROM operations u WHERE u.undo_of = op.id) AS undone
                   FROM operations op WHERE (? IS NULL OR op.request_id = ?)
                   ORDER BY op.id DESC LIMIT ?""",
                (request_id, request_id, limit),
            )
            return [read_receipt(row) for row in rows]

    def list_pending_for_course(self, course: str, *, limit: int) -> list[Task]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT * FROM tasks WHERE course_key = ? AND completed = 0 AND archived = 0
                   ORDER BY deadline, id LIMIT ?""",
                (identity(course), limit),
            ).fetchall()
        return [self._task(row) for row in rows]

    def search(
        self,
        *,
        course: str | None,
        keyword: str | None,
        status: str,
        limit: int,
        offset: int = 0,
        task_id: int | None = None,
    ) -> list[Task]:
        state = {
            "active": "archived = 0",
            "pending": "archived = 0 AND completed = 0",
            "completed": "archived = 0 AND completed = 1",
            "archived": "archived = 1",
        }[status]
        with closing(self._connect()) as db:
            rows = db.execute(
                f"""SELECT * FROM tasks WHERE {state}
                    AND (? IS NULL OR id = ?)
                    AND (? IS NULL OR instr(course_key, ?) > 0)
                    AND (? IS NULL OR instr(title_key, ?) > 0)
                    ORDER BY deadline, id LIMIT ? OFFSET ?""",
                (
                    task_id,
                    task_id,
                    course,
                    identity(course) if course else None,
                    keyword,
                    identity(keyword) if keyword else None,
                    limit,
                    offset,
                ),
            ).fetchall()
        return [self._task(row) for row in rows]

    def notice_sources(self) -> dict[int, NoticeSource]:
        with closing(self._connect()) as db:
            return {
                row["task_id"]: NoticeSource(
                    row["provider"], row["notice_id"], row["label"], row["title"]
                )
                for row in db.execute("SELECT * FROM notice_sources")
            }

    def save(
        self, draft: Draft, *, request_id: str | None = None, source: NoticeSource | None = None
    ) -> Task:
        if source is not None and draft.action != "create":
            raise ValueError("A notice source can only be attached to a new task")
        deadline = draft.deadline.astimezone(TZ).isoformat(timespec="microseconds")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if source is not None:
                existing = db.execute(
                    "SELECT task_id FROM notice_sources WHERE provider = ? AND notice_id = ?",
                    (source.provider, source.notice_id),
                ).fetchone()
                if existing is not None:
                    raise NoticeAlreadyImported(existing["task_id"])
            if draft.action == "create":
                row = db.execute(
                    """INSERT INTO tasks
                        (course, title, course_key, title_key, deadline, estimated_minutes, content)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(course_key, title_key) DO NOTHING RETURNING *""",
                    (
                        draft.course,
                        draft.title,
                        identity(draft.course),
                        identity(draft.title),
                        deadline,
                        draft.estimated_minutes,
                        normalize_content(draft.content),
                    ),
                ).fetchone()
                if row is None:
                    old = db.execute(
                        "SELECT archived FROM tasks WHERE course_key = ? AND title_key = ?",
                        (identity(draft.course), identity(draft.title)),
                    ).fetchone()
                    if old is not None and old["archived"]:
                        raise ArchivedTaskConflict("同名作业在回收区，可先恢复原记录。")
            else:
                previous = draft.previous
                if previous is None:
                    raise TaskConflict("改期草稿缺少原任务，请重新解析。")
                row = db.execute(
                    """UPDATE tasks
                        SET deadline = ?, estimated_minutes = ?, version = version + 1
                        WHERE id = ? AND version = ? AND completed = 0 AND archived = 0 RETURNING *""",
                    (deadline, draft.estimated_minutes, previous.id, previous.version),
                ).fetchone()
            if row is None:
                raise TaskConflict("任务已经存在或已被其他操作更新，请重新解析。")
            task = self._task(row)
            if source is not None:
                db.execute(
                    """INSERT INTO notice_sources (provider, notice_id, task_id, label, title)
                       VALUES (?, ?, ?, ?, ?)""",
                    (source.provider, source.notice_id, task.id, source.label, source.title),
                )
            record(db, draft.action, draft.previous, task, request_id)
            return task

    def update(
        self,
        previous: Task,
        *,
        course: str | None = None,
        title: str | None = None,
        deadline: datetime | None = None,
        estimated_minutes: int | None = None,
        completed: bool | None = None,
        archived: bool | None = None,
        content: str | None | _Unchanged = UNCHANGED,
        request_id: str | None = None,
    ) -> Task:
        wanted = replace(
            previous,
            course=previous.course if course is None else course,
            title=previous.title if title is None else title,
            deadline=previous.deadline if deadline is None else deadline,
            estimated_minutes=previous.estimated_minutes
            if estimated_minutes is None
            else estimated_minutes,
            completed=previous.completed if completed is None else completed,
            archived=previous.archived if archived is None else archived,
            content=previous.content
            if isinstance(content, _Unchanged)
            else normalize_content(content),
        )
        with closing(self._connect()) as db, db:
            task = self._apply(db, previous, wanted)
            action = (
                ("delete" if wanted.archived else "restore")
                if wanted.archived != previous.archived
                else "update"
            )
            record(db, action, previous, task, request_id)
            return task

    def _apply(self, db: sqlite3.Connection, old: Task, wanted: Task) -> Task:
        try:
            row = db.execute(
                """UPDATE tasks
                   SET course = ?, title = ?, course_key = ?, title_key = ?, deadline = ?,
                       estimated_minutes = ?, completed = ?, archived = ?, content = ?, version = version + 1
                   WHERE id = ? AND version = ? RETURNING *""",
                (
                    wanted.course,
                    wanted.title,
                    identity(wanted.course),
                    identity(wanted.title),
                    wanted.deadline.astimezone(TZ).isoformat(timespec="microseconds"),
                    wanted.estimated_minutes,
                    int(wanted.completed),
                    int(wanted.archived),
                    wanted.content,
                    old.id,
                    old.version,
                ),
            ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise TaskConflict("同课程的同名作业已存在（也可能位于回收区）。") from exc
        if row is None:
            raise TaskConflict("作业已发生变化，请重新查询后再修改。")
        return self._task(row)

    @staticmethod
    def _undo_candidate(db: sqlite3.Connection) -> sqlite3.Row | None:
        return db.execute(
            """SELECT op.*, 0 AS undone FROM operations op WHERE op.undo_of IS NULL
               AND NOT EXISTS (SELECT 1 FROM operations u WHERE u.undo_of = op.id)
               ORDER BY op.id DESC LIMIT 1"""
        ).fetchone()

    def latest_undoable_id(self) -> int | None:
        with closing(self._connect()) as db:
            row = self._undo_candidate(db)
            return row["id"] if row is not None else None

    def undo_latest(self, *, request_id: str | None, expected_id: int | None = None) -> Receipt:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._undo_candidate(db)
            if row is None:
                raise TaskConflict("没有可撤销的变更。")
            entry = read_receipt(row)
            if expected_id is not None and entry.id != expected_id:
                raise TaskConflict("最近的变更已改变，请查看操作历史后明确要撤销的操作。")
            state = db.execute("SELECT * FROM tasks WHERE id = ?", (entry.after.id,)).fetchone()
            current = self._task(state) if state is not None else None
            latest = db.execute(
                """SELECT *, 0 AS undone FROM operations WHERE task_id = ? ORDER BY id DESC LIMIT 1""",
                (entry.after.id,),
            ).fetchone()
            head = read_receipt(latest) if latest is not None else None
            if (
                current is None
                or head is None
                or head.after != current
                or replace(current, version=entry.after.version) != entry.after
            ):
                raise TaskConflict("作业在该操作之后已变更，不能安全撤销。")
            reverted = self._apply(db, current, entry.before or replace(current, archived=True))
            record(db, "undo", current, reverted, request_id, undo_of=entry.id)
            return read_receipt(
                db.execute(
                    "SELECT *, 0 AS undone FROM operations WHERE undo_of = ?", (entry.id,)
                ).fetchone()
            )

    def complete(self, task_id: int) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM tasks WHERE id = ? AND completed = 0 AND archived = 0",
                (task_id,),
            ).fetchone()
            if row is not None:
                previous = self._task(row)
                task = self._apply(db, previous, replace(previous, completed=True))
                record(db, "complete", previous, task, None)
