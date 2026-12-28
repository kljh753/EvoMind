"""单用户 SQLite 存储。一个事件 ID 同时定位会话记录和记忆来源。"""

import json
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from evomind.core.retrieval import SearchIndexes
from evomind.core.runtime import RunResult
from evomind.memory.notes import SOURCE_AVAILABLE, head, initialize as initialize_notes, preference_deadline, scope_for
from .values import MEMORY_TYPES, cutoff, normalized, utc_now


# 旧后台任务表及其引用保留在迁移历史中，以兼容已有账本。
SCHEMA_VERSION = 22
ACCESS_REVISION = """SELECT COALESCE(MAX(seq),0) FROM memory_access_log
    WHERE action IN ('off','strategy','forget','revoke','pause','block','skill','project','media','memory_change','memory_state')"""
TURN_MEMORY_IDS = """SELECT json_extract(value,'$.id') AS id FROM json_each(e.trace,'$.context.memory_sources')
    UNION SELECT value AS id FROM json_each(e.trace,'$.context.inherited_memory_ids')"""


@contextmanager
def open_store(path: Path, *, clock: Callable[[], datetime] = utc_now, indexes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not 0 <= version <= SCHEMA_VERSION:
                raise ValueError(f"不支持此数据库版本：{version}")
            if version == 0:
                db.execute("CREATE TABLE sessions (name TEXT PRIMARY KEY)")
                db.execute("""
                    CREATE TABLE events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session TEXT NOT NULL REFERENCES sessions(name),
                        time TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('note','run','memory')),
                        subject TEXT NOT NULL, value TEXT, memory_type TEXT, trace TEXT
                    )""")
                db.execute("CREATE INDEX session_events ON events(session, id)")
                db.execute("CREATE INDEX memory_topics ON events(subject, time, id) WHERE kind='memory'")
            if version < 2:
                db.execute("""CREATE TABLE reminder_streams (
                    name TEXT PRIMARY KEY, last_at TEXT NOT NULL, busy_until TEXT)""")
                db.execute("""CREATE TABLE reminders (
                    stream TEXT NOT NULL REFERENCES reminder_streams(name), id TEXT NOT NULL,
                    topic TEXT NOT NULL, value TEXT NOT NULL, deadline TEXT, due TEXT,
                    notified INTEGER NOT NULL DEFAULT 0, rejected INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(stream, id))""")
                db.execute("CREATE INDEX pending_reminders ON reminders(stream, due) WHERE due IS NOT NULL")
                db.execute("""CREATE TABLE decisions (
                    seq INTEGER PRIMARY KEY, stream TEXT NOT NULL, event_id TEXT NOT NULL,
                    at TEXT NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL, source_id INTEGER, due TEXT,
                    FOREIGN KEY(stream,event_id) REFERENCES reminders(stream,id))""")
            if version < 3:
                db.execute("""CREATE TABLE exploration_reads (
                    goal_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                    note_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                    run_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                    status TEXT NOT NULL, quote TEXT, sha256 TEXT,
                    PRIMARY KEY(goal_id, note_id))""")
            if version < 4:
                db.execute("""CREATE TABLE skills (
                    id INTEGER PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions(name),
                    family TEXT NOT NULL, source_run INTEGER NOT NULL REFERENCES events(id),
                    definition TEXT NOT NULL, sha256 TEXT NOT NULL, validation TEXT NOT NULL,
                    UNIQUE(session,family,sha256))""")
            if version < 5:
                db.execute("""CREATE TABLE turns (
                    session TEXT NOT NULL REFERENCES sessions(name), turn_id TEXT NOT NULL,
                    user_text TEXT NOT NULL, started_at TEXT NOT NULL,
                    run_id INTEGER UNIQUE REFERENCES events(id),
                    PRIMARY KEY(session, turn_id))""")
            if version < 6:
                db.execute("ALTER TABLE turns ADD COLUMN memory_extraction TEXT")
            if version < 7:
                db.execute("""CREATE TABLE memory_reviews (
                    id INTEGER PRIMARY KEY, session TEXT NOT NULL, source_turn TEXT NOT NULL, ordinal INTEGER NOT NULL,
                    topic TEXT NOT NULL, base_version INTEGER, status TEXT NOT NULL DEFAULT 'pending',
                    decision_turn TEXT, memory_id INTEGER REFERENCES events(id) ON DELETE SET NULL,
                    UNIQUE(session,source_turn,ordinal), FOREIGN KEY(session,source_turn) REFERENCES turns(session,turn_id),
                    FOREIGN KEY(session,decision_turn) REFERENCES turns(session,turn_id))""")
                db.execute("CREATE INDEX pending_memory_reviews ON memory_reviews(session,status)")
                old = db.execute("""SELECT session,turn_id,memory_extraction FROM turns
                                    WHERE json_extract(memory_extraction,'$.status')='complete'""")
                store = Store(db, clock)
                for row in old:
                    store.register_candidates(row["session"], row["turn_id"], json.loads(row["memory_extraction"]))
            if version < 8:
                db.execute("""CREATE TABLE research_watches (
                    id INTEGER PRIMARY KEY, session TEXT NOT NULL, topic TEXT NOT NULL, goal_id INTEGER NOT NULL,
                    remaining INTEGER NOT NULL, expires TEXT NOT NULL, delay_seconds REAL NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0)""")
                db.execute("""CREATE TABLE research_jobs (
                    id INTEGER PRIMARY KEY, watch_id INTEGER NOT NULL REFERENCES research_watches(id),
                    note_id INTEGER NOT NULL REFERENCES events(id), due TEXT NOT NULL, state TEXT NOT NULL,
                    lease TEXT, owner TEXT, attempts INTEGER NOT NULL DEFAULT 0, detail TEXT, run_id INTEGER,
                    UNIQUE(watch_id,note_id))""")
                db.execute("CREATE INDEX due_research_jobs ON research_jobs(state,due)")
                db.execute("""CREATE TABLE inbox (
                    job_id INTEGER PRIMARY KEY REFERENCES research_jobs(id), session TEXT NOT NULL,
                    event_id TEXT NOT NULL, body TEXT NOT NULL, created TEXT NOT NULL)""")
            if version < 9:
                db.execute("ALTER TABLE research_watches ADD COLUMN mode TEXT NOT NULL DEFAULT 'local'")
                db.execute("ALTER TABLE research_jobs ADD COLUMN model_started INTEGER NOT NULL DEFAULT 0")
            if version < 10:
                from evomind.llm.deepseek_client import migrate_request_owners
                migrate_request_owners(db)
                db.execute("PRAGMA user_version = 10")
            if version < 11:
                db.execute("""CREATE TABLE IF NOT EXISTS helpful_findings (
                    job_id INTEGER PRIMARY KEY REFERENCES inbox(job_id), recorded_at TEXT NOT NULL)""")
                db.execute("PRAGMA user_version = 11")
            if version < 12:
                db.execute("""CREATE TABLE IF NOT EXISTS web_memory_settings (
                    id INTEGER PRIMARY KEY CHECK(id=1), mode TEXT NOT NULL CHECK(mode IN ('off','review','auto')))""")
                db.execute("PRAGMA user_version = 12")
            if version < 13:
                from evomind.memory.policy import migrate
                migrate(db)
                db.execute("PRAGMA user_version = 13")
            if version < 14:
                db.execute("""CREATE TABLE IF NOT EXISTS memory_links (
                    version INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
                    anchor INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE)""")
                db.execute("UPDATE memory_policy SET dirty=1 WHERE enabled=1")
                db.execute("PRAGMA user_version = 14")
            if version < 15:
                db.execute("""CREATE TABLE IF NOT EXISTS memory_access_log (
                    seq INTEGER PRIMARY KEY, time TEXT NOT NULL, action TEXT NOT NULL,
                    session TEXT, turn_id TEXT, detail TEXT)""")
                db.execute("PRAGMA user_version = 15")
            if version < 16:
                from evomind.memory.history import migrate
                migrate(db)
                db.execute("PRAGMA user_version = 16")
            if version < 17:
                db.execute("""CREATE TABLE IF NOT EXISTS session_display (
                    session TEXT PRIMARY KEY REFERENCES sessions(name), title TEXT NOT NULL,
                    hidden INTEGER NOT NULL DEFAULT 0, touched TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS paused_watches (
                    watch_id INTEGER PRIMARY KEY REFERENCES research_watches(id))""")
                from evomind.skills.library import migrate_library
                migrate_library(db)
                db.execute("PRAGMA user_version = 17")
            if version < 18:
                from .projects import migrate
                migrate(db)
                db.execute("PRAGMA user_version = 18")
            if version < 19:
                from evomind.memory.history import create_usable_turns
                db.execute("DROP VIEW IF EXISTS usable_turns")
                create_usable_turns(db)
                db.execute("PRAGMA user_version = 19")
            if version < 20:
                columns = {row["name"] for row in db.execute("PRAGMA table_info(method_versions)")}
                if "feedback_run" not in columns:
                    db.execute("ALTER TABLE method_versions ADD COLUMN feedback_run INTEGER REFERENCES events(id)")
                if "feedback_note" not in columns:
                    db.execute("ALTER TABLE method_versions ADD COLUMN feedback_note TEXT")
                db.execute("PRAGMA user_version = 20")
            if version < 21:
                from evomind.multimodal.media import migrate
                migrate(db)
                from evomind.memory.history import create_usable_turns
                db.execute("DROP VIEW IF EXISTS usable_turns")
                create_usable_turns(db)
                db.execute("PRAGMA user_version = 21")
            if version < 22:
                fields = {row["name"] for row in db.execute("PRAGMA table_info(method_versions)")}
                if "metadata" not in fields:
                    db.execute("ALTER TABLE method_versions ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
                db.execute("PRAGMA user_version = 22")
            from evomind.skills.library import migrate_import_origins
            from evomind.skills.lifecycle import initialize as initialize_methods
            migrate_import_origins(db)
            initialize_methods(db)
            from evomind.skills.optimizer import initialize as initialize_learning
            initialize_learning(db)
            # Optional companion table: schema 22 readers can still open the database.
            db.execute("""CREATE TABLE IF NOT EXISTS turn_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session TEXT NOT NULL, turn_id TEXT NOT NULL, time TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, access_revision INTEGER,
                FOREIGN KEY (session,turn_id) REFERENCES turns(session,turn_id)
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS turn_events_by_turn
                ON turn_events(session,turn_id,id)""")
            initialize_notes(db)
            from .artifacts import initialize as initialize_artifacts
            initialize_artifacts(db)
            from evomind.context.epochs import initialize as initialize_epochs
            initialize_epochs(db)
            db.execute("""CREATE TABLE IF NOT EXISTS memory_feedback (
                source INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                version INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                rating TEXT NOT NULL CHECK(rating IN ('helpful','review','clear')), time TEXT NOT NULL,
                PRIMARY KEY(source,version))""")
        yield Store(db, clock, indexes=indexes)
    finally:
        db.close()


class Store:
    def __init__(self, db: sqlite3.Connection, clock: Callable[[], datetime] = utc_now, *, indexes=None):
        self.db = db
        self.clock = clock
        self.indexes = indexes if indexes is not None else SearchIndexes()

    def _timestamp(self) -> str:
        now = self.clock()
        if now.tzinfo is None:
            raise ValueError("事件时间必须包含时区")
        return now.astimezone(UTC).isoformat(timespec="microseconds")

    @contextmanager
    def write_transaction(self):
        if self.db.in_transaction:
            yield
        else:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield

    def _append(self, session, kind, subject, value=None, memory_type=None, trace=None,
                *, memory_scope=None, condition="", valid_until=None) -> int:
        if not session.strip() or not subject.strip():
            raise ValueError("会话名和记录内容不能为空")
        self.db.execute("INSERT OR IGNORE INTO sessions(name) VALUES (?)", (session,))
        now = self._timestamp()
        previous = None
        if kind == "memory":
            memory_scope = memory_scope or scope_for(self, session)
            previous = head(self, memory_scope, subject, condition)
            source = json.loads(trace or "{}")
            deadline = preference_deadline(memory_type, valid_until)
            if deadline is not None:
                if deadline <= now:
                    raise ValueError("偏好的到期时间已经过去。")
                source["valid_until"] = deadline
            previous_id = previous["id"] if previous else None
            corrected = source.get("manual") or source.get("correction")
            transition = "created"
            if previous:
                transition = "renewed" if source.get("renewed_by") else ("corrected" if corrected else "changed")
            source.update(previous=previous_id, transition={
                "kind": transition,
                "reason": source.pop("reason", None),
            })
            trace = json.dumps(source, ensure_ascii=False)
        cursor = self.db.execute("""
            INSERT INTO events(session,time,kind,subject,value,memory_type,trace)
            VALUES (?,?,?,?,?,?,?)""", (session, now, kind, subject, value, memory_type, trace))
        version = cursor.lastrowid
        if kind == "memory":
            self.db.execute("INSERT INTO memory_identity(version,scope,condition) VALUES (?,?,?)",
                            (version, memory_scope, condition))
            if previous:
                self.access_event("memory_change", session, detail=str(previous["id"]))
        return version

    def access_event(self, action, session=None, turn_id=None, detail=None):
        if action in ("off", "strategy", "forget", "revoke", "pause", "block", "project", "memory_state"):
            self.indexes.clear()
        self.db.execute("INSERT INTO memory_access_log(time,action,session,turn_id,detail) VALUES (?,?,?,?,?)",
                        (self._timestamp(), action, session, turn_id, detail))

    def access_revision(self, *, include_memory=True):
        # 收紧权限或使已有依据失效时，中止使用旧快照的后续请求。
        query = ACCESS_REVISION if include_memory else ACCESS_REVISION + " AND action NOT IN ('memory_change','memory_state')"
        return self.db.execute(query).fetchone()[0]

    def append_turn_event(self, session, turn_id, kind, payload, *, access_revision=None):
        with self.write_transaction():
            self.db.execute("""INSERT INTO turn_events(session,turn_id,time,kind,payload,access_revision)
                VALUES (?,?,?,?,?,?)""",
                (session, turn_id, self._timestamp(), kind,
                 json.dumps(payload, ensure_ascii=False, separators=(",", ":")), access_revision))

    def turn_events(self, session, turn_id):
        """内部诊断读取。来源限定同一回合，权限变化后隐藏受影响的内容。"""
        rows = self.db.execute(f"""SELECT id, session, turn_id, time, kind,
            CASE WHEN access_revision IS NULL OR access_revision=({ACCESS_REVISION})
                 THEN payload END AS payload
            FROM turn_events
            WHERE session=? AND turn_id=? AND NOT EXISTS (
                SELECT 1 FROM memory_access_log
                WHERE action='block' AND session=? AND turn_id=?)
            ORDER BY id""", (session, turn_id, session, turn_id))
        return [{**row, "payload": json.loads(row["payload"]) if row["payload"] is not None else None}
                for row in rows]

    def note(self, session: str, text: str) -> int:
        with self.write_transaction():
            return self._append(session, "note", text)

    def begin_turn(self, session: str, turn_id: str, text: str, *, media=None) -> bool:
        """只有首次成功登记这一输入的调用者可以执行模型。"""
        if not session.strip() or not turn_id.strip() or not (text.strip() or media and media.files):
            raise ValueError("会话、回合编号和消息不能为空")
        with self.write_transaction():
            self.db.execute("INSERT OR IGNORE INTO sessions(name) VALUES (?)", (session,))
            added = self.db.execute("""INSERT INTO turns(session,turn_id,user_text,started_at) VALUES (?,?,?,?)
                ON CONFLICT(session,turn_id) DO NOTHING""", (session, turn_id, text, self._timestamp())).rowcount
            if not added:
                existing = self.db.execute("SELECT user_text FROM turns WHERE session=? AND turn_id=?",
                                           (session, turn_id)).fetchone()
                if existing["user_text"] != text:
                    raise ValueError("此回合编号已关联另一条原话")
            if media:
                media.bind(added)
            if added:
                self.append_turn_event(session, turn_id, "user_input", {})
        return bool(added)

    def finish_turn(self, session: str, turn_id: str, result: RunResult, *, extraction_version: str | None = None):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.record_turn_result(session, turn_id, result, extraction_version)

    def record_turn_result(self, session, turn_id, result, extraction_version=None):
        """由调用方在写事务内同时提交回合及其本地决定。"""
        row = self.db.execute("SELECT user_text FROM turns WHERE session=? AND turn_id=? AND run_id IS NULL",
                              (session, turn_id)).fetchone()
        if row is None:
            raise ValueError("找不到本会话待完成的回合")
        from evomind.tools.files import redact_arguments
        trace = asdict(result)
        for item in (*trace["trace"], *trace["history"]):
            request = item["call"]["request"]
            request["arguments"] = redact_arguments(request["arguments"])
        # Release the redacted nested copy before SQLite binds the complete UTF-8 trace.
        trace = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
        run_id = self._append(session, "run", row["user_text"], result.text, trace=trace)
        extraction = json.dumps({"status": "pending", "version": extraction_version}) if extraction_version else None
        self.db.execute("UPDATE turns SET run_id=?, memory_extraction=? WHERE session=? AND turn_id=?",
                        (run_id, extraction, session, turn_id))
        self.append_turn_event(session, turn_id, "turn_finished", {"run_id": run_id, "stop_reason": result.stop_reason})
        return run_id

    def register_candidates(self, session, turn_id, extraction, *, bases=None):
        for ordinal, item in enumerate(extraction.get("candidates", [])):
            topic = normalized(item["topic"])
            if bases is not None or "base_version" in item:
                self.db.execute("""INSERT INTO memory_reviews(session,source_turn,ordinal,topic,base_version)
                    VALUES (?,?,?,?,?)""", (session, turn_id, ordinal, topic,
                                              bases[ordinal] if bases is not None else item["base_version"]))
                continue
            self.db.execute("""INSERT INTO memory_reviews(session,source_turn,ordinal,topic,base_version)
                SELECT ?,?,?,?,MAX(id) FROM events WHERE kind='memory' AND subject=? AND id<
                (SELECT run_id FROM turns WHERE session=? AND turn_id=?)""", (session, turn_id, ordinal, topic, topic, session, turn_id))

    def finish_extraction(self, session: str, turn_id: str, extraction: dict, *, auto_write=False, revision=None, bases=None):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT mode FROM web_memory_settings WHERE id=1").fetchone()
            if (row and row["mode"] == "off") or (revision is not None and self.access_revision(include_memory=False) != revision):
                extraction = {"version": extraction["version"], "status": "failed", "error": "记忆授权已变更，已丢弃提取结果。"}
            auto_write = auto_write and (row is None or row["mode"] == "auto")
            updated = self.db.execute("""UPDATE turns SET memory_extraction=?
                WHERE session=? AND turn_id=? AND json_extract(memory_extraction,'$.status')='pending'""",
                (json.dumps(extraction, ensure_ascii=False, separators=(",", ":")), session, turn_id))
            if updated.rowcount != 1:
                raise ValueError("本回合没有待完成的记忆提取")
            self.register_candidates(session, turn_id, extraction, bases=bases)
            if auto_write:
                from evomind.memory.review import apply_automatic
                from evomind.memory.formation import SEMANTIC_VERSION
                apply_automatic(self, session, turn_id, semantic=extraction["version"] == SEMANTIC_VERSION)

    def turn(self, session: str, turn_id: str) -> dict:
        row = self.db.execute("""SELECT t.*, e.trace FROM turns t LEFT JOIN events e ON e.id=t.run_id
            WHERE t.session=? AND t.turn_id=?""", (session, turn_id)).fetchone()
        if row is None:
            raise ValueError("本会话找不到该回合编号")
        data = dict(row)
        if data["memory_extraction"] is not None:
            data["memory_extraction"] = json.loads(data["memory_extraction"])
        raw = data.pop("trace")
        result = json.loads(raw) if raw is not None else None
        status = "unfinished"
        if result is not None:
            status = {"final_answer": "completed", "partial_answer": "partial"}.get(result["stop_reason"], "failed")
        return {**data, "status": status, "result": result}

    def save_run(self, session: str, task: str, result: RunResult, *, skill_id: int | None = None) -> int:
        trace = asdict(result)
        if skill_id is not None:
            trace["skill_id"] = skill_id
        with self.db:
            return self._append(session, "run", task, result.text, trace=json.dumps(trace, ensure_ascii=False))

    def remember(self, session: str, key: str, value: str, kind: str, *, valid_until=None) -> int:
        key = normalized(key)
        value = value.strip()
        if not key or not value or kind not in MEMORY_TYPES or not session.strip():
            raise ValueError("记忆需要会话名、主题、值及有效类型")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            deadline = preference_deadline(kind, valid_until)
            previous = head(self, scope_for(self, session), key)
            if (previous and (previous["value"], previous["memory_type"]) == (value, kind)
                    and json.loads(previous["trace"] or "{}").get("valid_until") == deadline and any(
                row["id"] == previous["id"] for row in self.current(subjects=(key,), scope=session, agent_use=True)
            )):
                return previous["id"]
            return self._append(session, "memory", key, value, kind, valid_until=deadline)

    def forget(self, key: str, *, scope=None, condition=None) -> int:
        with self.write_transaction():
            from evomind.memory.history import block_matches
            topic = normalized(key)
            versions = self.versions(topic, scope=scope, condition=condition)
            if versions:
                origins = []
                for version in versions:
                    trace = json.loads(version["trace"] or "{}")
                    origins.extend((version["session"], trace.get(k)) for k in ("source_turn","value_turn","decision_turn"))
                block_matches(self.db, topic if scope is None else None,
                              [v["value"] for v in versions] if scope is None else [], origins)
                self.access_event("forget")
            for version in versions:
                self.db.execute("UPDATE memory_reviews SET status='obsolete' WHERE base_version=? AND status='pending'",
                                (version["id"],))
                self.db.execute("DELETE FROM events WHERE id=?", (version["id"],))
            if scope is None:
                self.db.execute("UPDATE memory_reviews SET status='obsolete' WHERE topic=? AND status='pending'", (topic,))
            return len(versions)

    def sessions(self) -> list[str]:
        return [row[0] for row in self.db.execute("SELECT name FROM sessions ORDER BY name")]

    def completed_turns(self, session: str, limit: int, *, at: str | None = None,
                        source: int | None = None, sources=None, task=False) -> list[dict]:
        """返回可供下轮接续的问答，包括保留了正文的截断答复。"""
        effective_at = cutoff(at) if at is not None else self._timestamp()
        params = [session, effective_at, effective_at]
        source_filter = ""
        if source is not None:
            source_filter = "AND u.run_id=?"
            params.append(source)
        if sources is not None:
            source_filter += " AND u.run_id IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(sources)))
        detail = "" if not task else """
            u.turn_id, u.answered_at,
            json_extract(e.trace,'$.context.task_id') AS task_id,
            json_extract(e.trace,'$.context.task_checkpoint.version') AS task_version,
            json_extract(e.trace,'$.context.work_origin') AS work_origin,
            json_extract(e.trace,'$.context.work_step') AS work_step,
            json_extract(e.trace,'$.context.work_steps') AS work_steps,
            json_extract(e.trace,'$.context.work_scope') AS work_scope,
            json_extract(e.trace,'$.context.private_turn') AS private_turn,"""
        rows = self.db.execute(f"""SELECT u.run_id,u.user_text,u.answer,{detail} COALESCE((
                SELECT json_group_array(id) FROM ({TURN_MEMORY_IDS}) WHERE id IS NOT NULL),'[]') AS memory_ids
            FROM usable_turns u JOIN events e ON e.id=u.run_id
            JOIN turns t ON t.session=u.session AND t.turn_id=u.turn_id
            WHERE u.session=? AND u.answered_at<=? AND u.answer_allowed
              AND COALESCE(json_array_length(t.memory_extraction,'$.exceptions'),0)=0
              AND NOT EXISTS (SELECT 1 FROM memory_access_log l JOIN events m ON m.id=CAST(l.detail AS INTEGER)
                  WHERE l.action='memory_change' AND m.session=u.session
                  AND u.turn_id=json_extract(m.trace,'$.value_turn'))
              AND NOT EXISTS (SELECT 1 FROM events m WHERE m.kind='memory'
                  AND json_extract(m.trace,'$.valid_until')<=? AND
                  (m.id IN ({TURN_MEMORY_IDS}) OR
                   (m.session=u.session AND u.turn_id=json_extract(m.trace,'$.value_turn'))))
              {source_filter}
            ORDER BY u.run_id DESC LIMIT ?""", (*params, limit))
        return [dict(row) for row in rows]

    def has_expired_memory(self, versions) -> bool:
        ids = list(set(versions))
        return bool(ids and self.db.execute("""SELECT 1 FROM events
            WHERE id IN (SELECT value FROM json_each(?)) AND kind='memory'
              AND json_extract(trace,'$.valid_until')<=? LIMIT 1""",
            (json.dumps(ids), self._timestamp())).fetchone())

    def history(self, session: str, limit: int = 20, *, at: str | None = None,
                exclude_turns: bool = False) -> list[dict]:
        if limit < 0:
            raise ValueError("记录数不能为负数")
        exclusion = "AND NOT EXISTS (SELECT 1 FROM turns WHERE run_id=events.id)" if exclude_turns else ""
        rows = self.db.execute(f"""
            SELECT * FROM events WHERE session=? AND time<=? {exclusion} ORDER BY id DESC LIMIT ?
            """, (session, cutoff(at), limit)).fetchall()
        return [dict(row) for row in reversed(rows)]

    def versions(self, key: str, *, scope=None, condition=None) -> list[dict]:
        return [dict(row) for row in self.db.execute("""
            SELECT e.*,i.scope,i.condition,i.enabled FROM events e JOIN memory_identity i ON i.version=e.id
            WHERE e.subject=? AND (? IS NULL OR i.scope=?) AND (? IS NULL OR i.condition=?) ORDER BY e.id
            """, (normalized(key),scope,scope,condition,condition))]

    def current(self, at: str | None = None, *, matching_query: str | None = None,
                subjects: tuple[str, ...] | None = None, recent_background: bool = False,
                agent_use: bool = False, scope: str | None = None, include_conditions=False,
                include_expired=False, topic_refs=False) -> list[dict]:
        effective_at = cutoff(at) if at is not None else self._timestamp()
        filters = ["e.time<=?"]
        params = [effective_at]
        if matching_query is not None:
            filters.append("instr(?, subject)>0")
            params.append(matching_query)
        if subjects is not None:
            if not subjects:
                return []
            filters.append("subject IN (" + ",".join("?" for _ in subjects) + ")")
            params.extend(subjects)
        order = "ORDER BY id DESC"
        if recent_background:
            # 提取模型有时将本人长期方向记为 fact。仅补入有回合来源的目标类主题。
            order = """AND (memory_type IN ('plan','preference') OR
                (memory_type='fact' AND json_extract(trace,'$.review_id') IS NOT NULL AND
                 (subject LIKE '%目标' OR subject LIKE '%计划' OR subject LIKE '%方向')))
                ORDER BY id DESC LIMIT 2"""
        if scope is not None:
            filters.append("i.scope=?")
            params.append(scope_for(self, scope))
        if agent_use and not include_conditions:
            filters.append("i.condition=''")
        validity = "AND " + SOURCE_AVAILABLE if agent_use else ""
        if not include_expired:
            validity += " AND COALESCE(json_extract(e.trace,'$.valid_until')>?,1)"
            params.append(effective_at)
        # 提取前只需已授权的主题引用，复用同一套版本、有效期与来源过滤。
        columns = "e.id,e.subject,i.condition" if topic_refs else "e.*,i.scope,i.condition,i.enabled"
        return [dict(row) for row in self.db.execute(f"""
            SELECT {columns} FROM events e JOIN memory_identity i ON i.version=e.id
            WHERE e.id IN (SELECT MAX(e.id) FROM events e JOIN memory_identity i ON i.version=e.id
                WHERE {' AND '.join(filters)} GROUP BY i.scope,e.subject,i.condition)
            AND i.enabled=1 {validity} {order}""", params)]
