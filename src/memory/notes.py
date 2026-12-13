"""Scope, version selection, and the generated memory views."""

import json

from evomind.storage.values import cutoff, normalized
from .history import create_usable_turns


def preference_deadline(kind, value):
    if value is None:
        return None
    if kind != "preference" or not isinstance(value, str) or len(value) > 40:
        raise ValueError("阶段性偏好需要带时区的到期时间。")
    try:
        return cutoff(value)
    except (ValueError, OverflowError):
        raise ValueError("到期时间须使用带时区的 ISO 时间。") from None


SOURCE_AVAILABLE = """e.id IN (SELECT id FROM usable_memory)
    AND NOT EXISTS (SELECT 1 FROM memory_access_log l JOIN turns t ON t.session=e.session
        AND t.turn_id IN (json_extract(e.trace,'$.source_turn'), json_extract(e.trace,'$.value_turn'),
                          json_extract(e.trace,'$.decision_turn'))
        WHERE l.action='revoke' AND l.session=e.session AND l.time>=t.started_at)"""


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS memory_identity (
        version INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
        scope TEXT NOT NULL, condition TEXT NOT NULL DEFAULT '',
        enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0,1)))""")
    db.execute("""INSERT OR IGNORE INTO memory_identity(version,scope)
        SELECT e.id,COALESCE('project:' || p.project,'workspace') FROM events e
        LEFT JOIN project_sessions p ON p.session=e.session
        WHERE e.kind='memory' AND NOT EXISTS (SELECT 1 FROM memory_identity i WHERE i.version=e.id)""")
    create_usable_turns(db)


def scope_for(store, session):
    row = store.db.execute("SELECT project FROM project_sessions WHERE session=?", (session,)).fetchone()
    return f"project:{row[0]}" if row else "workspace"


def head(store, scope, topic, condition=""):
    return store.db.execute("""SELECT e.*,i.scope,i.condition,i.enabled FROM events e
        JOIN memory_identity i ON i.version=e.id
        WHERE i.scope=? AND e.subject=? AND i.condition=? ORDER BY e.id DESC LIMIT 1""",
        (scope, normalized(topic), condition)).fetchone()


def note(row, *, status="active"):
    trace = json.loads(row["trace"] or "{}")
    return dict(id=row["id"], version=row["id"], topic=row["subject"], type=row["memory_type"],
                value=row["value"], scope=row["scope"], condition=row["condition"], status=status,
                time=row["time"], session=row["session"], valid_until=trace.get("valid_until"),
                evidence={"kind": "user", "session": row["session"], "turn_id": trace["value_turn"],
                          "start": trace.get("start"), "end": trace.get("end")} if trace.get("value_turn") else None)


def markdown_views(store, session):
    disabled = store.db.execute("SELECT 1 FROM web_memory_settings WHERE id=1 AND mode='off'").fetchone()
    rows = [] if disabled else store.current(agent_use=True, scope=session)
    memory = ["# Memory"]
    preferences = ["# Preferences"]
    for row in rows:
        if row["memory_type"] == "plan":
            continue
        topic = " ".join(row["subject"].split())
        value = " ".join(row["value"].split())
        line = f"- {topic}: {value} (#{row['id']})"
        (preferences if row["memory_type"] == "preference" else memory).append(line)
    return {"MEMORY.md": "\n".join(memory) + "\n", "preferences.md": "\n".join(preferences) + "\n"}
