"""Resolve typed references under the current session and source grants."""

import json
from contextlib import nullcontext

from evomind.storage.projects import PEERS
from .history import granted_through, reusable_turn
from .notes import note


def resolve_evidence(store, session, ref, *, historical=False, artifact_scope=None):
    """Return an authorized source snapshot, or None for an unavailable reference."""
    nested = store.db.in_transaction
    with (nullcontext() if nested else store.db):
        if not nested:
            store.db.execute("BEGIN")
        if isinstance(ref, dict) and ref.get("kind") == "artifact":
            from evomind.storage.artifacts import read
            return read(store, session, ref, artifact_scope)
        return _resolve(store, session, ref, historical, artifact_scope)


def _resolve(store, session, ref, historical, artifact_scope):
    if not isinstance(ref, dict):
        return None
    kind = ref.get("kind", ref.get("role", "memory" if "version" in ref else None))
    identifier = ref.get("run_id", ref.get("source"))
    if isinstance(identifier, str) and identifier.isascii() and identifier.isdecimal() and len(identifier) <= 18:
        identifier = int(identifier)
    if kind == "memory":
        version = ref.get("version")
        if type(version) is not int or not 0 < version < 2**63:
            return None
        return next((note(row) for row in store.current(scope=session, agent_use=True, include_conditions=True)
                     if row["id"] == version), None)
    if kind not in ("user", "assistant", "tool", "event", "attachment"):
        return None
    origin, turn_id = ref.get("session", session), ref.get("turn_id")
    if (not isinstance(origin, str) or (identifier is not None and
        (type(identifier) is not int or not 0 < identifier < 2**63))
        or (identifier is None and not isinstance(turn_id, str))):
        return None
    # Old source IDs are globally unique. A supplied origin still constrains them.
    turn = store.db.execute(f"""SELECT u.* FROM usable_turns u
        WHERE ((? IS NOT NULL AND u.run_id=?) OR (? IS NULL AND u.session=? AND u.turn_id=?))
          AND (? IS NULL OR u.session=?)
          AND (u.session=? OR (u.session IN ({PEERS}) AND EXISTS (
              SELECT 1 FROM history_messages h WHERE h.session=u.session AND h.source=u.run_id
                  AND h.role='user')))
          AND NOT EXISTS (SELECT 1 FROM memory_access_log l WHERE l.action='revoke'
                          AND l.session=u.session AND l.time>=u.started_at
                          AND NOT EXISTS (SELECT 1 FROM history_grants g
                              WHERE g.session=u.session AND g.through_id>=u.run_id))
          AND ((? AND u.session=?) OR NOT EXISTS (
                          SELECT 1 FROM memory_access_log l JOIN events m ON m.id=CAST(l.detail AS INTEGER)
                          WHERE l.action='memory_change' AND m.session=u.session
                            AND u.turn_id=json_extract(m.trace,'$.value_turn')))""",
        (identifier,identifier,identifier,origin,turn_id,ref.get("session"),origin,session,session,historical,session)).fetchone()
    if not turn or (turn_id is not None and turn_id != turn["turn_id"]):
        return None
    result = {"kind": kind, "run_id": turn["run_id"], "turn_id": turn["turn_id"], "session": turn["session"]}
    scoped = kind == "tool" and artifact_scope is not None
    if kind != "user":
        rows = store.completed_turns(turn["session"], 1, source=turn["run_id"], task=scoped)
        if not rows:
            return None
        if scoped and (not artifact_scope or rows[0]["work_scope"] != artifact_scope
                       or not reusable_turn(rows[0]) or turn["run_id"] > granted_through(store, turn["session"])):
            return None
        if scoped and turn["session"] != session and not store.db.execute("""SELECT 1
                FROM project_sessions a JOIN project_sessions b USING(project)
                WHERE a.session=? AND b.session=?""", (session,turn["session"])).fetchone():
            return None
    if kind == "attachment":
        if not isinstance(ref.get("id"), str):
            return None
        item = store.db.execute("""SELECT id,name,mime,size,sha256,description FROM attachments
            WHERE id=? AND session=? AND turn_id=? AND deleted=0""",
            (ref["id"], turn["session"], turn["turn_id"])).fetchone()
        if not item or ref.get("sha256", item["sha256"]) != item["sha256"]:
            return None
        # Resolving provenance never sends bytes, filesystem paths or a transcript.
        return {**result, **dict(item)}
    if kind == "event":
        if turn["session"] != session or type(ref.get("event_id")) is not int:
            return None
        for event in store.turn_events(session, turn["turn_id"]):
            if event["id"] == ref["event_id"] and event["payload"] is not None:
                return {**result, "event_id":event["id"], "event":event["kind"], "time":event["time"],
                        "status":event["payload"].get("status")}
        return None
    if kind == "tool":
        if (turn["session"] != session and not scoped) or not turn["answer_allowed"]:
            return None
        if scoped or "event_id" in ref:
            event = ref.get("event_id")
            if type(event) is not int or not 0 < event < 2**63:
                return None
            row = store.db.execute("""SELECT payload FROM turn_events
                WHERE id=? AND session=? AND turn_id=? AND kind='tool_result'
                AND (access_revision=? OR (access_revision IS NULL AND ?))""",
                (event,turn["session"],turn["turn_id"],store.access_revision(),not scoped)).fetchone()
            if not row:
                return None
            payload = json.loads(row[0])
            if payload.get("status") != "ok" or ("tool" in ref and ref["tool"] != payload.get("tool")):
                return None
            return {**result, "event_id":event, "value":payload["result"]}
        index = ref.get("index")
        trace = store.turn(session, turn["turn_id"])["result"]
        if type(index) is int and 0 <= index < len(trace["history"]):
            context = trace.get("context", {})
            if context.get("access_revision", 0) == store.access_revision():
                value = trace["history"][index]["reply"]["result"]
                if not value.get("error"):
                    return {**result, "index": index, "value": value}
        return None
    if kind == "assistant" and not turn["answer_allowed"]:
        return None
    text = turn["user_text"] if kind == "user" else turn["answer"]
    start, end = ref.get("start"), ref.get("end")
    if start is not None or end is not None:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            return None
        text = text[start:end]
    return {**result, "text": text}
