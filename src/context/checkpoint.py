"""Explicit, versioned checkpoints with same-project, grant-checked continuation."""

import json
import re
from contextlib import nullcontext

from evomind.memory.history import granted_through


RESUME_REQUESTS = {"继续任务", "继续上次任务", "继续做上次项目", "resume task", "resume the previous task"}
CHECKPOINT_HEADER = "当前会话的任务检查点，作为恢复资料。\n"

CHECKPOINT_TABLE = """CREATE TABLE IF NOT EXISTS task_checkpoints (
    session TEXT NOT NULL REFERENCES sessions(name) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    project INTEGER,
    source INTEGER NOT NULL,
    goal TEXT NOT NULL,
    constraint_spans TEXT NOT NULL,
    next_step TEXT NOT NULL,
    PRIMARY KEY (session, version))"""


def requests_task_resume(text):
    text = text.strip().rstrip("。！？!?.").casefold()
    return text in RESUME_REQUESTS or bool(re.fullmatch(r"(?:继续任务|resume task)\s*#[1-9][0-9]{0,17}", text))


def requests_followup(text):
    return text.strip().rstrip("。！？!?.").casefold() in {"继续", "接着做", "继续执行", "continue", "go on"}


def _project(store, session):
    row = store.db.execute("SELECT project FROM project_sessions WHERE session=?", (session,)).fetchone()
    return row["project"] if row else None


def _authorized_source(store, session, source):
    if source > granted_through(store, session):
        return None
    rows = store.completed_turns(session, 1, source=source)
    return rows[0] if rows else None


def save_checkpoint(store, session, *, goal, constraints, next_step, source, base_version=0,
                    progress="", blockers="", state="active"):
    """Save user-supplied task state, with exact references for the quoted constraints."""
    if (state not in ("active","blocked","done") or not isinstance(constraints,(tuple,list))
            or len(constraints)>12 or not all(isinstance(v,str) and len(v)<=12000
                                             for v in (goal, next_step, progress, blockers, *constraints))):
        raise ValueError("检查点字段格式或长度不合法。")
    goal, next_step = goal.strip(), next_step.strip()
    constraints = tuple(quote.strip() for quote in constraints)
    if not goal or not next_step or not constraints or not all(constraints):
        raise ValueError("检查点需要目标、至少一条约束原话和下一步。")
    if type(source) is not int or not 0 < source < 2**63:
        raise ValueError("检查点需要有效的来源号。")
    if type(base_version) is not int or base_version < 0:
        raise ValueError("基准版本须为非负整数。")

    with store.write_transaction():
        origin = _authorized_source(store, session, source)
        if origin is None:
            raise ValueError("检查点来源必须是当前会话内已授权且仍可用的回合。")
        spans = []
        for quote in constraints:
            start = origin["user_text"].find(quote)
            if start < 0:
                raise ValueError("检查点约束须逐字出现在来源的用户消息中。")
            spans.append((start, start + len(quote)))

        store.db.execute(CHECKPOINT_TABLE)
        store.db.execute("""CREATE TABLE IF NOT EXISTS task_details (
            session TEXT NOT NULL, version INTEGER NOT NULL, progress TEXT NOT NULL,
            blockers TEXT NOT NULL, state TEXT NOT NULL, at TEXT NOT NULL,
            PRIMARY KEY(session,version),
            FOREIGN KEY(session,version) REFERENCES task_checkpoints(session,version))""")
        current = store.db.execute("SELECT COALESCE(MAX(version),0) FROM task_checkpoints WHERE session=?",
                                   (session,)).fetchone()[0]
        if base_version != current:
            raise ValueError(f"检查点版本已变化。当前版本为 {current}，请核对后再保存。")
        version = current + 1
        store.db.execute("""INSERT INTO task_checkpoints(session,version,project,source,goal,constraint_spans,next_step)
            VALUES (?,?,?,?,?,?,?)""", (session, version, _project(store, session), source, goal,
                                        json.dumps(spans), next_step))
        store.db.execute("INSERT INTO task_details VALUES (?,?,?,?,?,?)",
                         (session, version, progress.strip(), blockers.strip(), state, store._timestamp()))
    return {"status": "saved", "version": version, "source": source}


def load_checkpoint(store, session, *, include_spans=False):
    """Project the latest checkpoint and its source from a single read snapshot."""
    nested = store.db.in_transaction
    with (nullcontext() if nested else store.db):
        if not nested:
            store.db.execute("BEGIN")
        if not store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_checkpoints'").fetchone():
            return {"status": "missing"}
        row = store.db.execute("SELECT * FROM task_checkpoints WHERE session=? ORDER BY version DESC LIMIT 1",
                               (session,)).fetchone()
        if row is None:
            return {"status": "missing"}
        if row["project"] == _project(store, session):
            origin = _authorized_source(store, session, row["source"])
            if origin is not None:
                spans = json.loads(row["constraint_spans"])
                if not spans or any(not 0 <= a < b <= len(origin["user_text"]) for a, b in spans):
                    return {"status": "unavailable", "version": row["version"]}
                first = store.db.execute("SELECT source FROM task_checkpoints WHERE session=? AND version=1",
                                         (session,)).fetchone()
                detail = None
                if store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_details'").fetchone():
                    detail = store.db.execute("""SELECT progress,blockers,state,at FROM task_details
                        WHERE session=? AND version=?""", (session,row["version"])).fetchone()
                return {"status": "available", "version": row["version"], "source": row["source"],
                        "id": first[0], "session":session, "project":row["project"],
                        **({"constraint_spans": spans} if include_spans else {}),
                        **(dict(detail) if detail else {"state":"active","progress":"","blockers":""}),
                        "goal": row["goal"], "constraints": [origin["user_text"][a:b] for a, b in spans],
                        "next_step": row["next_step"], "memory_ids": json.loads(origin["memory_ids"])}
        return {"status": "unavailable", "version": row["version"]}


def checkpoint_options(store, session, *, task_id=None, include_spans=False):
    """An ungrouped session never inherits another ungrouped session's task."""
    nested = store.db.in_transaction
    with (nullcontext() if nested else store.db):
        if not nested:
            store.db.execute("BEGIN")
        project = _project(store,session)
        if task_id is not None:
            if not store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_checkpoints'").fetchone():
                return []
            # Resolve the first source via the event PK, then the (session, version)
            # key. Only load and authorize the latest checkpoint for that owner.
            owners = [r[0] for r in store.db.execute("""SELECT c.session FROM events e
                JOIN task_checkpoints c ON c.session=e.session AND c.version=1 AND c.source=e.id
                LEFT JOIN project_sessions p ON p.session=c.session
                WHERE e.id=? AND (c.session=? OR p.project=?)""",
                (task_id, session, project))]
        else:
            owners = [session]
            if project is not None:
                owners.extend(r[0] for r in store.db.execute("""SELECT session FROM project_sessions
                    WHERE project=? AND session!=? ORDER BY session""", (project,session)))
        options = []
        for owner in owners:
            task = load_checkpoint(store, owner, include_spans=include_spans)
            if task["status"] == "available" and task["state"] != "done":
                options.append(task)
        return options


def resume_checkpoint(store, session, text):
    selected = re.search(r"#([0-9]{1,18})", text)
    options = checkpoint_options(store, session, task_id=int(selected[1]) if selected else None, include_spans=True)
    if len(options)>1:
        return {"status":"ambiguous","choices":[(r["id"],r["goal"]) for r in options]}
    return options[0] if options else {"status":"unavailable"}


def followup_checkpoint(store, session, last):
    """A bare continuation can only bind to this session's current work, never a peer by proximity."""
    if last["task_id"]:
        return resume_checkpoint(store, session, f"继续任务 #{last['task_id']}")
    task = load_checkpoint(store, session, include_spans=True)
    if task["status"] == "available" and task["state"] != "done" and (
            task["source"] == last["run_id"] or task.get("at", "") > last["answered_at"]):
        return task
    return None


def checkpoint_views(task, session):
    """Keep the objective, exact constraints and next action even when notes do not fit."""
    state = {k:task[k] for k in ("version","source","goal","constraints","next_step")}
    if task["session"] != session:
        state.update(origin=task["session"], task_id=task["id"])
    if task["state"] == "blocked":
        state["state"] = "blocked"
    notes = {k:task[k] for k in ("progress","blockers") if task[k]}
    full = CHECKPOINT_HEADER + json.dumps({**state, **notes}, ensure_ascii=False, separators=(",", ":"))
    if sum(len(s) for s in notes.values()) <= 256:
        return full, ""
    state.update({k:v if len(v)<=96 else v[:96]+"…" for k,v in notes.items()})
    state["read_context"] = f"task-{task['id']}-v{task['version']}"
    return full, CHECKPOINT_HEADER + json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def constraints_delivered(checkpoint, messages, readers):
    """A checkpoint or an unrelated excerpt alone does not verify user instructions."""
    calls = {call["id"] for msg in messages if msg["role"] == "assistant"
             for call in msg.get("tool_calls", ()) if call["function"]["name"] in readers}
    missing = dict(zip(map(tuple, checkpoint["constraint_spans"]), checkpoint["constraints"], strict=True))
    for msg in messages:
        if msg["role"] != "tool" or msg["tool_call_id"] not in calls:
            continue
        for item in json.loads(msg["content"]).get("items", ()):
            if (item["source"] != checkpoint["source"] or item["role"] != "user"
                    or item["session"] != checkpoint["session"]):
                continue
            offset = item.get("start", 0)
            for a, b in list(missing):
                if a >= offset and item["text"][a-offset:b-offset] == missing[a, b]:
                    del missing[a, b]
    return not missing


def unresolved_calls(store, session):
    """Interrupted dispatch is unknown. The absence of a receipt never authorizes a replay."""
    return [dict(r) for r in store.db.execute("""SELECT t.turn_id, t.time,
        json_extract(t.payload,'$.tool') AS tool,json_extract(t.payload,'$.call_id') AS call_id
        FROM turn_events t WHERE t.session=? AND t.kind='tool_dispatched'
          AND NOT EXISTS (SELECT 1 FROM turn_events r
            WHERE r.session=t.session AND r.turn_id=t.turn_id AND r.kind='tool_result'
            AND json_extract(r.payload,'$.call_id')=json_extract(t.payload,'$.call_id')
            AND json_extract(r.payload,'$.status') IN ('ok','error'))
          AND NOT EXISTS (SELECT 1 FROM memory_access_log l WHERE l.session=t.session
              AND l.turn_id=t.turn_id AND l.action='block')
        ORDER BY t.id DESC LIMIT 20""", (session,))]
