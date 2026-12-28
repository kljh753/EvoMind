"""A bounded view of committed tool events for the current task. Never replays actions."""

import json
import re

from evomind.memory.history import granted_through, reusable_turn


READS = {"list_files", "search_files", "search_content", "read_file"}
WRITES = {"create_file", "edit_file"}
RUNS = {"run_tests", "run_python", "run_shell"}
TRACKED = READS | WRITES | RUNS
VERSIONED = WRITES | {"read_file", "run_python", "run_tests"}
MAX_STEPS = 8


def _sources(store, session, last, checkpoint, visible):
    """Follow only pointers issued for this task. A checkpoint can anchor its original turn."""
    task = (checkpoint["id"], checkpoint["version"]) if checkpoint else (None, None)
    anchor_only = False
    if (not last or (last["task_id"], last["task_version"]) != task
            or (checkpoint and checkpoint["session"] != session and not (
                last["work_scope"] or last["work_steps"] or last["work_step"]))):
        if not checkpoint:
            return None
        session = checkpoint["session"]
        through = granted_through(store, session)
        # Check two exact IDs only. Another task at the grant boundary cannot supply progress.
        anchor = checkpoint["source"]
        if anchor > through:
            return None
        rows = store.completed_turns(session, 2, sources={anchor, through}, task=True)
        last = next((r for r in rows if reusable_turn(r) and (
            r["run_id"] == anchor or (r["task_id"],r["task_version"]) == task)), None)
        if last is None:
            return None
        anchor_only = last["run_id"] == anchor
        visible = False
    else:
        through = granted_through(store, session)
    source = last["run_id"]
    if not visible:
        if source > through:
            return None
        if "user_text" not in last:
            rows = store.completed_turns(session, 1, source=source, task=True)
            if not rows or not reusable_turn(rows[0]):
                return None
            last = rows[0]
    origin = source if anchor_only else last["work_origin"] or source
    prior = [] if anchor_only else json.loads(last["work_steps"] or "[]")
    if not isinstance(prior, list):
        return None
    if not anchor_only and last["work_step"]:  # Earlier versions only retained one pointer.
        prior.append(last["work_step"])
    ids = {i for i in prior[:MAX_STEPS] if type(i) is int and 0 < i < source and i <= through}
    if origin != source and not checkpoint:
        if not 0 < origin < source or origin > through:
            return None
        ids.add(origin)
    rows = store.completed_turns(session, len(ids), sources=ids, task=True) if ids else ()
    turns = {row["run_id"]:row for row in rows if reusable_turn(row)}
    if len(turns) != len(ids):
        return None
    turns[source] = last
    return session, origin, turns, through


def _events(store, owner, turns, revision):
    # Use the turn index and project metadata only. Never deserialize logs, arguments or traces here.
    by_turn = {row["turn_id"]:row for row in turns.values()}
    rows = store.db.execute("""SELECT id, turn_id, json_extract(payload,'$.tool') AS tool,
        json_extract(payload,'$.status') AS status, json_extract(payload,'$.result.exit_code') AS code,
        json_extract(payload,'$.result.timed_out') AS timed_out, json_extract(payload,'$.result.error') AS error,
        json_extract(payload,'$.result.path') AS path, json_extract(payload,'$.result.start_line') AS line,
        COALESCE(json_extract(payload,'$.result.snapshot_sha256'),json_extract(payload,'$.result.file_sha256'),
                 json_extract(payload,'$.result.sha256')) AS digest
        FROM turn_events WHERE session=? AND turn_id IN (SELECT value FROM json_each(?))
        AND kind='tool_result' AND access_revision=? ORDER BY id DESC""",
        (owner,json.dumps(list(by_turn)),revision))
    for row in rows:
        if row["tool"] in TRACKED and row["error"] != "duplicate_call":
            yield row, by_turn[row["turn_id"]]


def _status(row):
    if row["timed_out"]:
        return "timeout"
    if row["status"] != "ok":
        return row["status"]
    if row["tool"] in RUNS:
        return f"exit={row['code']}" if type(row["code"]) is int else "unknown"
    return "ok"


def working_state(store, session, last, checkpoint, revision, *, visible, tools, grant):
    chain = _sources(store, session, last, checkpoint, visible)
    if not chain:
        return None
    owner, origin, turns, through = chain
    # Newest outcome per operation and file. Protect effects and failures from read-only churn.
    important, reads, seen = [], [], set()
    edited = False
    for row, turn in _events(store, owner, turns, revision):
        tool, status = row["tool"], _status(row)
        spec = tools.get(tool)
        scoped = bool(grant and turn["work_scope"] == grant and spec and spec.artifact_scope == grant
                      and turn["run_id"] <= through)
        path = row["path"] if scoped and isinstance(row["path"], str) else ""
        key = tool, path, row["line"] if path else None
        if key in seen:
            continue
        seen.add(key)
        if tool in RUNS and edited:
            status += " (后有写入)"
        if scoped and status == "error" and row["error"] in {
                "stale_file", "not_found", "invalid_path", "not_unique", "path_denied", "file_denied",
                "sandbox_unavailable", "scope_too_large", "file_too_large", "result_too_large"}:
            status = row["error"]
        if tool in WRITES and status == "ok":
            edited = True
        target = reads if tool in READS and status == "ok" else important
        if len(target) < MAX_STEPS:
            target.append((row, turn["run_id"], status, path, scoped))
        if len(important) == MAX_STEPS:
            break
    chosen = (important + reads)[:MAX_STEPS]
    if not chosen and (checkpoint or origin > through):
        return None

    steps, refs, versions, sources = [], {}, {}, set()
    for row, source, status, path, scoped in sorted(chosen, key=lambda item: item[0]["id"]):
        tool = row["tool"]
        item = [tool, status]
        sources.add(source)
        if scoped and row["status"] == "ok":
            handle = f"r-{row['id']}"
            item.append(handle)
            refs[handle] = dict(kind="tool", session=owner, run_id=source, event_id=row["id"], tool=tool)
            if path:
                item.append(path + (f":{row['line']}" if type(row["line"]) is int else ""))
                if tool in VERSIONED and isinstance(row["digest"], str) and re.fullmatch("[a-f0-9]{64}", row["digest"]):
                    versions[(tool if tool in RUNS else "file",path)] = (handle, row["digest"])
        steps.append(item)
    header = "历史回执，须核实现状。"
    if refs:
        header += "用 read_artifact 查 r- 编号。"
    if grant and any(turns[s]["work_scope"] and turns[s]["work_scope"] != grant for s in sources):
        header += "目录授权不同，旧结果不可沿用。"
    state = {"source":max(sources), "steps":steps} if steps else {}
    pointers = sorted(sources) if owner == session else []
    visible_sources = last["visible_sources"] if last else []
    if not checkpoint and origin <= through:
        sources.add(origin)
        if origin not in visible_sources and "user_text" in turns[origin]:
            goal = turns[origin]["user_text"]
            state.update(origin=origin, user=goal if len(goal)<=200 else goal[:180]+"…〔须回读〕")
    evidence = ""
    if steps:
        evidence = header + "\n" + json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    elif state:
        evidence = f"原话 #{origin}\n" + json.dumps(state["user"], ensure_ascii=False)
    brief = "历史回执，待核。" + " ".join(f"{name}={status}" for name,status,*_ in steps) if steps else ""
    return dict(origin=origin if owner == session else None, pointers=pointers,
                sources=[dict(source=s, role="user", session=owner) for s in sorted(sources)],
                memory_ids={v for s in sources for v in json.loads(turns[s]["memory_ids"])},
                refs=refs, versions=versions, evidence=evidence, brief=brief if len(brief) < len(evidence) else "")


def compare_snapshot(work, request, result):
    """Check against an actual live read or execution. Never scan or run a tool on resume."""
    if request.name not in ("read_file", "run_tests", "run_python"):
        return result
    kind = "file" if request.name == "read_file" else request.name
    path = request.arguments.get("path")
    previous = work["versions"].get((kind, path)) if isinstance(path, str) else None
    if not previous:
        return result
    handle, digest = previous
    current = result.get("file_sha256", result.get("sha256")) if kind == "file" else result.get("snapshot_sha256")
    state = "unavailable" if result.get("error") or not current else "same" if current == digest else "changed"
    return {**result, "compared_to":handle, "snapshot_state":state}
