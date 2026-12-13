"""Bounded tool snapshots. Only the host can supply a file grant or choose a storage path."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from uuid import uuid4

from evomind.memory.notes import scope_for
from evomind.tools.files import link_like
from evomind.tools.spec import ToolSpec


INLINE_BYTES = 4096
MAX_BYTES = 256 * 1024
PAGE_CHARS = 1200


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS artifacts (
        id TEXT PRIMARY KEY, session TEXT NOT NULL, turn_id TEXT NOT NULL, call_id TEXT NOT NULL,
        scope TEXT NOT NULL, grant_hash TEXT NOT NULL, revision INTEGER NOT NULL,
        sha256 TEXT NOT NULL, size INTEGER NOT NULL, created TEXT NOT NULL,
        UNIQUE(session, turn_id, call_id),
        FOREIGN KEY(session,turn_id) REFERENCES turns(session,turn_id))""")


def directory(store):
    db = Path(store.db.execute("PRAGMA database_list").fetchone()["file"])
    folder = db.with_name(db.name + ".artifacts")
    if folder.exists() and (link_like(folder.lstat()) or not folder.is_dir()):
        raise ValueError("产物目录不可用。")
    return folder


def project(store, session, turn_id, call_id, grant, revision, result):
    """Small receipts stay inline. The full redacted JSON is immutable and content checked."""
    raw = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")
    if len(raw) <= INLINE_BYTES or result.get("error"):
        return result
    if len(raw) > MAX_BYTES:
        return {"error":"result_too_large", "message":"工具输出超过存储上限。"}
    identifier, digest = uuid4().hex, hashlib.sha256(raw).hexdigest()
    try:
        with store.write_transaction():
            if store.access_revision() != revision:
                return {"error":"access_changed"}
            folder = directory(store)
            folder.mkdir(exist_ok=True, mode=0o700)
            file = folder / identifier
            with file.open("xb") as stream:
                stream.write(raw)
            store.db.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?,?,?,?,?)",
                (identifier, session, turn_id, call_id, scope_for(store, session), grant, revision,
                 digest, len(raw), store._timestamp()))
    except (ValueError, OSError):
        return {"error":"artifact_unavailable", "message":"结果未能完整保存，请缩小读取范围。"}
    summary = {k:result[k] for k in ("path","start_line","end_line","next_line","exit_code","timed_out","status")
               if k in result}
    if "path" in result and "sha256" in result:
        summary["file_sha256"] = result["sha256"]
    return {**summary, "artifact":identifier, "sha256":digest, "bytes":len(raw),
            "evidence":{"kind":"artifact", "id":identifier, "sha256":digest},
            "preview":raw.decode("utf8")[:360], "message":"完整 JSON 可用 read_artifact 按字符偏移回读。"}


def read(store, session, ref, grant, *, current_turn=None):
    identifier, start = ref.get("id"), ref.get("start", 0)
    if (not grant or not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier)
            or type(start) is not int or not 0 <= start < MAX_BYTES):
        return None
    row = store.db.execute("""SELECT a.*,t.run_id FROM artifacts a JOIN turns t USING(session,turn_id)
        WHERE a.id=? AND a.grant_hash=? AND a.scope=? AND a.revision=?""",
        (identifier, grant, scope_for(store, session), store.access_revision())).fetchone()
    if not row or ref.get("sha256",row["sha256"]) != row["sha256"]:
        return None
    if not (current_turn and row["session"] == session and current_turn == row["turn_id"]):
        # A previous tool receipt must still belong to a usable answer. Other sessions also need a grant.
        if not store.completed_turns(row["session"], 1, source=row["run_id"]) or not row["run_id"]:
            return None
        if row["session"] != session and not store.db.execute("""SELECT 1 FROM history_grants
                WHERE session=? AND through_id>=?""", (row["session"], row["run_id"])).fetchone():
            return None
    try:
        file = directory(store) / identifier
        info = file.lstat()
        if (link_like(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or
                info.st_size != row["size"] or info.st_size > MAX_BYTES):
            return None
        with file.open("rb") as stream:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                return None
            raw = stream.read(MAX_BYTES+1)
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            return None
        text = raw.decode("utf8")
    except (OSError, ValueError):
        return None
    if start >= len(text):
        return None
    end = min(start+PAGE_CHARS, len(text))
    return dict(kind="artifact", id=identifier, sha256=row["sha256"], session=row["session"],
                source=row["run_id"], text=text[start:end], start=start, next=end if end<len(text) else None)


def reader(store, session, turn_id, grant, *, allow_history):
    def fetch(artifact, start="0"):
        if not re.fullmatch("[0-9]{1,6}", start):
            return {"error":"invalid_offset"}
        ref = {"id":artifact, "start":int(start)}
        page = read(store, session, ref, grant, current_turn=turn_id)
        if not page or (page["source"] is not None and not allow_history):
            return {"error":"artifact_unavailable"}
        return page
    return ToolSpec("artifact", fetch, "回读本轮或获准历史的大型工具输出。artifact 使用回执编号，start 为字符偏移，默认 0。",
                    optional=("start",), permission="artifact_read", replay_safe=True)
