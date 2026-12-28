"""Bounded tool snapshots. Only the host can supply a file grant or choose a storage path."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from uuid import uuid4

from evomind.memory.evidence import resolve_evidence
from evomind.memory.history import granted_through, reusable_turn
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
    summary = {k:result[k] for k in ("path","start_line","end_line","next_line","exit_code","timed_out","status",
                                    "snapshot_sha256","compared_to","snapshot_state")
               if k in result}
    if "path" in result and "sha256" in result:
        summary["file_sha256"] = result["sha256"]
    return {**summary, "artifact":identifier, "sha256":digest, "bytes":len(raw),
            "evidence":{"kind":"artifact", "id":identifier, "sha256":digest},
            "preview":raw.decode("utf8")[:360], "message":"用 read_artifact 分页读完整 JSON。"}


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
        if not row["run_id"]:
            return None
        rows = store.completed_turns(row["session"], 1, source=row["run_id"], task=bool(current_turn))
        if not rows:
            return None
        if current_turn and (row["run_id"] > granted_through(store, row["session"]) or not reusable_turn(rows[0])):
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
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(info, opened) or opened.st_nlink != 1 or opened.st_size != info.st_size:
                return None
            raw = stream.read(opened.st_size+1)
        if len(raw) != info.st_size or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            return None
        text = raw.decode("utf8")
    except (OSError, ValueError):
        return None
    return _page(text, start, kind="artifact", id=identifier, sha256=row["sha256"],
                 session=row["session"], source=row["run_id"])


def _page(text, start, **metadata):
    if start >= len(text):
        return None
    end = start + PAGE_CHARS
    return dict(metadata, text=text[start:end], start=start, next=end if end<len(text) else None)


class TurnOutputs:
    """Project already delivered reads. The Runtime owns the original receipts until the turn ends."""

    def __init__(self, grant, revision):
        self.grant = grant
        self.revision = revision
        self.results = {}
        self.previews = {}
        self.receipts = {}
        self.web_reader = None

    def pressure(self, budget, first, calls, maximum):
        """After several reads, reserve headroom only if the observed growth would overflow."""
        size = budget["estimated_input_tokens"]
        limit = budget["input_token_limit"]
        if size > limit:
            return size - limit
        if calls < 3 or calls >= maximum or size <= limit // 2:
            return 0
        if self.previews or (size - first) * maximum > (limit - first) * calls:
            return size - limit // 2
        return 0

    def fold(self, messages, history, delivered, registry, excess):
        """Only the prompt changes. Keep every call ID and the complete newest batch."""
        tools = (m for m in messages if m["role"] == "tool")
        for message, exchange in zip(tools, history[:delivered]):
            call, result = exchange.call, exchange.reply.result
            spec = registry.get(call.request.name)
            web = self.grant is None and call.request.name == "read_web"
            if (not spec or spec.permission != ("public_web" if web else "local_read")
                    or (not web and not self.grant) or spec.artifact_scope != self.grant
                    or call.call_id in self.previews or result.get("error") or "artifact" in result
                    or message["tool_call_id"] != call.request.provider_call_id):
                continue
            original = message["content"]
            if not isinstance(original, str) or len(original) < 512:
                continue
            ref = {k: result[k] for k in ("url", "title", "truncated", "path", "start_line", "end_line", "next_line", "sha256",
                                          "exit_code", "timed_out", "status")
                   if k in result}
            text = result.get("text")
            if not isinstance(text, str):
                text = original
            identifier = "turn-" + uuid4().hex
            ref.update(artifact=identifier, preview=text if len(text)<=256 else text[:128] + "…" + text[-128:],
                       message="节选。本轮用 read_artifact 查原回执。")
            preview = json.dumps(ref, ensure_ascii=False, separators=(",", ":"))
            saved = (len(json.dumps(original, ensure_ascii=False).encode()) -
                     len(json.dumps(preview, ensure_ascii=False).encode()))
            if web and not self.previews:
                saved -= 512  # Reserve space for the one new reader declaration.
            if saved <= 0:
                continue
            self.results[identifier] = result
            self.previews[call.call_id] = preview
            message["content"] = preview
            excess -= saved
            if excess <= 0:
                break

    def page(self, store, session, identifier, start):
        if self.revision != store.access_revision():
            return None
        if identifier in self.results:
            text = json.dumps(self.results[identifier], ensure_ascii=False, separators=(",", ":"))
            return _page(text, start, kind="turn_output", id=identifier,
                         session=session if self.grant else None, source=None)
        # Only handles actually issued to this request can reach a historical event.
        ref = self.receipts.get(identifier)
        if not ref or not self.grant:
            return None
        event = resolve_evidence(store, session, ref, artifact_scope=self.grant)
        if not event:
            return None
        result = event["value"]
        if "artifact" in result:
            page = read(store, session, {"id": result["artifact"], "sha256":result.get("sha256"),
                                         "start":start}, self.grant)
            if not page or (page["session"],page["source"]) != (event["session"],event["run_id"]):
                return None
            return {**page, "id":identifier, "tool":ref["tool"]}
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        return _page(text, start, kind="tool", id=identifier, tool=ref["tool"],
                     session=event["session"], source=event["run_id"])


def reader(store, session, turn_id, grant, *, allow_history, outputs=None, scope_valid=None):
    def fetch(artifact, start="0"):
        if not re.fullmatch("[0-9]{1,6}", start):
            return {"error":"invalid_offset"}
        if scope_valid and not scope_valid():
            return {"error":"artifact_unavailable"}
        ref = {"id":artifact, "start":int(start)}
        if outputs and outputs.grant == grant and artifact.startswith(("turn-", "r-")):
            page = outputs.page(store, session, artifact, ref["start"])
        else:
            page = read(store, session, ref, grant, current_turn=turn_id)
        if not page or (page["source"] is not None and not allow_history):
            return {"error":"artifact_unavailable"}
        return page
    return ToolSpec("artifact", fetch, "按回执编号分页读原结果。start 为字符偏移，默认 0。",
                    optional=("start",), permission="artifact_read", replay_safe=True)
