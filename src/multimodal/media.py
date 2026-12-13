"""本机媒体原件、派生文本和按回合授权的读取。"""

import base64
import binascii
import hashlib
import http.client
import json
from uuid import uuid4

from evomind.core.models import ModelProtocolError
from evomind.storage.projects import PEERS
from evomind.storage.values import cutoff
from evomind.tools.spec import ToolSpec

from .media_formats import check_media, image_part, speech_wav, stills

MAX_BYTES = 8 * 1024 * 1024
MAX_FILES = 4
FIELDS = """a.id,a.session,a.turn_id,a.name,a.mime,a.size,a.seconds,a.created,a.description,
            a.transcript,a.asr_state,t.run_id AS source"""
VISIBLE_ATTACHMENTS = f"""SELECT {FIELDS} FROM attachments a
    JOIN usable_turns t USING(session,turn_id) JOIN history_grants g ON g.session=t.session
    WHERE a.deleted=0 AND t.run_id<=g.through_id AND a.session IN ({PEERS})"""


def search_terms(query):
    words = list(dict.fromkeys(query.lower().split()))
    if len(query) > 150 or not 1 <= len(words) <= 8:
        raise ValueError("请提供一至八个关键词，共不超过 150 字符。")
    return words


def excerpt(text, limit, words):
    if len(text) <= limit:
        return text
    lowered = text.lower()
    offsets = [(len(word), -lowered.find(word)) for word in words if word in lowered]
    first_hit = -max(offsets, default=(0, 0))[1]
    start = min(max(0, first_hit - limit // 4), len(text) - limit)
    return ("…" if start else "") + text[start:start + limit] + ("…" if start + limit < len(text) else "")


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS attachments (
        id TEXT PRIMARY KEY, session TEXT NOT NULL, turn_id TEXT NOT NULL, name TEXT NOT NULL,
        mime TEXT NOT NULL, size INTEGER NOT NULL, seconds REAL, created TEXT NOT NULL,
        file TEXT NOT NULL, sha256 TEXT NOT NULL, ordinal INTEGER NOT NULL, deleted INTEGER NOT NULL DEFAULT 0,
        description TEXT NOT NULL DEFAULT '', transcript TEXT, asr_state TEXT, asr_ms INTEGER, asr_request TEXT,
        UNIQUE(session,turn_id,ordinal), FOREIGN KEY(session,turn_id) REFERENCES turns(session,turn_id))""")
    db.execute("CREATE INDEX IF NOT EXISTS attachment_source ON attachments(session,turn_id,deleted)")


def root(db_path):
    return db_path.resolve().with_name(db_path.resolve().name + ".media")


def path_for(folder, filename):
    path = folder / filename
    if folder.is_symlink() or path.resolve().parent != folder.resolve() or path.is_symlink():
        raise ValueError("附件路径无效。")
    return path


def listing(store, *, session=None, turn_id=None):
    sql = f"""SELECT {FIELDS} FROM attachments a JOIN turns t USING(session,turn_id)
              WHERE a.deleted=0"""
    if session is not None:
        sql += " AND a.session=? AND a.turn_id=?"
        return [dict(r) for r in store.db.execute(sql + " ORDER BY a.ordinal", (session, turn_id))]
    return [dict(r) for r in store.db.execute(f"""SELECT {FIELDS},p.name AS project,p.id AS project_id FROM attachments a
         JOIN turns t USING(session,turn_id) LEFT JOIN project_sessions ps ON ps.session=a.session
         LEFT JOIN projects p ON p.id=ps.project WHERE a.deleted=0 ORDER BY a.created DESC""")]


def asset(store, identifier):
    row = store.db.execute("SELECT * FROM attachments WHERE id=? AND deleted=0", (identifier,)).fetchone()
    if not row:
        raise ValueError("附件不存在或已删除。")
    return row


def change(store, folder, body):
    identifier = body.get("id")
    if not isinstance(identifier, str):
        raise ValueError("附件编号无效。")
    action = body.get("action")
    with store.write_transaction():
        row = asset(store, identifier)
        if action == "describe":
            description = body.get("description")
            if not isinstance(description, str) or len(description) > 1000:
                raise ValueError("描述最多 1000 字。")
            store.db.execute("UPDATE attachments SET description=? WHERE id=?", (description.strip(), identifier))
        elif action == "delete":
            store.db.execute("UPDATE attachments SET deleted=1,description='',transcript=NULL WHERE id=?", (identifier,))
            store.access_event("media", row["session"], row["turn_id"], identifier)
        else:
            raise ValueError("未知附件操作。")
    if action == "delete":
        path_for(folder, row["file"]).unlink(missing_ok=True)


def post_asr(key, data):
    boundary = uuid4().hex
    head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    body = head.encode() + data + f"\r\n--{boundary}--\r\n".encode()
    connection = http.client.HTTPSConnection("api.deepseek.com",timeout=60)
    try:
        connection.request("POST","/v1/tools/asr",body,{"Authorization":f"Bearer {key}",
            "Content-Type":f"multipart/form-data; boundary={boundary}"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"语音转录服务返回 HTTP {response.status}。")
        return json.loads(response.read(1024*1024))
    finally:
        connection.close()


def asr_usage(store):
    return dict(store.db.execute("""SELECT COUNT(asr_state) AS requests,
        COUNT(CASE WHEN asr_state='reserved' THEN 1 END) AS unresolved,
        COALESCE(SUM(asr_ms),0) AS duration_ms,
        COALESCE(SUM((asr_ms+999)/1000),0) AS billed_seconds FROM attachments""").fetchone())


def transcribe(store, folder, identifier, key, *, post=post_asr):
    if not key or not isinstance(identifier,str):
        raise ValueError("请配置 DeepSeek 密钥并选择附件。")
    with store.write_transaction():
        row = asset(store, identifier)
        if row["asr_state"] == "settled":
            return {"text":row["transcript"],"duration_ms":row["asr_ms"]}
        if row["asr_state"]:
            raise ValueError("已有在途或待核对的转录请求，请先核对供应商用量。")
        data = speech_wav(path_for(folder,row["file"]).read_bytes(),row["mime"])
        store.db.execute("UPDATE attachments SET asr_state='reserved' WHERE id=?", (identifier,))
    try:
        reply = post(key,data)
        text, duration = reply["text"], reply["duration_ms"]
        if (not isinstance(text,str) or type(duration) is not int or not 0 < duration <= 121000
                or not isinstance(reply["request_id"],str)):
            raise ValueError("未取得有效的语音转录回执。")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise ValueError("语音转录未取得可结算回执，请核对供应商用量。") from exc
    with store.write_transaction():
        store.db.execute("""UPDATE attachments SET transcript=CASE WHEN deleted=0 THEN ? ELSE NULL END,
            asr_ms=?,asr_request=?,asr_state='settled' WHERE id=?""",(text[:10000],duration,reply["request_id"],identifier))
    return {"text":text[:10000],"duration_ms":duration}


class TurnMedia:
    def __init__(self, store, folder, session, turn, uploads, allow):
        self.store, self.folder, self.session, self.turn = store, folder, session, turn
        self.allow = allow
        self.files = []
        self.created = []
        self.sent = {}
        self.refs = set()
        self.parts_cache = {}
        if not isinstance(uploads, list) or len(uploads) > MAX_FILES:
            raise ValueError("每条消息最多 4 个附件。")
        total = 0
        for upload in uploads:
            if not isinstance(upload, dict):
                raise ValueError("附件格式无效。")
            name, encoded = upload.get("name"), upload.get("data")
            if not isinstance(name, str) or not name.strip() or len(name) > 150 or any(ord(c)<32 or c in "/\\\x00" for c in name):
                raise ValueError("附件名称无效。")
            if not isinstance(encoded, str):
                raise ValueError("附件内容无效。")
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("附件内容无法解码。") from exc
            total += len(data)
            if not data or total > MAX_BYTES:
                raise ValueError("一条消息的附件总大小最多 8 MiB。")
            mime, seconds = check_media(data)
            self.files.append((name, data, mime, seconds, hashlib.sha256(data).hexdigest()))

    def bind(self, added):
        if not added:
            existing = self.store.db.execute("""SELECT name,sha256 FROM attachments
                        WHERE session=? AND turn_id=? ORDER BY ordinal""", (self.session, self.turn)).fetchall()
            if [tuple(row) for row in existing] != [(name, digest) for name, _, _, _, digest in self.files]:
                raise ValueError("此回合编号已关联其他附件。")
            return
        for ordinal, (name,data,mime,seconds,digest) in enumerate(self.files):
            identifier = uuid4().hex
            self.folder.mkdir(exist_ok=True, parents=True)
            path = path_for(self.folder, identifier)
            self.created.append(path)
            with path.open("xb") as stream:
                stream.write(data)
            self.store.db.execute("""INSERT INTO attachments(id,session,turn_id,name,mime,size,seconds,created,file,sha256,ordinal)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (identifier,self.session,self.turn,name,mime,len(data),seconds,self.store._timestamp(),identifier,digest,ordinal))

    def cleanup(self):
        for path in self.created:
            if not self.store.db.execute("SELECT 1 FROM attachments WHERE file=?", (path.name,)).fetchone():
                path.unlink(missing_ok=True)

    def visible(self, clause, args, limit=6):
        return self.store.db.execute(f"""{VISIBLE_ATTACHMENTS} AND {clause}
            ORDER BY a.created DESC, a.id LIMIT ?""", (self.session, *args, limit)).fetchall()

    def search(self, query, since=None, until=None, session=None, kind=None):
        try:
            words = search_terms(query)
        except ValueError as exc:
            return {"error": "invalid_query", "message": str(exc), "items": []}
        if kind not in (None, "image", "audio", "video"):
            return {"error": "invalid_kind", "items": []}
        try:
            start, end = cutoff(since) if since else "", cutoff(until)
            if start > end:
                raise ValueError("开始时间晚于结束时间。")
        except (ValueError, OverflowError):
            return {"error": "invalid_time", "items": []}
        coverage = " + ".join("(instr(content, ?) > 0)" for _ in words)
        filename_hits = " + ".join("(instr(lower(name), ?) > 0)" for _ in words)
        rows = self.store.db.execute(f"""WITH eligible AS (
            {VISIBLE_ATTACHMENTS}
            AND a.created BETWEEN ? AND ? AND (? IS NULL OR a.session=?)
            AND (? IS NULL OR a.mime LIKE ?)
        ), ranked AS (
            SELECT *, ({coverage}) AS hits, ({filename_hits}) AS name_hits FROM (
                SELECT *, lower(name || ' ' || description || ' ' || COALESCE(transcript,'')) AS content
                FROM eligible)
        )
        SELECT * FROM ranked WHERE hits>0
        ORDER BY lower(name)=? DESC, hits DESC, name_hits DESC, created DESC, id LIMIT 6""",
            (self.session, start, end, session, session, kind, f"{kind}/%", *words, *words, query.strip().lower()))
        return {"items": [self.evidence(row, summary=True, words=words) for row in rows]}

    def evidence(self, row, *, summary=False, words=()):
        return {key: row[key] for key in ("id", "name", "mime", "seconds", "session", "source", "created")} | {
            "description": excerpt(row["description"], 180 if summary else 1000, words),
            "transcript": excerpt(row["transcript"] or "", 300 if summary else 3000, words),
        }

    def read(self, attachment, query=None):
        rows = self.visible("a.id=?", (attachment,), 1)
        if not rows:
            return {"error":"attachment_unavailable"}
        try:
            words = search_terms(query) if query is not None else ()
        except ValueError as exc:
            return {"error": "invalid_query", "message": str(exc)}
        return {"items": [self.evidence(rows[0], words=words)]}

    def registry(self, history_access):
        if not history_access or not self.visible("1=1", (), 1):
            return {}
        return {
            "search_media": ToolSpec("query", self.search,
                                     "查找已授权的历史附件。将文件名、描述或转录线索拆为最多八个空格分隔的关键词。"
                                     "可限定来源 session、媒体 kind（image、audio 或 video）和带时区的 ISO 时间。",
                                     optional=("since", "until", "session", "kind")),
            "read_media": ToolSpec("attachment",self.read,"读取 search_media 返回的附件 id 所对应的描述和转录。"
                                   "可传 query 查看长转录中与关键词相邻的片段。"
                                   "用户允许本轮发送媒体时，也可获得图片或视频采样帧。", optional=("query",)),
        }

    def parts(self, row):
        if not self.allow or row["mime"] == "audio/wav":
            return []
        if row["id"] not in self.parts_cache:
            data = path_for(self.folder, row["file"]).read_bytes()
            self.parts_cache[row["id"]] = [image_part(data,row["mime"])] if row["mime"].startswith("image/") else stills(data)
        return self.parts_cache[row["id"]]

    def payload(self, payload):
        if "response_format" in payload:
            return payload
        messages = [dict(m) for m in payload["messages"]]
        current = listing(self.store,session=self.session,turn_id=self.turn)
        if current and self.allow:
            question = next(m for m in reversed(messages) if m["role"] == "user")
            parts = [{"type":"text","text":question["content"] or "请查看本条消息的附件。"}]
            parts.append({"type":"text","text":"音频资料仅能使用已有语音转录。视频依据采样帧与已有语音转录，不代表完整内容。"})
            for row in current:
                self.refs.add(row["id"])
                evidence = self.evidence(row)
                uploads = self.parts(asset(self.store,row["id"]))
                self.sent[row["id"]] = {"id":row["id"],"name":row["name"],"mode":"图片/采样帧" if uploads else "附件资料"}
                parts.append({"type":"text","text":"本条消息的附件资料："+json.dumps(evidence,ensure_ascii=False)})
                parts.extend(uploads)
            if not any(part["type"] == "image_url" for part in parts):
                question["content"] = "\n".join(part["text"] for part in parts)
            else:
                question["content"] = parts
        tools = {c["id"]:c["function"]["name"] for m in messages for c in m.get("tool_calls", [])}
        for message in messages:
            if message["role"] != "tool" or tools.get(message["tool_call_id"]) not in ("search_media","read_media"):
                continue
            for row in json.loads(message["content"]).get("items", []):
                visible = self.visible("a.id=?", (row["id"],), 1)
                if not visible:
                    raise ModelProtocolError("附件授权已变化，请重新提问。")
                self.refs.add(row["id"])
                if tools[message["tool_call_id"]] == "search_media":
                    continue
                uploads = self.parts(asset(self.store,row["id"]))
                self.sent[row["id"]] = {"id":row["id"],"name":row["name"],"mode":"图片/采样帧" if uploads else "描述或转录"}
                if uploads:
                    message["content"] = [{"type":"text","text":message["content"]},*uploads]
        return {**payload,"messages":messages}
