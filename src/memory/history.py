"""在本机已授权会话内读取原始证据。来源号是稳定的 run 事件 ID。"""

import json
import re

from evomind.core.retrieval import rank_text
from evomind.core.semantic import configured_encoder
from evomind.storage.projects import PEERS
from evomind.storage.values import cutoff
from evomind.tools.spec import ToolSpec
from .timeline import reading_hints


def granted_through(store, session):
    """The grant covers run IDs up to a fixed boundary, never subsequent turns."""
    row = store.db.execute("""SELECT through_id FROM history_grants WHERE session=?
        AND EXISTS (SELECT 1 FROM web_memory_settings WHERE id=1 AND mode IN ('review','auto'))""",
        (session,)).fetchone()
    return row[0] if row else 0


def reusable_turn(row):
    from .formation import TURN_ONLY
    return not row["private_turn"] and not TURN_ONLY.match(row["user_text"].lstrip())


def create_usable_turns(db):
    definition = """CREATE VIEW usable_turns AS
        SELECT t.session,t.turn_id,t.started_at,t.user_text,t.run_id,e.time AS answered_at,
        e.value AS answer,
        CASE WHEN COALESCE(json_extract(e.trace,'$.context.depends_on_context'),1)=0 THEN 1
             ELSE COALESCE(json_extract(e.trace,'$.context.access_revision'),0) >=
             (SELECT COALESCE(MAX(seq),0) FROM memory_access_log
              WHERE action IN ('revoke','pause','block','forget','off','strategy')
                 OR (action IN ('memory_change','memory_state') AND CAST(detail AS INTEGER) IN (
                     SELECT json_extract(s.value,'$.id') FROM json_each(e.trace,'$.context.memory_sources') s
                     UNION ALL SELECT value FROM json_each(e.trace,'$.context.inherited_memory_ids')))
                 OR (action='media' AND detail IN (SELECT value FROM json_each(e.trace,'$.context.media_refs')))
                 OR (action='project' AND (session=t.session OR session IN (
                     SELECT json_extract(h.value,'$.session') FROM json_each(e.trace,'$.context.history_sources') h
                     UNION SELECT m.session FROM json_each(e.trace,'$.context.memory_sources') s
                     JOIN events m ON m.id=json_extract(s.value,'$.id'))))) END AS answer_allowed
        FROM turns t JOIN events e ON t.run_id=e.id
        WHERE json_extract(e.trace,'$.stop_reason') IN ('final_answer','partial_answer')
        AND NOT EXISTS (SELECT 1 FROM memory_access_log l WHERE l.action='block'
            AND l.session=t.session AND l.turn_id=t.turn_id)"""
    installed = db.execute("SELECT sql FROM sqlite_master WHERE name='usable_turns'").fetchone()
    if installed and installed[0] == definition:
        return
    db.execute("DROP VIEW IF EXISTS usable_turns")
    db.execute(definition)


def _grant_view(db):
    db.execute("""CREATE VIEW IF NOT EXISTS history_grants AS
        SELECT l.session, CAST(l.detail AS INTEGER) AS through_id FROM memory_access_log l
        WHERE l.action='grant' AND l.seq=(SELECT MAX(x.seq) FROM memory_access_log x
        WHERE x.session=l.session AND x.action IN ('grant','revoke','pause'))""")


def pause_grants(store):
    """仅旧版显式关闭且留有授权的库需要更新视图。暂停可重新授权，不让来源永久失效。"""
    grants = store.db.execute("SELECT session FROM history_grants").fetchall()
    if grants:
        store.db.execute("DROP VIEW history_grants")
        _grant_view(store.db)
        for session, in grants:
            store.access_event("pause", session)


def migrate(db):
    db.execute("""CREATE INDEX IF NOT EXISTS access_by_source
        ON memory_access_log(session,turn_id,action,seq)""")
    _grant_view(db)
    create_usable_turns(db)
    db.execute("""CREATE VIEW IF NOT EXISTS history_messages AS
        WITH allowed AS (SELECT t.* FROM usable_turns t JOIN history_grants g
            ON t.session=g.session AND t.run_id<=g.through_id)
        SELECT run_id AS source,session,turn_id,'user' AS role,started_at AS time,user_text AS text FROM allowed
        UNION ALL SELECT run_id,session,turn_id,'assistant',answered_at,answer FROM allowed WHERE answer_allowed""")
    db.execute("""CREATE VIEW IF NOT EXISTS usable_memory AS
        SELECT e.* FROM events e WHERE e.kind='memory' AND NOT EXISTS (
          SELECT 1 FROM memory_access_log l WHERE l.action='block' AND l.session=e.session
          AND l.turn_id IN (json_extract(e.trace,'$.value_turn'),json_extract(e.trace,'$.source_turn'),
                            json_extract(e.trace,'$.decision_turn')))""")
    # 旧版 forget 对已处理审核项保留了空外键。恢复能明确定位的禁止来源。
    deleted = db.execute("""SELECT r.session,r.source_turn,r.decision_turn,r.topic,
        json_extract(t.memory_extraction,'$.candidates['||r.ordinal||'].value') AS value
        FROM memory_reviews r JOIN turns t ON t.session=r.session AND t.turn_id=r.source_turn
        WHERE r.memory_id IS NULL AND r.status IN ('confirmed','corrected','automatic')""").fetchall()
    for row in deleted:
        block_matches(db, row["topic"], [row["value"]], [(row["session"], row[k]) for k in ("source_turn","decision_turn")])


def block_matches(db, topic, values, origins):
    """在删除前保存禁止使用的回合 ID，不在控制日志中复制被删的文字。"""
    for term in {topic, *values} - {None, ""}:
        origins.extend(tuple(r) for r in db.execute("""SELECT t.session,t.turn_id FROM turns t
            LEFT JOIN events e ON e.id=t.run_id WHERE instr(lower(t.user_text),lower(?)) OR
            instr(lower(e.value),lower(?))""", (term,term)))
    for session, turn in set(origins):
        if turn:
            db.execute("""INSERT INTO memory_access_log(time,action,session,turn_id)
                SELECT strftime('%Y-%m-%dT%H:%M:%fZ','now'),'block',?,?
                WHERE NOT EXISTS (SELECT 1 FROM memory_access_log WHERE action='block' AND session=? AND turn_id=?)""",
                       (session,turn,session,turn))


def sources(store):
    return [dict(r) for r in store.db.execute("""SELECT t.session,COALESCE(d.title,t.session) AS title,p.name AS project,
        MAX(t.run_id) AS latest,g.through_id FROM turns t LEFT JOIN history_grants g ON g.session=t.session
        LEFT JOIN session_display d ON d.session=t.session LEFT JOIN project_sessions ps ON ps.session=t.session
        LEFT JOIN projects p ON p.id=ps.project WHERE t.run_id IS NOT NULL
        GROUP BY t.session ORDER BY t.session""")]


def change_access(store, session, action, source=None):
    with store.write_transaction():
        if action == "block":
            row = store.db.execute("SELECT turn_id FROM turns WHERE session=? AND run_id=?", (session,source)).fetchone()
            if not row:
                raise ValueError("该会话中找不到指定回合。")
            block_matches(store.db, None, [], [(session,row[0])])
            store.indexes.clear()
            store.db.execute("UPDATE memory_policy SET dirty=1,profile='[]' WHERE enabled=1")
            return
        if action not in ("grant", "revoke"):
            raise ValueError("未知历史授权操作。")
        latest = store.db.execute("SELECT MAX(run_id) FROM turns WHERE session=?", (session,)).fetchone()[0]
        if latest is None:
            raise ValueError("此会话还没有可选的已保存回合。")
        store.access_event(action, session, detail=str(latest) if action == "grant" else None)


def number(value, default=0):
    if value is None:
        return default
    if not str(value).isascii() or not str(value).isdecimal() or len(str(value)) > 18:
        raise ValueError("来源或游标应为非负整数。")
    return int(value)


def authorized_messages(db, session, *, origin=None, since=None, until=None):
    """Apply the same grant, project and time restrictions before either ranking path."""
    where, args = [f"session IN ({PEERS})"], [session]
    for name, op, value in (("session", "=", origin), ("time", ">=", since), ("time", "<=", until)):
        if value is not None:
            where.append(f"{name}{op}?")
            args.append(value if name == "session" else cutoff(value))
    return " AND ".join(where), args


def ranked_messages(query, rows, encoder, limit=10, *, index=None, scope=None):
    """Score overlapping passages, then keep the best excerpt per source and role."""
    spans = []
    for row in rows:
        text = row["text"]
        if not text or not text.strip():
            continue
        for start in range(0, len(text), 640):
            spans.append((row, start, text[start:start + 800]))
            if start + 800 >= len(text):
                break
    docs = ((i, "", span[2]) for i, span in enumerate(spans))
    if hasattr(encoder, "for_sessions"):
        encoder = encoder.for_sessions([row["session"] for row, _, _ in spans])
    order = rank_text(query, docs, encoder=encoder, limit=limit * 3, index=index, scope=scope)
    seen, items = set(), []
    for i in order:
        row, start, excerpt = spans[i]
        key = row["source"], row["role"]
        if key in seen:
            continue
        seen.add(key)
        item = dict(row)
        if len(excerpt) != len(item["text"]):
            item.update(start=start, end=start + len(excerpt), text=excerpt)
        items.append(item)
        if len(items) == limit:
            break
    return items


class HistoryReader:
    def __init__(self, store, budget, session=None):
        self.session = session
        self.store = store
        self.budget = budget
        self.shared = None
        self.sources = []
        self.search_hits = []
        self.excerpts = set()
        self.checkpoint = None

    def share_budget(self, memory_reader):
        self.shared = memory_reader

    def registry(self):
        return {
            "search_history": ToolSpec("query", self.search, "搜获准原话。since/until 用带时区的 ISO 时间，start/end 标片段。",
                                       optional=("session", "since", "until")),
            "read_context": ToolSpec("source", self.neighbors, "按来源号读原话及相邻回合。"),
            "read_session": ToolSpec("session", self.page, "顺读获准会话，续传 next_cursor。", optional=("cursor",)),
        }

    def _constraint_parts(self, item):
        """Read only the saved ranges from the freshly authorized user message."""
        spans = []
        for a, b in sorted(self.checkpoint["constraint_spans"]):
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
            else:
                spans.append((a, b))
        return [dict(item, start=a, end=b, text=item["text"][a:b]) for a, b in spans]

    def _read(self, select, *, search=False, focus=None):
        with self.store.db:
            self.store.db.execute("BEGIN")
            if not self.store.db.execute("SELECT 1 FROM web_memory_settings WHERE mode!='off'").fetchone():
                return {"error":"memory_disabled", "items":[]}
            try:
                rows, extra = select(self.store.db)
                dated = self.store.db.execute("SELECT 1 FROM memory_policy WHERE enabled=1 AND strategy='combined'").fetchone()
                items = []
                omitted = 0
                for row in rows:
                    item = dict(row)
                    key = {"source":item["source"], "role":item["role"], "session":item["session"]}
                    if search:
                        self.search_hits.append(key)
                    identity = item["source"], item["role"]
                    if key in self.sources and (identity not in self.excerpts or "start" in item):
                        continue
                    available = self.shared.remaining if self.shared else self.budget
                    if dated and item["role"] == "user":
                        enriched = {**item, **reading_hints(item["text"], item["time"])}
                        if len(json.dumps(enriched, ensure_ascii=False).encode("utf-8")) <= available:
                            item = enriched
                    parts = [item]
                    cost = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
                    if cost > available and identity == (focus, "user"):
                        parts = self._constraint_parts(item)
                        cost = sum(len(json.dumps(p, ensure_ascii=False).encode("utf-8")) for p in parts)
                    if cost > available:
                        omitted += 1
                        continue
                    if self.shared:
                        self.shared.remaining -= cost
                    else:
                        self.budget -= cost
                    items.extend(parts)
                    # Only a search excerpt can be expanded on a later read. Exact
                    # checkpoint ranges already used the largest available allowance.
                    if "start" in item:
                        self.excerpts.add(identity)
                    else:
                        self.excerpts.discard(identity)
                    if key not in self.sources:
                        self.sources.append(key)
                return {"items":items, "omitted_for_budget":omitted, **extra}
            except (ValueError, OverflowError) as exc:
                return {"error":"invalid_arguments", "message":str(exc), "items":[]}

    def search(self, query, session=None, since=None, until=None):
        def select(db):
            words = list(dict.fromkeys(query.lower().split()))
            combined = db.execute("SELECT 1 FROM memory_policy WHERE enabled=1 AND strategy='combined'").fetchone()
            encoder = configured_encoder() if combined else None
            if not words or len(query) > 256 or (encoder is None and len(words) > 8):
                raise ValueError("请提供一至八个关键词，共不超过 256 字符。")
            filters, args = authorized_messages(db, self.session, origin=session, since=since, until=until)
            if encoder is not None:
                rows = db.execute(f"""SELECT * FROM history_messages WHERE {filters}
                    ORDER BY time DESC,source DESC,role DESC""", args)
                return ranked_messages(query, rows, encoder, index=self.store.indexes.history,
                                       scope=self.session), {"retriever": "hybrid"}
            score = "+".join("(instr(lower(text),?)>0)" for _ in words)
            sql = f"""SELECT source,session,turn_id,role,time,text FROM (
                SELECT *,{score} AS score FROM history_messages WHERE {filters})
                WHERE score>0 ORDER BY score DESC,time DESC,source DESC LIMIT 10"""
            return db.execute(sql, (*words,*args)), {}
        return self._read(select, search=True)

    def _task_page(self, source):
        from evomind.context.checkpoint import checkpoint_options

        task = self.checkpoint
        key = f"task-{task['id']}-v{task['version']}"
        match = re.fullmatch(key + r"(?:@([0-9]{1,6}))?", source)
        if not match:
            return {"error":"source_unavailable", "items":[]}
        start = int(match[1] or 0)
        identity = task["id"], "notes", start
        if identity in self.excerpts:
            return {"items":[]}
        current = checkpoint_options(self.store, self.session, task_id=task["id"])
        if not current or current[0]["version"] != task["version"]:
            return {"error":"source_unavailable", "items":[]}
        text = json.dumps({k:task[k] for k in ("progress","blockers")}, ensure_ascii=False, separators=(",", ":"))
        available = self.shared.remaining if self.shared else self.budget
        end = min(len(text), start+1200)
        # Notes share the historical byte allowance. They never count as a verified user quote.
        while end > start:
            page = dict(kind="task", items=[], text=text[start:end], start=start,
                        next=f"{key}@{end}" if end<len(text) else None)
            cost = len(json.dumps(page,ensure_ascii=False).encode())
            if cost <= available:
                if self.shared:
                    self.shared.remaining -= cost
                else:
                    self.budget -= cost
                self.excerpts.add(identity)
                return page
            end = start + (end-start)//2
        return {"items":[], "omitted_for_budget":1}

    def neighbors(self, source):
        if self.checkpoint and isinstance(source, str) and source.startswith("task-"):
            return self._task_page(source)
        focus = self.checkpoint["source"] if self.checkpoint else None
        def select(db):
            anchor = number(source)
            ref = db.execute(f"SELECT session FROM history_messages WHERE source=? AND session IN ({PEERS})", (anchor,self.session)).fetchone()
            if not ref:
                return [], {"error":"source_unavailable"}
            rows = db.execute("""WITH ids AS (SELECT DISTINCT source FROM history_messages WHERE session=?)
                SELECT * FROM history_messages WHERE source IN (
                  SELECT MAX(source) FROM ids WHERE source<? UNION SELECT ? UNION
                  SELECT MIN(source) FROM ids WHERE source>?) ORDER BY source,role DESC""",
                              (ref[0],anchor,anchor,anchor))
            # Spend the shared allowance on the anchor before either neighboring turn.
            rows = sorted(rows, key=lambda r: (r["source"] != anchor, r["role"] != "user"))
            return rows, {}
        return self._read(select, focus=focus)

    def page(self, session, cursor=None):
        def select(db):
            ids = [r[0] for r in db.execute(f"""SELECT DISTINCT source FROM history_messages
                WHERE session=? AND session IN ({PEERS}) AND source>? ORDER BY source LIMIT 4""", (session,self.session,number(cursor)))]
            if not ids:
                return [], {"next_cursor":None}
            end = ids[min(2,len(ids)-1)]
            rows = db.execute("""SELECT * FROM history_messages WHERE session=? AND source BETWEEN ? AND ?
                ORDER BY source,role DESC""", (session,ids[0],end))
            return rows, {"next_cursor":str(end) if len(ids)>3 else None}
        return self._read(select)
