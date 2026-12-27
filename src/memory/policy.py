"""工作区可选的按需记忆策略。后台概要仅保存指向已确认版本的引用。"""

import json
import re
from collections import Counter
from functools import wraps
from math import log1p

from evomind.storage.values import cutoff, normalized
from evomind.core.retrieval import rank_text
from evomind.core.semantic import configured_encoder
from evomind.tools.spec import ToolSpec
from .evidence import resolve_evidence
from .notes import SOURCE_AVAILABLE, note, scope_for
from .timeline import reading_hints


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS memory_policy (
        id INTEGER PRIMARY KEY CHECK(id=1), strategy TEXT NOT NULL, enabled INTEGER NOT NULL,
        dirty INTEGER NOT NULL, profile TEXT NOT NULL, built_at TEXT)""")
    db.execute("INSERT OR IGNORE INTO memory_policy VALUES (1,'baseline',0,0,'[]',NULL)")
    for operation, row in (("INSERT", "NEW"), ("DELETE", "OLD")):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS memory_policy_{operation.lower()}
            AFTER {operation} ON events WHEN {row}.kind='memory' BEGIN
            UPDATE memory_policy SET dirty=1, profile='[]', built_at=NULL WHERE enabled=1;
            END""")


def policy_state(store):
    row = store.db.execute("SELECT * FROM memory_policy WHERE id=1").fetchone()
    return dict(strategy=row["strategy"], enabled=bool(row["enabled"]), pending=bool(row["dirty"]),
                versions=json.loads(row["profile"]), built_at=row["built_at"])


STRATEGIES = ("simple", "baseline", "adaptive", "adaptive-exact", "combined")


def configure(store, mode, strategy):
    if strategy not in STRATEGIES:
        raise ValueError("未知的记忆策略。")
    enabled = int(mode != "off" and strategy in ("adaptive", "adaptive-exact", "combined"))
    if not enabled:
        store.db.execute("DELETE FROM memory_links")
    store.db.execute("""UPDATE memory_policy SET strategy=?,enabled=?,dirty=?,profile='[]',built_at=NULL
        WHERE id=1 AND (strategy!=? OR enabled!=?)""", (strategy, enabled, enabled, strategy, enabled))


def core_rows(store, scope=None):
    counts = Counter()
    result = []
    for row in store.current(scope=scope, agent_use=True):
        kind = row["memory_type"]
        if counts[kind] < 2:
            result.append(row)
            counts[kind] += 1
    return result


def consolidate(store):
    if not store.db.execute("SELECT 1 FROM memory_policy WHERE enabled=1 AND dirty=1").fetchone():
        return False
    with store.write_transaction():
        # 多个 Worker 可以轮询，只有在写事务里仍有待处理事件时才重建。
        if not store.db.execute("SELECT 1 FROM memory_policy WHERE enabled=1 AND dirty=1").fetchone():
            return False
        ids = [r["id"] for r in core_rows(store)]
        store.db.execute("DELETE FROM memory_links")
        # 仅提示跨会话、同类型、逐字同值的不同主题。不改写任何确认记录。
        eligible = json.dumps([r["id"] for r in store.current(agent_use=True)])
        store.db.execute("""WITH latest AS (SELECT e.*,i.scope FROM events e JOIN memory_identity i ON i.version=e.id
            WHERE e.id IN (SELECT value FROM json_each(?))),
            groups AS (SELECT scope,memory_type,value,MIN(id) AS anchor FROM latest
                GROUP BY scope,memory_type,value HAVING COUNT(DISTINCT session)>1 ORDER BY MAX(id) DESC LIMIT 8),
            members AS (SELECT l.id,g.anchor,row_number() OVER (PARTITION BY g.anchor ORDER BY l.id) AS n
                FROM latest l JOIN groups g ON l.scope=g.scope AND l.memory_type=g.memory_type AND l.value=g.value)
            INSERT INTO memory_links(version,anchor) SELECT id,anchor FROM members WHERE n<=4""", (eligible,))
        store.db.execute("UPDATE memory_policy SET dirty=0,profile=?,built_at=? WHERE id=1",
                         (json.dumps(ids), store._timestamp()))
    return True


def related_versions(store):
    rows = store.db.execute("""SELECT anchor,version FROM memory_links
        WHERE EXISTS (SELECT 1 FROM memory_policy WHERE enabled=1 AND dirty=0) ORDER BY anchor,version""")
    groups = {}
    active = {row["id"] for row in store.current(agent_use=True)}
    for anchor, version in rows:
        if anchor in active and version in active:
            groups.setdefault(anchor, []).append(version)
    return [group for group in groups.values() if len(group) > 1]


def terms(text):
    tokens = set()
    for word in re.findall(r"[\u3400-\u9fff]+|[^\W_]+", normalized(text)):
        if all("\u3400" <= ch <= "\u9fff" for ch in word) and len(word) > 1:
            tokens.update(word[i:i + 2] for i in range(len(word) - 1))
        else:
            tokens.add(word)
    return tokens


def precompute(store, stopped=None):
    """Warm the most recent workspace's unconditional rows outside the organizer transaction."""
    index = store.indexes.memory
    state = policy_state(store)
    if not state["enabled"] or state["strategy"] != "combined":
        return
    latest = store.db.execute("""SELECT e.session FROM memory_identity i JOIN events e ON e.id=i.version
        WHERE i.enabled=1 AND i.condition='' ORDER BY i.version DESC LIMIT 1""").fetchone()
    if not latest:
        return
    rows = store.current(agent_use=True, scope=latest["session"])
    if not rows:
        return

    def cancelled():
        return index is not store.indexes.memory or (stopped is not None and stopped.is_set())

    encoder = configured_encoder()
    if not cancelled():
        index.prepare({r["id"]: (r["subject"], r["value"]) for r in rows}, scope=rows[0]["scope"],
                      encoder=encoder, sparse=encoder is None, cancelled=cancelled)


def search_current(store, query, *, exact=False, idf=False, scope=None, method="keyword", vectors=None, encoder=None):
    original = query
    query = normalized(query)
    parts = terms(query)
    if not parts:
        return []
    if exact:
        matches = store.current(subjects=(query,), agent_use=True, scope=scope)
        if matches:
            return matches
    if method != "keyword":
        index = store.indexes.memory
        allowed = {r["id"]:r for r in store.current(agent_use=True, scope=scope, include_conditions=True)
                   if not r["condition"] or r["condition"] in query}
        docs = ((k,r["subject"],r["value"]) for k,r in allowed.items())
        group = next(iter(allowed.values()))["scope"] if scope is not None and allowed else None
        order = rank_text(original, docs, method=method, vectors=vectors, encoder=encoder, index=index, scope=group)
        return [allowed[k] for k in order]
    documents = [(row, terms(row["subject"]), terms(row["value"]))
                 for row in store.current(agent_use=True, scope=scope, include_conditions=True)
                 if not row["condition"] or row["condition"] in query]
    weights = dict.fromkeys(parts, 1)
    if idf:
        frequencies = Counter(t for _, topic, value in documents for t in parts & (topic | value))
        weights = {t: log1p((len(documents) - df + 0.5) / (df + 0.5)) for t, df in frequencies.items()}
    scored = []
    for row, topic_terms, value_terms in documents:
        topic_weight = sum(weights[t] for t in sorted(parts & topic_terms))
        value_weight = sum(weights[t] for t in sorted(parts & value_terms))
        score = 3 * topic_weight + value_weight + 5 * (row["subject"] in query)
        if score:
            scored.append((score, row["id"], row))
    return [row for _, _, row in sorted(scored, reverse=True)[:6]]


class MemoryReader:
    """一个回合的读取权限和共享字节额度。每条回执可追溯到实际返回的版本。"""

    def __init__(self, store, session, budget, *, exact=False, history_access=False):
        self.store = store
        self.session = session
        self.remaining = budget
        self.exact = exact
        self.history_access = history_access
        self.sources = []

    def registry(self):
        return {
            "memory_search": ToolSpec("query", self.authorized(self.search), "按词或主题查当前已确认记忆。"),
            "memory_profile": ToolSpec("scope", self.authorized(self.profile), "查近期计划、偏好、事实。", ("recent",)),
            "memory_history": ToolSpec("topic", self.authorized(self.history),
                                       "查主题变化和原因。at 为带时区的时点，condition 传原条件。", optional=("at", "condition")),
            "memory_quote": ToolSpec("version", self.authorized(self.quote), "按版本号核对本会话已确认记忆的原话。"),
        }

    def authorized(self, read):
        @wraps(read)
        def checked(**kwargs):
            with self.store.db:
                self.store.db.execute("BEGIN")
                if not policy_state(self.store)["enabled"]:
                    return {"error": "memory_disabled", "message": "当前记忆读取授权已关闭。"}
                return read(**kwargs)
        return checked

    def pack(self, items):
        returned = []
        omitted = 0
        for item in items:
            cost = len(json.dumps(item, ensure_ascii=False).encode("utf8"))
            if cost > self.remaining and ("dates" in item or "changes" in item):
                item = {k: v for k, v in item.items() if k not in ("dates", "changes")}
                cost = len(json.dumps(item, ensure_ascii=False).encode("utf8"))
            if cost > self.remaining:
                omitted += 1
                continue
            self.remaining -= cost
            returned.append(item)
            self.sources.append({"id": item["id"]})
        return {"items": returned, "omitted_for_budget": omitted}

    @staticmethod
    def entry(row, *, dated=False):
        entry = dict(id=row["id"], topic=row["subject"], value=row["value"], type=row["memory_type"])
        if row["condition"]:
            entry["condition"] = row["condition"]
        trace = json.loads(row["trace"] or "{}")
        deadline = trace.get("valid_until")
        if dated:
            entry.update(time=row["time"], **reading_hints(row["value"], row["time"]))
            if trace.get("transition"):
                entry["transition"] = trace["transition"]["kind"]
        if deadline:
            entry["valid_until"] = deadline
        return entry

    def search(self, query):
        method = "hybrid" if policy_state(self.store)["strategy"] == "combined" else "keyword"
        encoder = configured_encoder() if method == "hybrid" else None
        rows = search_current(self.store, query[:256], exact=self.exact, scope=self.session,
                              method=method, encoder=encoder)
        result = self.pack(self.entry(r, dated=method == "hybrid") for r in rows)
        if method != "keyword":
            result["retriever"] = method
        return result

    def profile(self, scope):
        return self.pack(self.entry(r) for r in core_rows(self.store, self.session))

    def history(self, topic, at=None, condition=""):
        topic, condition = normalized(topic), normalized(condition)
        now = self.store._timestamp()
        try:
            when = min(cutoff(at), now) if at is not None else None
        except (ValueError, OverflowError):
            return {"error": "invalid_arguments", "message": "at 需要带时区的 ISO 时间。"}
        current = {r["id"] for r in self.store.current(subjects=(topic,), scope=self.session, agent_use=True,
                                                      include_conditions=bool(condition)) if r["condition"] == condition}
        if not current:
            return self.pack([])
        scope = scope_for(self.store, self.session)
        # Select the version at that instant before applying today's permissions. Never
        # substitute an older version for a hidden, corrected or expired one.
        version = None
        if when:
            version = self.store.db.execute("""SELECT MAX(e.id) FROM events e
                JOIN memory_identity i ON i.version=e.id
                WHERE i.scope=? AND e.subject=? AND i.condition=? AND e.time<=?""",
                (scope, topic, condition, when)).fetchone()[0]
            if version is None:
                return self.pack([])
        rows = self.store.db.execute(f"""SELECT e.*,i.scope,i.condition FROM events e
            JOIN memory_identity i ON i.version=e.id
            WHERE i.scope=? AND e.subject=? AND i.condition=? AND i.enabled=1 AND {SOURCE_AVAILABLE}
              AND e.time<=? AND (? IS NULL OR e.id=?)
              AND COALESCE(json_extract(e.trace,'$.valid_until')>?,1)
              AND NOT EXISTS (SELECT 1 FROM events newer WHERE newer.kind='memory'
                  AND json_extract(newer.trace,'$.previous')=e.id AND
                  (json_extract(newer.trace,'$.manual')=1 OR json_extract(newer.trace,'$.correction')=1))
            ORDER BY e.id DESC LIMIT 6""", (scope, topic, condition, now, version, version, now))
        versions = {r["id"]: r for r in rows}
        result = self.pack(dict(self.entry(r, dated=True), current=r["id"] in current) for r in versions.values())
        # Only spend spare bytes after the original version list fits. Links must not
        # reveal identifiers of omitted or invalidated records.
        visible = {item["id"] for item in result["items"]}
        for item in result["items"]:
            row = versions[item["id"]]
            trace = json.loads(row["trace"] or "{}")
            reason = trace.get("transition", {}).get("reason")
            if isinstance(reason, str) and reason and (row["session"] == self.session or self.history_access):
                ref = note(row)["evidence"]
                source = resolve_evidence(self.store, self.session, ref) if ref else None
                if source and reason in source["text"]:
                    self._detail(item, "reason", reason)
            if item.get("transition") == "changed" and trace.get("previous") in visible:
                self._detail(item, "previous", trace["previous"])
        return result

    def _detail(self, item, key, value):
        # Default JSON separators: the inserted ", " costs exactly the two braces.
        cost = len(json.dumps({key: value}, ensure_ascii=False).encode("utf8"))
        if cost <= self.remaining:
            item[key] = value
            self.remaining -= cost

    def quote(self, version):
        if not re.fullmatch(r"[0-9]{1,18}", version):
            return {"error": "invalid_arguments", "message": "请传入已查到的记忆版本号。"}
        row = resolve_evidence(self.store, self.session, {"kind": "memory", "version": int(version)})
        ref = row and row["evidence"]
        source = resolve_evidence(self.store, self.session, ref) if ref and ref["session"] == self.session else None
        if not source:
            return {"error": "source_unavailable", "message": "当前会话没有该版本可读取的原话。"}
        return self.pack([dict(id=row["id"], quote=source["text"])])
