"""Private, resumable DeepSeek ledger for the three LongMemEval stages."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from time import monotonic

from evomind.core.models import ModelBudgetError, ModelProtocolError
from evomind.llm.deepseek_transport import MODEL, peak_cost, post_chat

NANO = 1_000_000_000
LIMITS = {"extract": 4096, "answer": 768, "judge": 10}


def _charge(prompt, completion):
    return int(peak_cost(prompt, completion) * NANO)


def estimate_nusd(when, prompt, hits, completion):
    # Weekday public holidays are conservatively treated as ordinary weekdays.
    peak = when.weekday() < 5 and when.hour in (1, 2, 3, 6, 7, 8, 9)
    return ((prompt - hits) * 150 + hits * 3 + completion * 600) * (2 if peak else 1)


class Ledger:
    """One persistent budget across workers and restarts. No secrets in receipts."""

    def __init__(self, path, key, manifest, *, cap_nusd, max_requests, post=post_chat, extend=False):
        self.path, self.key, self.post = path, key, post
        if (not key or type(cap_nusd) is not int or type(max_requests) is not int
                or not 0 < cap_nusd < 2**63 or not 0 < max_requests < 2**63):
            raise ValueError("需要明确的 DeepSeek 密钥、费用和次数上限。")
        self.cap, self.limit = cap_nusd, max_requests
        self.ids = frozenset(manifest.get("ids", ()))
        config = json.dumps([manifest, MODEL, LIMITS, self.cap, self.limit], sort_keys=True)
        with self.connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO config VALUES (1,?)", (config,))
            previous = db.execute("SELECT data FROM config").fetchone()[0]
            if previous != config:
                old = json.loads(previous)
                if not extend or old[:3] != json.loads(config)[:3] or old[3] > self.cap or old[4] > self.limit:
                    raise ValueError("已有账本的题目、版本或预算不同，拒绝混跑。")
                db.execute("UPDATE config SET data=? WHERE id=1", (config,))
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, qid TEXT, phase TEXT, ordinal INTEGER, digest TEXT, started TEXT,
                reserved INTEGER, charged INTEGER, estimate INTEGER, status TEXT, elapsed REAL, response TEXT,
                request_json TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS by_request ON calls(qid,phase,ordinal)")
            db.execute("CREATE INDEX IF NOT EXISTS by_charge ON calls(status,charged)")
            db.execute("""CREATE TABLE IF NOT EXISTS results(
                qid TEXT PRIMARY KEY, data TEXT NOT NULL, digest TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS runs(
                started TEXT PRIMARY KEY, split TEXT, seconds REAL, completed INTEGER, reused INTEGER,
                cap_nusd INTEGER, max_requests INTEGER)""")
            if db.execute("SELECT 1 FROM calls WHERE status IN ('pending','blocked')").fetchone():
                raise ModelBudgetError("有未核清的请求回执，保留费用并停止。")

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=20)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            yield db

    def request(self, qid, phase, messages, ordinal=0):
        if self.ids and qid not in self.ids:
            raise ValueError("题号不在本轮清单内。")
        limit = LIMITS[phase]
        payload = dict(model=MODEL, messages=messages, temperature=0, max_tokens=limit,
                       thinking={"type": "disabled"}, stream=False)
        if phase == "extract":
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(body).hexdigest()
        # UTF-8 byte count plus protocol overhead, peak uncached input and full output.
        reserved = _charge(len(body) + 2048, limit)
        while True:
            when = datetime.now(UTC)
            with self.connection() as db:
                prior = db.execute("""SELECT * FROM calls WHERE qid=? AND phase=? AND ordinal=?
                    ORDER BY id DESC""", (qid, phase, ordinal)).fetchall()
                if prior:
                    last = prior[0]
                    if last["digest"] != digest:
                        raise ValueError("同一题目的请求发生变化，拒绝复用或重发。")
                    if last["status"] == "ok":
                        return json.loads(last["response"])
                    if last["status"] != "transport" or len(prior) >= 2:
                        raise ModelBudgetError("请求未完成或已达重试上限。")
                count, used, blocked = db.execute("""SELECT COUNT(*), COALESCE(SUM(charged),0),
                    COUNT(CASE WHEN status='blocked' THEN 1 END) FROM calls""").fetchone()
                if blocked or count >= self.limit or used + reserved > self.cap:
                    raise ModelBudgetError("已在发送前停止，检查共享费用、次数与异常回执。")
                receipt = db.execute("""INSERT INTO calls
                    (qid,phase,ordinal,digest,started,reserved,charged,status,request_json)
                    VALUES (?,?,?,?,?,?,?,'pending',?)""",
                    (qid, phase, ordinal, digest, when.isoformat(), reserved, reserved, body.decode())).lastrowid
            start = monotonic()
            try:
                reply = self.post(self.key, body)
            except Exception as exc:
                retry = not prior and isinstance(exc, (TimeoutError, ConnectionError))
                with self.connection() as db:
                    db.execute("UPDATE calls SET elapsed=?,status=? WHERE id=?",
                               (monotonic() - start, "transport" if retry else "blocked", receipt))
                if retry:
                    continue  # The original reservation is never refunded.
                if isinstance(exc, ModelProtocolError):
                    raise
                raise ModelProtocolError(f"未取得回执，已保留预扣金额 ({type(exc).__name__})。") from exc
            elapsed = monotonic() - start
            usage = reply.get("usage") if isinstance(reply, dict) else None
            if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or not 0 <= usage[k] <= 2**31
                                                  for k in ("prompt_tokens", "completion_tokens")):
                with self.connection() as db:
                    db.execute("UPDATE calls SET status='blocked', elapsed=? WHERE id=?", (elapsed, receipt))
                raise ModelBudgetError("缺少有效的用量回执，已停止并保留预扣金额。")
            prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
            hits = usage.get("prompt_cache_hit_tokens", 0)
            if type(hits) is not int or not 0 <= hits <= prompt:
                hits = 0
            charge = _charge(prompt, output)
            status = "ok" if charge <= reserved and output <= limit and prompt > 0 else "blocked"
            with self.connection() as db:
                db.execute("""UPDATE calls SET charged=?,estimate=?,status=?,elapsed=?,response=? WHERE id=?""",
                           (charge if status == "ok" else max(charge, reserved),
                            estimate_nusd(when, prompt, hits, output), status, elapsed,
                            json.dumps(reply, ensure_ascii=False), receipt))
            if status != "ok":
                raise ModelBudgetError("回执异常，停止后续请求。")
            return reply

    def usage(self):
        with self.connection() as db:
            return tuple(db.execute("SELECT COUNT(*), COALESCE(SUM(charged),0) FROM calls").fetchone())

    def save(self, result):
        data = json.dumps(result, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(data.encode()).hexdigest()
        qid = result["question_id"]
        with self.connection() as db:
            phases = {r[0] for r in db.execute("SELECT phase FROM calls WHERE qid=? AND status='ok'", (qid,))}
            if not {"answer", "judge"} <= phases or type(result["correct"]) is not bool:
                raise ValueError("未完成回答与判分，不能保存为有效成绩。")
            db.execute("INSERT INTO results VALUES (?,?,?)", (qid, data, digest))

    def completed(self, ids):
        cached = {}
        with self.connection() as db:
            for qid, data, digest in db.execute("SELECT qid,data,digest FROM results"):
                if qid not in ids:
                    continue
                if hashlib.sha256(data.encode()).hexdigest() != digest:
                    raise ValueError("已完成题目的回执不一致，停止复用。")
                cached[qid] = json.loads(data)
                if cached[qid]["question_id"] != qid:
                    raise ValueError("回执题号与清单不一致。")
        return cached

    def finish(self, started, split, seconds, completed, reused):
        with self.connection() as db:
            db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                       (started, split, seconds, completed, reused, self.cap, self.limit))
            return db.execute("SELECT SUM(seconds) FROM runs WHERE completed>0 OR reused=0").fetchone()[0] or 0

    def receipts(self):
        with self.connection() as db:
            rows = db.execute("""SELECT id,qid,phase,ordinal,digest,started,reserved,charged,
                estimate,status,elapsed,response FROM calls ORDER BY id""").fetchall()
        result = []
        for row in rows:
            data = dict(row)
            response = json.loads(data.pop("response") or "{}")
            data.update(model=response.get("model"), usage=response.get("usage"), request_id=response.get("id"))
            result.append(data)
        return result
