"""跨会话共用的 DeepSeek 预算。每次请求先预留，再用回执结算。"""

import json
from decimal import Decimal, InvalidOperation
from time import monotonic

from evomind.memory.signal import INSTRUCTION as SIGNAL_INSTRUCTION, SignalStream
from .deepseek_transport import MODEL, peak_cost, post_chat
from evomind.core.models import ModelBudgetError, ModelProtocolError, ModelTransportError


NANO_USD = 1_000_000_000
MAX_OUTPUT = 512
REQUEST_TABLE = """CREATE TABLE IF NOT EXISTS model_requests
    (id INTEGER PRIMARY KEY, session TEXT NOT NULL, turn_id TEXT, phase TEXT NOT NULL,
     reserved_nusd INTEGER NOT NULL, estimated_nusd INTEGER, status TEXT NOT NULL, model TEXT,
     prompt_tokens INTEGER, completion_tokens INTEGER, request_json TEXT NOT NULL, elapsed_ms INTEGER,
     job_id INTEGER REFERENCES research_jobs(id), CHECK((turn_id IS NULL) != (job_id IS NULL)),
     FOREIGN KEY(session,turn_id) REFERENCES turns(session,turn_id))"""


def migrate_request_owners(db):
    fields = [r["name"] for r in db.execute("PRAGMA table_info(model_requests)")]
    if fields and "job_id" not in fields:
        db.execute("ALTER TABLE model_requests RENAME TO prior_model_requests")
        db.execute(REQUEST_TABLE)
        db.execute("""INSERT INTO model_requests(id,session,turn_id,phase,reserved_nusd,estimated_nusd,status,
            model,prompt_tokens,completion_tokens,request_json,elapsed_ms)
            SELECT id,session,turn_id,phase,reserved_nusd,estimated_nusd,status,
            model,prompt_tokens,completion_tokens,request_json,elapsed_ms FROM prior_model_requests""")
        db.execute("DROP TABLE prior_model_requests")


def budget_summary(store):
    db = store.db
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_budget'").fetchone():
        return {"configured": False}
    cap = dict(db.execute("SELECT * FROM chat_budget WHERE id=1").fetchone())
    count, used = db.execute("""SELECT COUNT(*), COALESCE(SUM(COALESCE(estimated_nusd,reserved_nusd)),0)
        FROM model_requests WHERE phase NOT IN ('web_answer','web_extraction')""").fetchone()
    return {"configured": True, "cap_usd": str(Decimal(cap["cap_nusd"]) / NANO_USD),
            "accounted_usd": str(Decimal(used) / NANO_USD), "max_requests": cap["max_requests"],
            "remaining_requests": max(0, cap["max_requests"] - count)}


def budget_status(store):
    summary = budget_summary(store)
    if store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_requests'").fetchone():
        summary["requests"] = [dict(r) for r in store.db.execute("""SELECT id,session,turn_id,job_id,phase,
            reserved_nusd,estimated_nusd,status,model,prompt_tokens,completion_tokens,elapsed_ms
            FROM model_requests ORDER BY id""")]
    return summary


def redact_media(request):
    from evomind.tools.files import redact_arguments
    messages = []
    for message in request.get("messages", []):
        content = message.get("content")
        if isinstance(content, list):
            content = [({"type":"image_url", "image_url":{"url":"[本机媒体数据已省略]"}}
                        if part.get("type") == "image_url" else part) for part in content]
        logged = {**message, "content":content} if "content" in message else dict(message)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function", {})
                try:
                    args = json.loads(function.get("arguments", "{}"))
                    masked = json.dumps(redact_arguments(args),ensure_ascii=False) if isinstance(args,dict) else "{}"
                except (TypeError,ValueError):
                    masked = "{}"
                calls.append({**call,"function":{**function,"arguments":masked}})
            logged["tool_calls"] = calls
        messages.append(logged)
    return {**request,"messages":messages} if "messages" in request else request


class DeepSeekClient:
    def __init__(self, store, key, budget_usd=None, max_requests=None, *, post=None, max_output=MAX_OUTPUT):
        if not key:
            raise ValueError("真实聊天需要配置 DEEPSEEK_API_KEY")
        self.db, self.key, self.post = store.db, key, post or post_chat
        if type(max_output) is not int or not 0 < max_output <= 8192:
            raise ValueError("每次输出上限须在 1 至 8192 Token 之间。")
        self.max_output = max_output
        # Uncapped records exist only for injected offline fixtures and legacy ledgers.
        self.interactive = budget_usd is None and max_requests is None
        if self.interactive:
            if post is None or post is post_chat:
                raise ValueError("联网请求需要显式美元预算与次数上限。")
            with self.db:
                self.db.execute(REQUEST_TABLE)
            return
        try:
            usd = Decimal(str(budget_usd))
        except InvalidOperation:
            raise ValueError("美元预算需要正十进制数") from None
        if not usd.is_finite() or not 0 < usd < Decimal(2**63) / NANO_USD:
            raise ValueError("美元预算超出可记录范围")
        cap = int(usd * NANO_USD)
        if cap <= 0 or type(max_requests) is not int or not 0 < max_requests < 2**63:
            raise ValueError("预算及请求次数须为正数")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("""CREATE TABLE IF NOT EXISTS chat_budget
                (id INTEGER PRIMARY KEY CHECK(id=1), cap_nusd INTEGER NOT NULL, max_requests INTEGER NOT NULL)""")
            self.db.execute(REQUEST_TABLE)
            self.db.execute("INSERT OR IGNORE INTO chat_budget VALUES (1,?,?)", (cap, max_requests))
            existing = self.db.execute("SELECT cap_nusd,max_requests FROM chat_budget WHERE id=1").fetchone()
            if tuple(existing) != (cap, max_requests):
                raise ValueError("本库已有共享预算；重启时需沿用同一美元额度和次数")

    def prepare(self, payload, *, stream=False):
        request = {**payload, "model": MODEL, "thinking": {"type": "disabled"}, "max_tokens": self.max_output, "stream": False}
        if self.interactive:
            request.pop("max_tokens")
        if stream and "response_format" not in payload:
            request.update(stream=True, stream_options={"include_usage": True})
        return request

    def complete(self, payload, *, session, turn_id, on_token=None):
        request = self.prepare(payload, stream=on_token is not None)
        stream = request["stream"]
        body = json.dumps(request, ensure_ascii=False, separators=(",",":")).encode("utf-8")
        logged = json.dumps(redact_media(request), ensure_ascii=False)
        from evomind.context.budget import estimate_input_tokens
        estimated_input = estimate_input_tokens(request)
        reserve = int(peak_cost(estimated_input + 2048, self.max_output) * NANO_USD)
        phase = getattr(payload,"phase","extraction" if "response_format" in payload else "answer")
        if phase not in ("answer","extraction","summary","skill_learning","skill_validation"):
            raise ModelProtocolError("未知模型调用阶段。")
        if self.interactive:
            phase = "web_" + phase
            reserve = 0
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not self.interactive:
                cap, limit = self.db.execute("SELECT cap_nusd,max_requests FROM chat_budget").fetchone()
                count, used, unresolved = self.db.execute("""SELECT COUNT(*), COALESCE(SUM(estimated_nusd),0),
                    COUNT(CASE WHEN status!='settled' THEN 1 END) FROM model_requests
                        WHERE phase NOT IN ('web_answer','web_extraction')""").fetchone()
                if unresolved:
                    raise ModelBudgetError("预算账本有在途或待核对的供应商回执，已在发送前停止")
                if count >= limit or used + reserve > cap:
                    raise ModelBudgetError("本库共享的请求次数或美元预算不足，已在发送前停止")
            receipt = self.db.execute("""INSERT INTO model_requests(session,turn_id,phase,reserved_nusd,status,request_json)
                VALUES (?,?,?,?,'reserved',?)""", (session, turn_id, phase, reserve, logged)).lastrowid
        start = monotonic()
        try:
            if stream:
                first = (request.get("messages") or [{}])[0]
                filtered = first.get("role") == "system" and SIGNAL_INSTRUCTION in first.get("content", "")
                output = SignalStream(on_token) if filtered else on_token
                reply = self.post(self.key, body, on_token=output)
                if filtered:
                    output.finish()
            else:
                reply = self.post(self.key, body)
        except ModelProtocolError as exc:
            if self.interactive:
                raise ModelTransportError(str(exc)) from exc
            raise ModelTransportError(f"{exc} 已保留本次预留额度") from exc
        except Exception as exc:
            # 可能已计费，保留预留；不自动重发或释放。
            raise ModelTransportError(f"DeepSeek 请求未取得可结算回执（{type(exc).__name__}），请核对预算账本") from exc
        usage = reply.get("usage") if isinstance(reply, dict) else None
        if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or not 0 <= usage[k] <= 2**31
                                               for k in ("prompt_tokens", "completion_tokens")):
            if self.interactive:
                raise ModelTransportError("供应商用量回执缺失或无效，请检查本次请求记录")
            raise ModelBudgetError("DeepSeek 用量回执缺失或无效，已保留预留额度")
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        estimate = int(peak_cost(prompt, completion) * NANO_USD)
        status = "settled" if self.interactive or (estimate <= reserve and completion <= self.max_output) else "over_reservation"
        with self.db:
            self.db.execute("""UPDATE model_requests SET estimated_nusd=?,status=?,model=?,prompt_tokens=?,
                completion_tokens=?,elapsed_ms=? WHERE id=?""", (estimate, status, str(reply.get("model", MODEL)),
                prompt, completion, round(1000 * (monotonic() - start)), receipt))
        if status != "settled":
            raise ModelBudgetError("供应商用量超出本地预留，已停止后续请求")
        return reply
