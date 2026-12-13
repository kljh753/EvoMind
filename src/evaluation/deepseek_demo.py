"""一次 E17 真实联调，从项目根目录运行 python -m evomind.evaluation.deepseek_demo。"""

import http.client
import json
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from time import monotonic
from uuid import uuid4

from evomind.llm.chat_adapter import ChatAdapter
from evomind.llm.deepseek_transport import MODEL, load_key, peak_cost, post_chat
from evomind.core.models import ModelProtocolError
from evomind.core.runtime import run
from evomind.tools.catalog import query_registry


QUESTION = "项目 E17 关联论文的第一作者是谁？请根据工具查询结果回答。"
MAX_REQUESTS = 3
MAX_OUTPUT = 256
BUDGET = Decimal("0.01")


class DemoClient:
    def __init__(self, key: str):
        self.key = key
        self.rounds: list[dict] = []
        self.usage_cost = Decimal(0)

    def complete(self, payload: dict) -> dict:
        if len(self.rounds) >= MAX_REQUESTS:
            raise ModelProtocolError("已达到三次模型请求上限。")
        request = {
            "model": MODEL, "thinking": {"type": "disabled"}, "max_tokens": MAX_OUTPUT,
            "stream": False, "messages": payload["messages"], "tools": payload["tools"],
        }
        body = json.dumps(request, ensure_ascii=False).encode("utf-8")
        # 固定短文本样例：每个 UTF-8 字节预留一个输入 token，另留模板开销。
        reserved = peak_cost(len(body) + 2048, MAX_OUTPUT)
        if self.usage_cost + reserved > BUDGET:
            raise ModelProtocolError("按峰时价格预留本轮费用后会超出 US$0.01，已在发送前停止。")

        record = {"round": len(self.rounds) + 1, "time_utc": datetime.now(UTC).isoformat()}
        self.rounds.append(record)
        start = monotonic()
        try:
            reply = post_chat(self.key, body)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise ModelProtocolError(f"模型请求未收到有效回执（{type(exc).__name__}），已停止。") from exc
        finally:
            record["seconds"] = round(monotonic() - start, 3)
        if not isinstance(reply, dict):
            raise ModelProtocolError("DeepSeek 响应格式异常，已停止。")
        usage = reply.get("usage")
        record.update(model=reply.get("model"), fingerprint=reply.get("system_fingerprint"), usage=usage)
        if not isinstance(usage, dict) or any(
            type(usage.get(field)) is not int or usage[field] < 0
            for field in ("prompt_tokens", "completion_tokens")
        ):
            raise ModelProtocolError("缺少有效的 Token 用量回执，已停止后续请求。")
        cost = peak_cost(usage["prompt_tokens"], usage["completion_tokens"])
        self.usage_cost += cost
        record["estimated_peak_usd"] = str(cost)
        return reply


def main() -> int:
    key = load_key()
    if not key:
        print("待配置 DEEPSEEK_API_KEY。请设置环境变量，或填写项目根目录 .env。")
        return 2
    client = DemoClient(key)
    directory = Path("private")
    directory.mkdir(exist_ok=True)
    registry = query_registry()
    result = run(QUESTION, ChatAdapter(client.complete, registry=registry), max_tool_calls=2, registry=registry)
    calls = [(exchange.call.request.name, exchange.call.request.arguments) for exchange in result.history]
    passed = (
        result.stop_reason == "final_answer"
        and calls == [("get_project", {"project_id": "E17"}), ("get_paper", {"paper_id": "P19"})]
        and result.history[0].reply.result == {"paper_id": "P19"}
        and result.history[1].reply.result == {"first_author": "林悦"}
        and "林悦" in result.text
    )
    report = {
        "question": QUESTION, "requested_model": MODEL, "thinking": "disabled",
        "max_requests": MAX_REQUESTS, "max_tokens_per_reply": MAX_OUTPUT, "budget_usd": str(BUDGET),
        "rounds": client.rounds, "estimated_peak_usd_for_received_usage": str(client.usage_cost),
        "passed": passed, "run": asdict(result),
    }
    path = directory / f"deepseek-{uuid4().hex}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result.text)
    print(f"验收通过：{passed}。已记录 {len(client.rounds)} 次请求，轨迹文件 {path}。")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
