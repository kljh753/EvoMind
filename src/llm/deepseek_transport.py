"""DeepSeek Chat Completions HTTPS transport and peak-price estimate."""

import http.client
import json
import os
from decimal import Decimal
from pathlib import Path

from evomind.core.models import ModelProtocolError


MODEL = "deepseek-flash"


def peak_cost(prompt_tokens: int, completion_tokens: int) -> Decimal:
    """美元估算，按峰时、输入全未命中计算。"""
    return (prompt_tokens * Decimal("0.30") + completion_tokens * Decimal("1.20")) / 1_000_000


def load_key() -> str:
    value = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if value:
        return value
    path = Path(".env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "DEEPSEEK_API_KEY":
                return value.strip().strip("\"'")
    return ""


def collect_stream(response, on_token):
    text, calls = [], {}
    reason = usage = model = None
    done = False
    for line in response:
        line = line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        chunk = json.loads(data)
        model = chunk.get("model") or model
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            reason = choice.get("finish_reason") or reason
            if delta.get("content"):
                text.append(delta["content"])
                on_token(delta["content"])
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part["index"], {"id":"", "type":"function", "function":{"name":"","arguments":""}})
                call["id"] += part.get("id") or ""
                for key in ("name", "arguments"):
                    call["function"][key] += (part.get("function") or {}).get(key) or ""
    if not done or not reason:
        raise ModelProtocolError("流式答复不完整")
    message = {"role":"assistant","content":"".join(text) or None}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {"model":model,"usage":usage,"choices":[{"finish_reason":reason,"message":message}]}


def post_chat(key: str, body: bytes, *, on_token=None) -> dict:
    connection = http.client.HTTPSConnection("api.deepseek.com", timeout=60)
    try:
        connection.request("POST", "/chat/completions", body, {
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        })
        response = connection.getresponse()
        if response.status != 200:
            raise ModelProtocolError(f"DeepSeek 返回 HTTP {response.status}，本次联调停止。")
        return collect_stream(response, on_token) if on_token else json.load(response)
    finally:
        connection.close()
