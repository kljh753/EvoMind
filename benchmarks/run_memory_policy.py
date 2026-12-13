"""复现 EM-017。仅使用临时合成库和脚本传输，向 stdout 输出逐题记录。"""

import json
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.policy import consolidate
from evomind.storage.store import open_store


def response(content):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}


def tool(name, **arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
        "type": "function", "id": name, "function": {"name": name, "arguments": json.dumps(arguments)}}]}}]}


CASES = [
    ("知识", "潮汐是怎么产生的？", []),
    ("偏好", "我喜欢怎样练琴？", [("memory_search", {"query": "偏好"})]),
    ("变化", "我的练习计划前后有什么变化？", [("memory_history", {"topic": "练习计划"})]),
    ("原话", "我的原话是什么？", [("memory_search", {"query": "练习偏好"}), ("memory_quote", {})]),
]


def run_group(store, adaptive):
    text = "我练琴时习惯先慢练。"
    candidate = dict(type="preference", topic="练习偏好", value="先慢练", quote=text)
    seed = iter([response("收到"), response(json.dumps({"candidates": [candidate]}))])
    run_turn(store, "练琴", text, lambda _: next(seed), turn_id="seed", memory_candidates=True)
    run_turn(store, "练琴", "确认记住", None, turn_id="review")
    store.remember("目标", "练习计划", "每周两次", "plan")
    store.remember("目标", "练习计划", "每周三次", "plan")
    set_mode(store, "review", "adaptive" if adaptive else "baseline")
    consolidate(store)
    results = []
    for label, question, route in CASES:
        steps = iter(route if adaptive else [])
        calls = []
        def complete(payload):
            if "response_format" in payload:
                calls.append("extraction")
                return response('{"candidates":[]}')
            calls.append("answer")
            step = next(steps, None)
            if not step:
                return response("回放结束")
            name, args = step
            if name == "memory_quote":
                hits = json.loads(payload["messages"][-1]["content"])["items"]
                args = {"version": str(hits[0]["id"])}
            return tool(name, **args)
        turn = run_turn(store, "练琴" if label == "原话" else "新会话", question, complete, turn_id=label,
                        memory_candidates=True, link_topics=True, adaptive=adaptive, window=0, budget=1024)
        result = turn["result"]
        assert result["stop_reason"] == "final_answer"
        results.append(dict(case=label, question=question, simulated_requests=calls,
                            sources=result["context"]["memory_sources"],
                            returned=[step["reply"]["result"] for step in result["history"]]))
    return results


if __name__ == "__main__":
    report = {"transport": "scripted", "budget_bytes": 1024, "supplier_requests": 0}
    with TemporaryDirectory() as directory:
        for strategy in ("baseline", "adaptive"):
            ticks = count()
            def clock():
                return datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=next(ticks))
            with open_store(Path(directory) / (strategy + ".sqlite3"), clock=clock) as store:
                report[strategy] = run_group(store, strategy == "adaptive")
    print(json.dumps(report, ensure_ascii=False, indent=2))
