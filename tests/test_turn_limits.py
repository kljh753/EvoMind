import json

import pytest

from evomind.context import limits
from evomind.context.budget import estimate_input_tokens
from evomind.context.limits import TurnLimits
from evomind.core.chat import run_turn
from evomind.llm.deepseek_client import DeepSeekClient, budget_status
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


def request():
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"type":"function","id":"one","function":{"name":"read","arguments":'{"path":"demo"}'}}]}}]}


def test_counts_final_provider_fields_stream_and_output_reserve(tmp_path):
    sent = []

    def post(key, body, *, on_token):
        sent.append(json.loads(body))
        return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],
                "usage":{"prompt_tokens":90,"completion_tokens":7}}

    with open_store(tmp_path/"a.db") as store:
        provider = DeepSeekClient(store,"local","1",8,post=post,max_output=72)

        def chat(turn, window):
            def complete(p):
                return provider.complete(p,session="s",turn_id=turn,on_token=lambda _:None)
            return run_turn(store,"s","测试",complete,turn_id=turn,window=0,
                            prepare_request=lambda p:provider.prepare(p,stream=True),
                            limits=TurnLimits(window,72,15000,30))["result"]

        result = chat("a",10000)
        actual = estimate_input_tokens(sent[0])
        assert sent[0]["max_tokens"] == 72 and sent[0]["stream_options"]["include_usage"]
        meter = result["context"]["turn_budget"]
        assert meter["accounted"] == 97 and meter["requests"][0]["input_error"] == 90-actual
        assert result["context"]["input_budget"][0]["estimated_input_tokens"] == actual
        assert chat("b",actual+71)["stop_reason"] == "context_budget_exhausted"
        assert chat("c",actual+72)["stop_reason"] == "final_answer"
        assert len(sent) == len(budget_status(store)["requests"]) == 2


def test_deadline_and_token_limit_block_new_work(tmp_path, monkeypatch):
    now = 1
    monkeypatch.setattr(limits, "monotonic", lambda: now)
    with open_store(tmp_path/"a.db") as store:
        def late(_):
            nonlocal now
            now += 4
            return request()
        denied = run_turn(store,"s","任务",late,turn_id="time",limits=TurnLimits(seconds=2),
                          task_tools={"read":ToolSpec("path",pytest.fail,"未授权继续")})["result"]
        assert denied["stop_reason"] == "model_budget_exhausted" and not denied["trace"]
        denied = run_turn(store,"s","任务",pytest.fail,turn_id="cost",limits=TurnLimits(total_tokens=2))["result"]
        assert denied["stop_reason"] == "model_budget_exhausted"
        assert not denied["context"]["turn_budget"]["requests"]


def test_no_new_dispatch_after_permission_changes_during_request(tmp_path):
    with open_store(tmp_path/"a.db") as store:
        def change(_):
            with store.write_transaction():
                store.access_event("off")
            return request()
        result = run_turn(store,"s","任务",change,turn_id="job",
                          task_tools={"read":ToolSpec("path",pytest.fail,"不得执行")})["result"]
        assert result["stop_reason"] == "model_protocol_error"
        assert not result["history"]
        assert store.turn_events("s","job")[-2]["kind"] == "tool_not_dispatched"
