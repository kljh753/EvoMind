import json

import pytest

from evomind.context.budget import HISTORY_SUMMARY_HEADER, estimate_input_tokens, fit_dialogue
from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.history import HistoryReader, change_access
from evomind.storage.store import open_store


def answer(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


@pytest.mark.parametrize("mode", ("trim", "summary", "revoke", "block", "revoke_in_flight"))
def test_summary_recovers_an_early_constraint_through_authorized_readback(tmp_path, mode):
    path = tmp_path / "long-session.db"
    constraint = "仅用冷备份 B17 恢复附件"
    original = "北岸归档的验收条款 " + "说明 " * 30 + constraint
    with open_store(path) as store:
        set_mode(store, "review", "simple")
        version = store.remember("s", "北岸归档", "合成项目", "fact")
        first = run_turn(store, "s", original, lambda _: answer("收到约束"), turn_id="early", window=0)
        source = first["run_id"]
        change_access(store, "s", "grant")
        # It is visible in the live session but falls beyond the raw-history grant high-water mark.
        run_turn(store, "s", "未授权填充 " + "x" * 4200, lambda _: answer("收到进展"),
                 turn_id="large", window=0, recall_memory=False)
        run_turn(store, "s", "最近进展", lambda _: answer("等待验收"), turn_id="recent", window=0,
                 recall_memory=False)
        if mode in ("revoke", "block"):
            change_access(store, "s", mode, source)

    sent = []
    with open_store(path) as store:
        def offline_provider(payload):
            sent.append(payload)
            messages = payload["messages"]
            if messages[-1]["role"] == "tool":
                result = json.loads(messages[-1]["content"])
                records = [item for item in result["items"] if item["role"] == "user"]
                record, = records
                assert (record["source"], record["text"]) == (source, original)
                return answer(record["text"].split("说明 ")[-1])
            cues = [m["content"] for m in messages if m["content"].startswith(HISTORY_SUMMARY_HEADER)]
            assert constraint not in str(messages)
            if not cues:
                return answer("缺少可回读线索")
            cue, = [json.loads(line) for line in cues[0].splitlines()[1:]]
            assert cue["source"] == source and cue["cue"].startswith("北岸归档")
            assert "未授权填充" not in cues[0]
            if mode == "revoke_in_flight":
                change_access(store, "s", "revoke")
            return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
                {"id": "read-anchor", "type": "function", "function": {
                    "name": "read_context", "arguments": json.dumps({"source": str(cue["source"])})}}
            ]}}]}

        limit = 4200
        turn = run_turn(store, "s", "继续核对归档约束", offline_provider, turn_id="resume", window=8,
                        history_bytes=8192, budget=850, input_token_limit=limit, recall_memory=False,
                        history_access=True, history_summary=mode != "trim")
        assert store.turn("s", "early")["user_text"] == original
        if mode in ("revoke", "block", "revoke_in_flight"):
            assert HistoryReader(store, 850, "s").neighbors(str(source))["error"] == "source_unavailable"

    result = turn["result"]
    checks = result["context"]["input_budget"]
    assert checks[0]["dropped_history_pairs"] > 0
    assert all(estimate_input_tokens(payload) == check["estimated_input_tokens"] <= limit
               for payload, check in zip(sent, checks))
    if mode == "summary":
        assert len(sent) == 2 and result["text"] == constraint
        assert result["stop_reason"] == "final_answer"
        assert checks[0]["summary_sources"] == [source]
        assert result["context"]["inherited_memory_ids"] == [version]
        assert {"source": source, "role": "user", "session": "s"} in result["context"]["history_sources"]
    elif mode == "revoke_in_flight":
        assert len(sent) == 1 and checks[0]["summary_sources"] == [source]
        assert result["stop_reason"] == "model_protocol_error"
        assert result["history"][0]["reply"]["result"]["error"] == "source_unavailable"
    else:
        assert len(sent) == 1 and result["text"] == "缺少可回读线索"
        assert "summary_sources" not in checks[0]
        assert "inherited_memory_ids" not in result["context"]


def test_summary_uses_only_remaining_budget_and_does_not_trigger_under_limit():
    current = {"role": "user", "content": "继续"}
    original = {"messages": [{"role": "user", "content": "a" * 600},
                             {"role": "assistant", "content": "收到"}, current]}
    exact = estimate_input_tokens(original)
    fitted, check = fit_dialogue(original, start=0, pairs=1, limit=exact, summary_sources=(17,))
    assert fitted == original and "summary_sources" not in check

    essential = {"messages": [current]}
    fitted, check = fit_dialogue(original, start=0, pairs=1,
                                 limit=estimate_input_tokens(essential) + 10, summary_sources=(17,))
    assert fitted == essential and "summary_sources" not in check
