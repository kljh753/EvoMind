import json

import pytest

from evomind.__main__ import main
from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.storage.store import open_store


def final(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def call(name, **args):
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
        {"id": "read", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


@pytest.mark.parametrize("strategy", ["baseline", "adaptive-exact"])
@pytest.mark.parametrize("after", ["off", "review"])
def test_inflight_downgrade(tmp_path, strategy, after):
    path = tmp_path / "db"
    text = "我的长期目标是编曲"
    calls = []
    def complete(payload):
        calls.append(payload)
        if "response_format" in payload:
            with open_store(path) as other:
                set_mode(other, after)
            return final(json.dumps({"candidates": [dict(type="plan", topic="长期目标", value="编曲", quote=text)]}))
        return final("好")

    with open_store(path) as store:
        set_mode(store, "auto", strategy)
        turn = run_turn(store, "A", text, complete, workspace=True, turn_id="form")
        assert len(calls) == 2 and not store.current()
        assert store.db.execute("SELECT COUNT(*) FROM memory_reviews WHERE status='pending'").fetchone()[0] == int(after == "review")
        assert turn["memory_extraction"]["status"] == ("failed" if after == "off" else "complete")


def test_cli_builtin_with_legacy_off_keeps_old_content_disabled(tmp_path):
    path = tmp_path / "a"
    def ask(path):
        sent = []
        def complete(payload):
            sent.append(payload)
            return final('{"candidates":[]}' if "response_format" in payload else "ok\n@wm:Y")
        assert main(["--db", str(path), "--session", "new", "chat", "我的目标"], complete=complete) == 0
        return sent
    with open_store(path) as store:
        store.remember("old", "目标", "唯一合成值", "plan")
        set_mode(store, "off", "adaptive")
    sent = ask(path)
    assert len(sent) == 2 and "唯一合成值" not in str(sent)
    assert {t["function"]["name"] for t in sent[0]["tools"]} >= {"memory_search", "memory_quote"}
    with open_store(path) as store:
        assert not store.current()
        assert store.versions("目标")[0]["value"] == "唯一合成值"
    assert len(ask(tmp_path / "b")) == 2


def test_revoke_between_request_and_dispatch(tmp_path):
    path = tmp_path / "db"
    with open_store(path) as store:
        set_mode(store, "review", "adaptive")
        store.remember("old", "目标", "合成值", "plan")
        sent = []
        def complete(payload):
            sent.append(payload)
            with open_store(path) as other:
                set_mode(other, "off")
            return call("memory_search", query="目标")
        turn = run_turn(store, "B", "查旧目标", complete, workspace=True, turn_id="read")
        assert len(sent) == 1 and turn["memory_extraction"] is None
        assert turn["result"]["history"][0]["reply"]["result"]["error"] == "memory_disabled"
        assert turn["result"]["stop_reason"] == "model_protocol_error"
