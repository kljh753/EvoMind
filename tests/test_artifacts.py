import json

from evomind.core.chat import run_turn
from evomind.memory.evidence import resolve_evidence
from evomind.memory.history import change_access
from evomind.storage.store import open_store
from evomind.tools.files import LocalFiles


def call(name, **args):
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"id":name,"type":"function","function":{"name":name,"arguments":json.dumps(args)}}]}}]}


def done():
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"完成。"}}]}


def large_turn(tmp_path):
    root = tmp_path / "granted"
    root.mkdir()
    (root / "large.txt").write_text("开始" + "x" * 7800 + "结束", encoding="utf8")
    tools = LocalFiles(root).registry()
    sent = []

    def model(payload):
        sent.append(payload)
        if len(sent) == 1:
            return call("read_file", path="large.txt")
        result = json.loads(payload["messages"][-1]["content"])
        if len(sent) == 2 and "artifact" in result:
            return call("read_artifact", artifact=result["artifact"], start="7650")
        return done()

    with open_store(tmp_path / "a.db") as store:
        turn = run_turn(store, "a", "检查末尾", model, turn_id="job", task_tools=tools, input_token_limit=7000)
        assert turn["result"]["stop_reason"] == "final_answer"
        compact = json.loads(sent[1]["messages"][-1]["content"])
        assert compact["bytes"] > 7800 and "结束" not in json.dumps(compact, ensure_ascii=False)
        assert len(compact["sha256"]) == 64 and compact["evidence"]["kind"] == "artifact"
        assert "结束" in json.loads(sent[2]["messages"][-1]["content"])["text"]
        assert "x" * 3000 not in json.dumps(turn, ensure_ascii=False)
        event = next(e for e in store.turn_events("a", "job") if e["kind"]=="tool_result")
        ref = dict(kind="event", event_id=event["id"], run_id=turn["run_id"])
        assert resolve_evidence(store, "a", ref)["status"] == "ok"
        assert resolve_evidence(store, "a", {**ref, "turn_id":"other"}) is None
        assert resolve_evidence(store, "b", ref) is None
        return root, compact, turn["run_id"]


def test_large_authorized_result_survives_restart_with_grants_and_digest(tmp_path):
    root, result, source = large_turn(tmp_path)
    ref = dict(result["evidence"], start=7650)
    scope = LocalFiles(root).registry()["read_file"].artifact_scope
    with open_store(tmp_path / "a.db") as store:
        assert resolve_evidence(store, "a", ref) is None
        assert resolve_evidence(store, "a", ref, artifact_scope="wrong") is None
        assert resolve_evidence(store, "b", ref, artifact_scope=scope) is None
        assert resolve_evidence(store, "a", {**ref, "id":"../../large.txt"}, artifact_scope=scope) is None
        assert resolve_evidence(store, "a", {**ref, "sha256":"0"*64}, artifact_scope=scope) is None
        change_access(store, "a", "grant")
        assert "结束" in resolve_evidence(store, "b", ref, artifact_scope=scope)["text"]
        change_access(store, "a", "revoke")
        assert resolve_evidence(store, "b", ref, artifact_scope=scope) is None
        change_access(store, "a", "block", source)
        assert resolve_evidence(store, "a", ref, artifact_scope=scope) is None


def test_corrupt_or_removed_artifact_never_returned(tmp_path):
    root, result, _ = large_turn(tmp_path)
    scope = LocalFiles(root).registry()["read_file"].artifact_scope
    file, = (tmp_path / "a.db.artifacts").iterdir()
    with open_store(tmp_path / "a.db") as store:
        ref = result["evidence"]
        assert resolve_evidence(store, "a", ref, artifact_scope=scope)["sha256"] == result["sha256"]
        file.write_bytes(b"other")
        assert resolve_evidence(store, "a", ref, artifact_scope=scope) is None
        file.unlink()
        assert resolve_evidence(store, "a", ref, artifact_scope=scope) is None
