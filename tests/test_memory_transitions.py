import json

from evomind.core.chat import run_turn
from evomind.memory.center import change_memory, memory_rows, memory_timeline, set_mode
from evomind.memory.evidence import resolve_evidence
from evomind.memory.history import change_access
from evomind.memory.notes import markdown_views
from evomind.memory.policy import search_current
from evomind.storage.store import open_store


TOPIC = "界面主题"


def answer(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def proposal(store, turn_id, text, value, decision, *, response="收到", sent=None, **metadata):
    entry = dict(type="preference", topic=TOPIC, quote=text, value=value, decision=decision, **metadata)

    def complete(payload):
        if "response_format" in payload:
            return answer(json.dumps({"candidates": [entry]}, ensure_ascii=False))
        if sent is not None:
            sent.append(payload["messages"])
        return answer(response)

    return run_turn(store, "a", text, complete, turn_id=turn_id, workspace=True)


def timeline(store, version, session="a"):
    return memory_timeline(store, next(memory_rows(store, version=version)), session)


def current(store):
    return search_current(store, TOPIC, scope="a")[0]


def test_long_term_exception_correction_and_inherited_invalidation(tmp_path):
    db = tmp_path / "evolution.db"
    with open_store(db) as store:
        set_mode(store, "auto", "simple")
        original = "我平时偏爱蓝色主题。"
        proposal(store, "first", original, "蓝色主题", "ADD")
        old = current(store)["id"]

        seen = []
        temporary = "仅本次请用绿色主题。"
        result = proposal(store, "once", temporary, "绿色主题", "NOOP", transition="temporary",
                          response="本轮使用绿色主题", sent=seen)
        assert seen[-1][-1]["content"] == temporary
        assert result["memory_extraction"]["candidates"] == []
        assert current(store)["id"] == old
        assert len(store.versions(TOPIC)) == 1
        assert timeline(store, old)[-1]["evidence"]["text"] == temporary
        assert all(row["user_text"] != temporary for row in store.completed_turns("a", 20))
        run_turn(store, "a", "仅限本次改用紫色。", lambda _: answer("本轮使用紫色"), turn_id="no-extraction",
                 session_only=True)

        retained = []
        probe = run_turn(store, "a", "界面主题设置", lambda payload: retained.append(payload) or answer("默认蓝色主题"),
                         turn_id="derived")
        assert "紫色" not in json.dumps(retained, ensure_ascii=False)
        assert probe["result"]["context"]["memory_sources"][0]["id"] == old
        inherited = run_turn(store, "a", "复述上一条", lambda _: answer("默认仍是蓝色主题"), turn_id="copied",
                             recall_memory=False)
        assert inherited["result"]["context"]["memory_sources"] == []
        assert inherited["result"]["context"]["inherited_memory_ids"] == [old]

        reason = "先前的偏好记录写错了"
        corrected = f"我更正一下，{reason}，我一直偏爱白色主题。"
        proposal(store, "corrected", corrected, "白色主题", "UPDATE", transition="correction", reason=reason)
        new = current(store)["id"]
        assert new != old and current(store)["value"] == "白色主题"
        rows = timeline(store, new)
        assert [(row["kind"], row["version"], row["status"]) for row in rows] == [
            ("created", old, "invalidated"), ("temporary", None, None), ("corrected", new, "active")]
        assert rows[0]["value"] == "蓝色主题" and rows[0]["evidence"]["text"] == original
        assert rows[1]["previous"] == old and rows[1]["reason"] is None
        assert rows[2]["previous"] == old and rows[2]["reason"] == reason
        assert rows[2]["evidence"]["text"] == corrected
        assert resolve_evidence(store, "a", {"version": old}) is None
        for turn_id in ("derived", "copied"):
            assert resolve_evidence(store, "a", {"kind": "assistant", "turn_id": turn_id}) is None

    with open_store(db) as reopened:
        wire = []
        run_turn(reopened, "a", "界面主题设置", lambda payload: wire.append(payload) or answer("收到"),
                 turn_id="after")
        messages = json.dumps(wire, ensure_ascii=False)
        assert "白色主题" in messages and not any(value in messages for value in ("蓝色主题", "绿色主题", "紫色"))
        markdown = markdown_views(reopened, "a")["preferences.md"]
        assert "白色主题" in markdown and "蓝色主题" not in markdown and "绿色主题" not in markdown


def test_change_is_superseded_and_reason_requires_source(tmp_path):
    with open_store(tmp_path / "changes.db") as store:
        set_mode(store, "auto", "simple")
        old = store.remember("a", TOPIC, "蓝色主题", "preference")
        refused = proposal(store, "unsupported", "我今后喜欢黑色主题。", "黑色主题", "UPDATE",
                           transition="change", reason="伪造原因")
        assert refused["memory_extraction"]["status"] == "failed"
        assert current(store)["id"] == old
        proposal(store, "changed", "我今后喜欢黑色主题。", "黑色主题", "UPDATE", transition="change")
        version = current(store)["id"]
        assert [(x["kind"], x["status"], x["reason"]) for x in timeline(store, version)] == [
            ("created", "superseded", None), ("changed", "active", None)]
        change_memory(store, "a", {"topic": TOPIC, "version": version, "action": "correct", "value": "灰色主题"})
        last = timeline(store, current(store)["id"])[-1]
        assert last["kind"] == "corrected" and last["previous"] == version
        assert last["reason"] is None and last["evidence"] is None


def test_timeline_redacts_revoked_source_and_reason(tmp_path):
    with open_store(tmp_path / "revoke.db") as store:
        set_mode(store, "auto", "simple")
        proposal(store, "first", "我平时偏爱蓝色主题。", "蓝色主题", "ADD")
        old = current(store)["id"]
        reason = "记录写反了"
        proposal(store, "corrected", f"我更正，{reason}，我偏爱白色主题。", "白色主题", "UPDATE",
                 transition="correction", reason=reason)
        version = current(store)["id"]
        change_access(store, "a", "grant")
        change_access(store, "a", "revoke")
        rows = timeline(store, version)
        assert [entry["version"] for entry in rows] == [old, version]
        assert all(entry["reason"] is None and entry["evidence"] is None and entry["value"] is None for entry in rows)
