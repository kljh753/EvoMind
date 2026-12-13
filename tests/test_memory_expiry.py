import json
from datetime import datetime, timedelta

import pytest

from evomind.__main__ import main
from evomind.core.chat import run_turn
from evomind.memory.center import change_memory, memory_rows, memory_timeline, overview, set_mode
from evomind.memory.evidence import resolve_evidence
from evomind.memory.history import change_access
from evomind.memory.notes import markdown_views
from evomind.memory.policy import search_current
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


DEADLINE = "2026-12-11T18:00:00+08:00"
RENEWED_DEADLINE = "2026-12-12T18:00:00+08:00"
TOPIC = "配色偏好"


def answer(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def propose(store, turn_id, text, deadline, *, decision="ADD", value="珊瑚色", condition=None):
    item = dict(type="preference", topic=TOPIC, value=value, quote=text,
                decision=decision, valid_until=deadline)
    if condition is not None:
        item["condition"] = condition
    return run_turn(store, "a", text, lambda p: answer(json.dumps({"candidates": [item]}, ensure_ascii=False)
                    if "response_format" in p else "收到"), turn_id=turn_id, workspace=True)


def test_expiry_boundary_archive_and_no_resurrection(tmp_path):
    db = tmp_path / "expiry.sqlite"
    end = datetime.fromisoformat(DEADLINE)
    now = end - timedelta(hours=1)
    with open_store(db, clock=lambda: now) as store:
        set_mode(store, "auto", "simple")
        store.remember("a", TOPIC, "早期蓝色", "preference")
        text = f"我这段时间偏爱珊瑚色，有效期到 {DEADLINE}。"
        propose(store, "dated", text, DEADLINE, decision="UPDATE")
        now = end - timedelta(microseconds=1)
        current, = search_current(store, TOPIC, scope="a")
        version = current["id"]
        assert current["value"] == "珊瑚色"
        assert "珊瑚色" in markdown_views(store, "a")["preferences.md"]
        assert overview(store, "off", "a")["counts"]["preference"] == 1
        run_turn(store, "a", "配色偏好是什么", lambda _: answer("当前用珊瑚色"), turn_id="derived")

        now = end
        assert search_current(store, TOPIC, scope="a") == []
        assert "珊瑚色" not in markdown_views(store, "a")["preferences.md"]
        assert store.current(subjects=(TOPIC,), scope="a") == []
        assert resolve_evidence(store, "a", {"version": version}) is None
        assert [r["id"] for r in store.current((end-timedelta(microseconds=1)).isoformat(), scope="a")] == [version]
        assert not store.completed_turns("a", 10)
        visible = overview(store, "off", "a")
        assert visible["counts"]["expired"] == 1 and visible["counts"]["preference"] == 0
    with open_store(db, clock=lambda: now) as reopened:
        row = next(memory_rows(reopened, version=version))
        rows = memory_timeline(reopened, row, "a")
        saved = next(r for r in rows if r["version"] == version and r["kind"] != "expired")
        expired = next(r for r in rows if r["kind"] == "expired")
        assert saved["value"] == "珊瑚色" and saved["evidence"]["text"] == text
        assert expired["time"] == "2026-12-11T10:00:00.000000+00:00"
        assert row["status"] == "expired"
        assert reopened.db.execute("PRAGMA user_version").fetchone()[0] == 22


def test_expired_candidate_and_unsupported_deadlines(tmp_path):
    now = datetime.fromisoformat("2026-12-11T09:00:00+00:00")
    with open_store(tmp_path / "review.sqlite", clock=lambda: now) as store:
        set_mode(store, "review", "simple")
        for category, value in (("preference", "2026-12-11T18:00:00"),
                                ("fact", DEADLINE), ("preference", now.isoformat())):
            with pytest.raises(ValueError, match="到期"):
                store.remember("a", TOPIC, "珊瑚色", category, valid_until=value)
        assert propose(store, "unsupported", "我暂时偏爱珊瑚色。", DEADLINE)["memory_extraction"]["status"] == "failed"
        propose(store, "pending", f"我偏爱珊瑚色，有效期到 {DEADLINE}。", DEADLINE)
        now = datetime.fromisoformat(DEADLINE)
        review = run_turn(store, "a", "确认记住", None, turn_id="approval")
        assert "已到期" in review["result"]["text"]
        assert not store.versions(TOPIC)


def test_inflight_preference_expires_before_second_request(tmp_path):
    end = datetime.fromisoformat(DEADLINE)
    now = end - timedelta(seconds=1)
    sent = []

    def read(query):
        nonlocal now
        now = end
        return {"data": query}

    def reply(payload):
        sent.append(payload)
        message = {"role": "assistant", "tool_calls": [{"id": "r", "type": "function",
                   "function": {"name": "read", "arguments": '{"query":"local"}'}}]}
        return {"choices": [{"finish_reason": "tool_calls", "message": message}]}

    with open_store(tmp_path / "inflight.sqlite", clock=lambda: now) as store:
        store.remember("a", TOPIC, "珊瑚色", "preference", valid_until=DEADLINE)
        tool = ToolSpec("query", read, "fixture")
        turn = run_turn(store, "a", "配色偏好", reply, turn_id="run", task_tools={"read": tool})
        assert len(sent) == 1 and "珊瑚色" in json.dumps(sent, ensure_ascii=False)
        assert turn["result"]["stop_reason"] == "model_protocol_error"
        assert "已到期" in turn["result"]["text"]


def test_cli_stores_timezone_aware_deadline(tmp_path, capsys):
    db = tmp_path / "cli.sqlite"
    assert main(["--db", str(db), "--session", "a", "remember", TOPIC, "珊瑚色", "--type", "preference",
                 "--valid-until", "2099-01-01T12:00:00+08:00"]) == 0
    version = json.loads(capsys.readouterr().out)["source_id"]
    with open_store(db) as store:
        row = next(memory_rows(store, version=version))
        assert json.loads(row["trace"])["valid_until"] == "2099-01-01T04:00:00.000000+00:00"


def test_expired_preference_renews_as_a_new_version(tmp_path):
    db = tmp_path / "renew.sqlite"
    end = datetime.fromisoformat(DEADLINE)
    now = end - timedelta(hours=1)
    with open_store(db, clock=lambda: now) as store:
        first = store.remember("a", TOPIC, "珊瑚色", "preference", valid_until=DEADLINE)
        original = store.versions(TOPIC)[0]
        now = end
        assert search_current(store, TOPIC, scope="a") == []
        assert "珊瑚色" not in markdown_views(store, "a")["preferences.md"]
        assert overview(store, "off", "a")["memories"][0]["renewable"]
        change_memory(store, "a", {"action": "renew", "topic": TOPIC, "version": first,
                                   "valid_until": RENEWED_DEADLINE})

    with open_store(db, clock=lambda: now) as reopened:
        current, = search_current(reopened, TOPIC, scope="a")
        renewed = current["id"]
        assert renewed != first and current["value"] == "珊瑚色"
        assert reopened.versions(TOPIC)[0] == original
        assert json.loads(current["trace"])["valid_until"] == "2026-12-12T10:00:00.000000+00:00"
        view = markdown_views(reopened, "a")["preferences.md"]
        assert f"珊瑚色 (#{renewed})" in view and f"(#{first})" not in view
        row = next(memory_rows(reopened, version=renewed))
        timeline = memory_timeline(reopened, row, "a")
        assert [(e["kind"], e["version"], e["status"]) for e in timeline] == [
            ("created", first, "expired"), ("expired", first, "expired"), ("renewed", renewed, "active")]
        assert timeline[0]["valid_until"] == "2026-12-11T10:00:00.000000+00:00"
        assert timeline[2]["previous"] == first
        assert resolve_evidence(reopened, "a", {"version": first}) is None
        assert not overview(reopened, "off", "a")["memories"][0]["renewable"]

        now = datetime.fromisoformat(RENEWED_DEADLINE)
        assert search_current(reopened, TOPIC, scope="a") == []
        renewed_timeline = memory_timeline(reopened, row, "a")
        assert [e["version"] for e in renewed_timeline if e["kind"] == "expired"] == [first, renewed]


def test_renewal_rejects_early_invalid_stale_and_other_scope_writes(tmp_path):
    end = datetime.fromisoformat(DEADLINE)
    now = end - timedelta(seconds=1)
    with open_store(tmp_path / "guards.sqlite", clock=lambda: now) as store:
        first = store.remember("a", TOPIC, "珊瑚色", "preference", valid_until=DEADLINE)
        request = {"action": "renew", "topic": TOPIC, "version": first, "valid_until": RENEWED_DEADLINE}
        with pytest.raises(ValueError, match="已到期"):
            change_memory(store, "a", request)
        now = end
        for invalid in (None, DEADLINE, "2026-12-12T18:00:00"):
            with pytest.raises(ValueError, match="续期|到期时间"):
                change_memory(store, "a", dict(request, valid_until=invalid))
        store.note("b", "新项目")
        project = manage(store, "b", {"action": "create", "name": "别的项目"})["id"]
        manage(store, "b", {"action": "move", "id": project})
        assert not overview(store, "off", "b")["memories"][0]["renewable"]
        with pytest.raises(ValueError, match="所属作用域"):
            change_memory(store, "b", request)
        assert len(store.versions(TOPIC)) == 1
        change_memory(store, "a", request)
        with pytest.raises(ValueError, match="已经改变"):
            change_memory(store, "a", request)
        assert len(store.versions(TOPIC)) == 2


def test_renewal_isolates_same_topic_by_condition(tmp_path):
    now = datetime.fromisoformat(DEADLINE) - timedelta(hours=1)
    sibling_deadline = "2026-12-13T18:00:00+08:00"
    with open_store(tmp_path / "conditions.sqlite", clock=lambda: now) as store:
        set_mode(store, "auto", "simple")
        demo_quote = f"做演示时我偏爱珊瑚色，有效期到 {DEADLINE}。"
        report_quote = f"写报告时我偏爱深蓝色，有效期到 {sibling_deadline}。"
        propose(store, "demo", demo_quote, DEADLINE, condition="做演示时")
        propose(store, "report", report_quote, sibling_deadline, value="深蓝色", condition="写报告时")
        demo, = search_current(store, f"做演示时 {TOPIC}", scope="a")
        report, = search_current(store, f"写报告时 {TOPIC}", scope="a")

        now = datetime.fromisoformat(DEADLINE)
        assert search_current(store, f"做演示时 {TOPIC}", scope="a") == []
        change_memory(store, "a", {"action": "renew", "topic": TOPIC, "version": demo["id"],
                                   "valid_until": RENEWED_DEADLINE})

        renewed, = search_current(store, f"做演示时 {TOPIC}", scope="a")
        assert (renewed["condition"], renewed["value"]) == ("做演示时", demo["value"])
        assert renewed["id"] != demo["id"]
        assert search_current(store, f"写报告时 {TOPIC}", scope="a") == [report]
        assert search_current(store, TOPIC, scope="a") == []
        assert markdown_views(store, "a")["preferences.md"] == "# Preferences\n"

        demo_log = memory_timeline(store, next(memory_rows(store, version=renewed["id"])), "a")
        assert [(event["kind"], event["version"]) for event in demo_log] == [
            ("created", demo["id"]), ("expired", demo["id"]), ("renewed", renewed["id"])]
        assert demo_log[-1]["evidence"]["text"] == demo_quote
        report_log = memory_timeline(store, next(memory_rows(store, version=report["id"])), "a")
        report_event, = report_log
        assert (report_event["version"], report_event["status"]) == (report["id"], "active")
        assert report_event["evidence"]["text"] == report_quote
        assert report_event["valid_until"] == "2026-12-13T10:00:00.000000+00:00"


def test_renewal_keeps_source_revocation_effective(tmp_path):
    end = datetime.fromisoformat(DEADLINE)
    now = end - timedelta(hours=1)
    with open_store(tmp_path / "evidence.sqlite", clock=lambda: now) as store:
        set_mode(store, "auto", "simple")
        text = f"我偏爱珊瑚色，有效期到 {DEADLINE}。"
        propose(store, "dated", text, DEADLINE)
        first = search_current(store, TOPIC, scope="a")[0]["id"]
        store.note("b", "同作用域另一会话")
        now = end
        change_memory(store, "b", {"action": "renew", "topic": TOPIC, "version": first,
                                   "valid_until": RENEWED_DEADLINE})
        current, = search_current(store, TOPIC, scope="b")
        assert current["session"] == "a"
        row = next(memory_rows(store, version=current["id"]))
        assert memory_timeline(store, row, "a")[-1]["evidence"]["text"] == text
        change_access(store, "a", "grant")
        change_access(store, "a", "revoke")
        assert search_current(store, TOPIC, scope="b") == []
        rows = memory_timeline(store, row, "a")
        assert all(entry["value"] is None and entry["evidence"] is None for entry in rows)
        now = datetime.fromisoformat(RENEWED_DEADLINE)
        request = {"action": "renew", "topic": TOPIC, "version": current["id"],
                   "valid_until": "2026-12-13T18:00:00+08:00"}
        with pytest.raises(ValueError, match="可用来源"):
            change_memory(store, "b", request)
