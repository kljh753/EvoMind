import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from evomind.core.chat import run_turn
from evomind.memory.center import change_memory, set_mode
from evomind.memory.citations import rate_memory, usage_by_version
from evomind.memory.history import change_access
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.web.server import timeline


def reply(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def lookup():
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
        {"type": "function", "id": "lookup", "function": {"name": "memory_search",
                                                         "arguments": '{"query":"配色"}'}}]}}]}


def visible(store):
    return timeline(store, "s")[-1].get("memories", [])


def test_answer_cites_only_explicitly_referenced_sent_versions_and_survives_restart(tmp_path):
    db = tmp_path / "citations.db"
    with open_store(db) as store:
        set_mode(store, "review", "simple")
        key = store.remember("s", "配色", "琥珀色", "fact")
        background = store.remember("s", "食物", "生菜", "preference")
        absent = store.remember("s", "天气", "晴", "fact")
        calls = []

        def model(payload):
            calls.append(payload)
            return reply(f"建议用琥珀色。\n\n[[memory:{key},{key},{absent},9999]]")

        turn = run_turn(store, "s", "配色", model, turn_id="one", workspace=True)
        assert len(calls) == 1 and "[[memory:" in calls[0]["messages"][0]["content"]
        assert "晴" not in json.dumps(calls[0], ensure_ascii=False)
        assert turn["result"]["text"] == "建议用琥珀色。"
        ctx = turn["result"]["context"]
        assert ctx["cited_memory_ids"] == [key]
        assert set(ctx["input_budget"][-1]["memory_ids"]) == {key, background}
    with open_store(db) as store:
        refs = visible(store)
        assert [(r["id"], r["cited"]) for r in refs] == [(key, True), (background, False)]
        assert refs[0]["topic"] == "配色" and refs[0]["via"] == "context"
        assert refs[0]["value"] == "琥珀色"
        change_access(store, "s", "block", turn["run_id"])
        assert not visible(store)


def test_tool_citation_requires_followup_payload_and_current_permission(tmp_path):
    with open_store(tmp_path / "a.db") as store:
        set_mode(store, "review", "adaptive")
        key = store.remember("s", "配色", "湖绿", "fact")
        responses = iter([lookup(), reply(f"可试试湖绿。\n[[memory:{key}]]")])
        turn = run_turn(store, "s", "配色", lambda _: next(responses), turn_id="ok", workspace=True)
        ctx = turn["result"]["context"]
        assert ctx["cited_memory_ids"] == [key]
        assert [c.get("memory_ids", []) for c in ctx["input_budget"]] == [[], [key]]
        ref, = visible(store)
        assert ref["via"] == "memory_search" and ref["cited"] and ref["id"] == key
        change_memory(store, "s", dict(topic="配色", version=key, action="correct", value="粉色"))
        assert not visible(store)
        assert "湖绿" not in json.dumps(timeline(store, "s")[-1]["calls"], ensure_ascii=False)


def test_combined_memory_tracks_both_paths_and_does_not_double_count(tmp_path):
    db = tmp_path / "a.db"
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "evomind", "--db", str(db), "memory-settings"]
    saved = json.loads(subprocess.check_output([*cmd, "--mode", "review", "--strategy", "combined"]))
    assert saved == {"mode": "review", "strategy": "combined"}
    with open_store(db) as store:
        direct = store.remember("s", "偏好", "温和", "preference")
        via_tool = store.remember("s", "配色", "浅蓝", "fact")
        responses = iter([lookup(), reply(f"温和浅蓝。\n[[memory:{direct},{via_tool}]]")])
        result = run_turn(store, "s", "我的偏好", lambda _: next(responses), turn_id="a",
                          workspace=True)["result"]
        assert result["context"]["memory_strategy"] == "combined"
        assert [c["memory_ids"] for c in result["context"]["input_budget"]] == [[direct], [direct, via_tool]]
        assert [r["via"] for r in visible(store)] == ["context", "memory_search"]
        assert result["context"]["cited_memory_ids"] == [direct, via_tool]
        set_mode(store, "off")
        assert not visible(store)
    assert json.loads(subprocess.check_output(cmd)) == {"mode": "off", "strategy": "combined"}


def test_history_tool_keeps_the_current_citation_without_exposing_previous_values(tmp_path):
    with open_store(tmp_path/"history.db") as store:
        set_mode(store,"review","adaptive")
        old = store.remember("s","配色","旧色","preference")
        current = store.remember("s","配色","新色","preference")
        request = lookup()
        request["choices"][0]["message"]["tool_calls"][0]["function"] = {
            "name":"memory_history","arguments":json.dumps({"topic":"配色"})}
        responses = iter([request,reply(f"当前用新色。\n[[memory:{old},{current}]]")])
        turn = run_turn(store,"s","配色",lambda _:next(responses),turn_id="answer",workspace=True,
                        budget=4096,inspect=lambda *_:None)
        assert {r["id"] for r in turn["result"]["context"]["memory_delivery"]}=={old,current}
        row = timeline(store,"s")[-1]
        assert [(r["id"],r["cited"]) for r in row["memories"]]==[(current,True)]
        assert "旧色" not in json.dumps(row,ensure_ascii=False)


def test_tool_hit_never_sent_is_not_attributed(tmp_path):
    with open_store(tmp_path / "a.db") as store:
        set_mode(store, "review", "adaptive")
        store.remember("s", "配色", "冰蓝", "fact")
        from evomind.context.budget import estimate_input_tokens
        requests = []
        def model(p):
            requests.append(estimate_input_tokens(p))
            return lookup() if len(requests) == 1 else reply("蓝")
        run_turn(store, "s", "配色", model, turn_id="calibrate", workspace=True, window=0)
        turn = run_turn(store, "s", "配色", lambda _: lookup(), turn_id="limit", workspace=True,
                        window=0, input_token_limit=requests[0])
        result = turn["result"]
        assert result["stop_reason"] == "context_budget_exhausted"
        assert result["history"][0]["reply"]["result"]["items"]
        assert result["context"]["memory_sources"] == []
        assert not visible(store)


def test_memory_feedback_binds_actual_turn_and_version_without_editing_it(tmp_path):
    with open_store(tmp_path / "a.db") as store:
        set_mode(store, "review", "combined")
        key = store.remember("s", "配色", "红", "fact")
        other = store.remember("s", "天气", "晴", "fact")
        source = run_turn(store, "s", "配色", lambda _: reply("回答"), turn_id="v", workspace=True)["run_id"]
        with pytest.raises(ValueError):
            rate_memory(store, "s", source, other, "review")
        with pytest.raises(ValueError):
            rate_memory(store, "t", source, key, "helpful")
        rate_memory(store, "s", source, key, "helpful")
        rate_memory(store, "s", source, key, "review")
        assert usage_by_version(store, "s") == {key: dict(delivered=1, cited=0, helpful=0, review=1)}
        assert visible(store)[0]["feedback"] == "review" and visible(store)[0]["value"] == "红"
        rate_memory(store, "s", source, key, "clear")
        assert usage_by_version(store, "s")[key]["review"] == 0
        change_memory(store, "s", dict(topic="配色", version=key, action="disable"))
        assert usage_by_version(store, "s") == {}
        with pytest.raises(ValueError):
            rate_memory(store, "s", source, key, "review")


def test_no_matching_or_unrelated_text_does_not_create_citations(tmp_path):
    with open_store(tmp_path / "a.db") as store:
        set_mode(store, "review", "simple")
        key = store.remember("s", "配色", "黄", "fact")
        text = f"黄色、来源 #{key}。\n```text\n[[memory:{key}]]\n```"
        result = run_turn(store, "s", "配色", lambda _: reply(text), turn_id="demo", workspace=True)
        assert result["result"]["text"] == text
        assert not visible(store)[0]["cited"]
        run_turn(store, "s", "配色", lambda _: reply(f"内容\n[[memory:{key}]]"), workspace=True,
                 session_only=True, turn_id="private")
        assert not visible(store)


def test_expiry_and_off_hide_citation_and_inspector_content(tmp_path):
    now = datetime(2026, 1, 3, tzinfo=timezone.utc)
    with open_store(tmp_path / "a.db", clock=lambda: now) as store:
        set_mode(store, "review", "simple")
        key = store.remember("s", "配色", "蓝灰", "preference", valid_until=(now + timedelta(days=1)).isoformat())
        run_turn(store, "s", "配色", lambda _: reply(f"完成\n[[memory:{key}]]"), workspace=True,
                 turn_id="visible", inspect=lambda *_: None)
        assert visible(store)[0]["cited"]
        now += timedelta(days=1)
        assert not visible(store)
        assert "蓝灰" not in json.dumps(timeline(store, "s")[-1], ensure_ascii=False)
        set_mode(store, "off")
        assert not visible(store)


def test_cli_memories_and_citations_are_session_scoped(tmp_path):
    db = tmp_path / "a.db"
    with open_store(db) as store:
        set_mode(store, "review", "simple")
        for session in ("s", "t"):
            store.note(session, "准备")
            project = manage(store, session, {"action": "create", "name": session})["id"]
            manage(store, session, {"action": "move", "id": project})
            version = store.remember(session, "配色", "蓝" if session == "s" else "红", "fact")
            if session == "s":
                key = version
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "evomind", "--db", str(db), "--session", "s"]
    rows = json.loads(subprocess.check_output([*cmd, "memories"], encoding="utf8"))
    assert [r["id"] for r in rows] == [key]
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps([reply(f"蓝色。\n[[memory:{key},{version}]]")]), encoding="utf8")
    cli = subprocess.run([*cmd, "chat", "--replay", str(replay), "配色"], capture_output=True,
                         encoding="utf8", check=True)
    assert "蓝色。" in cli.stdout and "[[memory:" not in cli.stdout
    assert "引用记忆" in cli.stderr and f"配色 #{key}" in cli.stderr and f"#{version}" not in cli.stderr
