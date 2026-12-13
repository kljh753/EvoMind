import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from evomind.core.chat import run_turn
from evomind.storage.store import open_store


QUOTE = "我这学期研究图检索。"
CANDIDATE = {"type": "plan", "topic": "研究方向", "value": "这学期研究图检索", "quote": QUOTE}


def reply(content):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}


def test_grounded_candidates_use_only_the_current_user_turn(tmp_path):
    path = tmp_path / "local.db"
    text = "📚 今天来聊计划。\n" + QUOTE
    calls = []

    def complete(payload):
        calls.append(payload)
        if len(calls) == 1:
            return reply("答复中的额外推断")
        with open_store(path) as other:
            saved = other.turn("a", "t1")
            assert saved["result"]["text"] == "答复中的额外推断"
            assert saved["memory_extraction"]["status"] == "pending"
            duplicate = run_turn(other, "a", text, pytest.fail, turn_id="t1", memory_candidates=True)
            assert duplicate == saved
        return reply(json.dumps({"candidates": [CANDIDATE, CANDIDATE]}))

    with open_store(path) as store:
        store.remember("b", "既有目标", "私有背景词", "plan")
        turn = run_turn(store, "a", text, complete, turn_id="t1", memory_candidates=True)
    assert len(calls) == 2 and "tools" not in calls[1]
    system, user = calls[1]["messages"]
    assert system["role"] == "system" and user == {"role": "user", "content": text}
    assert "额外推断" not in str(calls[1]) and "私有背景词" not in str(calls[1])
    candidate, = turn["memory_extraction"]["candidates"]
    assert candidate == {**CANDIDATE, "start": text.index(QUOTE), "end": len(text)}
    assert text[candidate["start"]:candidate["end"]] == candidate["quote"]
    with open_store(path) as store:
        assert run_turn(store, "a", text, pytest.fail, turn_id="t1", memory_candidates=True) == turn
        assert [r["value"] for r in store.current()] == ["私有背景词"]
        with pytest.raises(ValueError, match="本会话"):
            store.turn("b", "t1")


@pytest.mark.parametrize(("text", "output", "error"), [
    ("同组同学这学期研究图检索。", {"candidates": []}, None),
    ("如果选这个方向，我可能会学图检索。", {"candidates": []}, None),
    ("同组同学这学期研究图检索。", {"candidates": [{**CANDIDATE, "quote": "同组同学这学期研究图检索。"}]}, "本人自称"),
    ("同学说：“我这学期研究图检索。”", {"candidates": [CANDIDATE]}, "直接引语之外"),
    ("我在找资料。", {"candidates": [CANDIDATE]}, "无法在本轮用户原话中定位"),
    (QUOTE, {"candidates": [CANDIDATE, {**CANDIDATE, "value": "云计算"}]}, "候选 2 的值"),
    (QUOTE * 2, {"candidates": [CANDIDATE]}, "位置不唯一"),
    (QUOTE, {"candidates": [dict(CANDIDATE, turn_id="other")]}, "额外字段"),
    (QUOTE, "malformed-json", "有效 JSON"),
])
def test_empty_and_invalid_extractions_preserve_answer(tmp_path, text, output, error):
    content = output if isinstance(output, str) else json.dumps(output)
    replies = iter([reply("原答复"), reply(content)])
    with open_store(tmp_path / "local.db") as store:
        turn = run_turn(store, "s", text, lambda _: next(replies), turn_id="t", memory_candidates=True)
        assert turn["status"] == "completed" and turn["result"]["text"] == "原答复"
        extraction = turn["memory_extraction"]
        if error:
            assert extraction["status"] == "failed" and error in extraction["error"]
            assert "candidates" not in extraction
        else:
            assert extraction["status"] == "complete" and extraction["candidates"] == []
        assert store.current() == []


def test_transport_timeout_and_unsuccessful_chat(tmp_path):
    path = tmp_path / "local.db"
    calls = []

    def complete(payload):
        calls.append(payload)
        if len(calls) == 1:
            return reply("答复已给出")
        raise TimeoutError("private transport detail")

    with open_store(path) as store:
        turn = run_turn(store, "s", QUOTE, complete, turn_id="t", memory_candidates=True)
        assert "TimeoutError" in turn["memory_extraction"]["error"]
        assert "private transport detail" not in str(turn)
        failed = run_turn(store, "s", QUOTE, complete, turn_id="f", memory_candidates=True)
        assert failed["status"] == "failed" and failed["memory_extraction"] is None
        assert len(calls) == 3
    with open_store(path) as store:
        assert store.turn("s", "t") == turn and turn["result"]["text"] == "答复已给出"


def test_linked_topic_conflict_uses_version_before_model_execution(tmp_path):
    path = tmp_path / "race.db"
    payloads = []
    def complete(payload):
        payloads.append(payload)
        if "response_format" in payload:
            return reply(json.dumps({"candidates": [CANDIDATE]}))
        with open_store(path) as other:
            other.remember("b", "研究方向", "并发写入的方向", "plan")
        return reply("已了解")
    with open_store(path) as store:
        original = store.remember("b", "研究方向", "旧方向", "plan")
        formed = run_turn(store, "a", QUOTE, complete, turn_id="one", memory_candidates=True, link_topics=True)
        extraction = formed["memory_extraction"]
        assert extraction["candidates"][0]["base_version"] == original
        system, topics, utterance = payloads[1]["messages"]
        assert topics["role"] == "user" and json.loads(topics["content"]) == ["研究方向"]
        assert utterance == {"role": "user", "content": QUOTE} and "旧方向" not in str(payloads[1])
        response = run_turn(store, "a", "确认记住", pytest.fail, turn_id="two")
        assert "版本在候选产生后已改变" in response["result"]["text"]
        assert store.current()[0]["value"] == "并发写入的方向"


def test_cli_replay_and_v5_database(tmp_path):
    path = tmp_path / "local.db"
    with open_store(path) as store:
        previous = run_turn(store, "reading", "以前的话", lambda _: reply("旧答复"), turn_id="old")
    # 构造 v5 的 turns 表，保留旧回合和结果。
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE inbox")
        db.execute("DROP TABLE research_jobs")
        db.execute("DROP TABLE research_watches")
        db.execute("DROP TABLE memory_reviews")
        db.execute("ALTER TABLE turns DROP COLUMN memory_extraction")
        db.execute("PRAGMA user_version=5")
    cmd = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path), "--session", "reading"]
    fixture = Path(__file__).resolve().parents[1] / "examples/memory-candidates-replay.json"
    chat = subprocess.run(cmd + ["chat", "--memory-candidates", "--replay", str(fixture), QUOTE],
                          capture_output=True, encoding="utf8", check=True)
    assert "记忆候选 1 条" in chat.stderr
    turn_id = re.search(r"回合 ([0-9a-f]{32})", chat.stderr)[1]
    saved = json.loads(subprocess.check_output(cmd + ["turn", turn_id], encoding="utf8"))
    candidate, = saved["memory_extraction"]["candidates"]
    assert saved["user_text"][candidate["start"]:candidate["end"]] == QUOTE
    with open_store(path) as store:
        assert store.turn("reading", "old") == previous and store.current() == []
