import json
import sqlite3
import subprocess
import sys

import pytest

from evomind.core.chat import run_turn
from evomind.context.builder import session_context
from evomind.storage.store import open_store


def read_after_restart(path, turn_id):
    output = subprocess.check_output([sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path),
                                      "--session", "reading", "turn", turn_id], encoding="utf-8")
    return json.loads(output)


def request_project():
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
        "type": "function", "id": "provider-1",
        "function": {"name": "get_project", "arguments": '{"project_id":"E17"}'},
    }]}}]}


@pytest.mark.parametrize("outcome", ["answer", "timeout", "bad_response"])
def test_runtime_turn_survives_restart(tmp_path, outcome):
    path = tmp_path / "agent.db"
    original = "  请帮我查询项目 E17 的关联论文。\n"
    calls = []

    def complete(payload):
        calls.append(payload)
        if len(calls) == 1:
            # 新进程可以在模型调用期间读取原话；不会重入或持有数据库写锁。
            pending = read_after_restart(path, "t1")
            assert pending["status"] == "unfinished" and pending["user_text"] == original
            with open_store(path) as other:
                assert run_turn(other, "reading", original, pytest.fail, turn_id="t1") == pending
            return request_project()
        if outcome == "timeout":
            raise TimeoutError("private transport detail")
        if outcome == "bad_response":
            return {"choices": []}
        paper = json.loads(payload["messages"][-1]["content"])["paper_id"]
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": paper}}]}

    with open_store(path) as store:
        store.remember("other", "关联论文", "重点阅读", "plan")
        turn = run_turn(store, "reading", original, complete, turn_id="t1", profile="legacy")
    assert len(calls) == 2
    messages = calls[0]["messages"]
    assert "重点阅读" in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": original}
    assert sum(m["content"] == original for m in messages) == 1
    assert calls[1]["messages"][-1]["tool_call_id"] == "provider-1"
    assert read_after_restart(path, "t1") == turn
    result = turn["result"]
    exchange, = result["history"]
    assert exchange["call"]["call_id"] == exchange["reply"]["call_id"] == result["trace"][0]["received_id"]
    assert exchange["reply"]["result"] == {"paper_id": "P19"}
    expected = {"answer": "final_answer", "timeout": "model_transport_error", "bad_response": "model_protocol_error"}
    assert result["stop_reason"] == expected[outcome]
    assert turn["status"] == ("completed" if outcome == "answer" else "failed")
    assert "private transport detail" not in result["text"]
    if outcome == "answer":
        assert result["text"] == "P19"
    with open_store(path) as store:
        assert run_turn(store, "reading", original, complete, turn_id="t1") == turn
        assert len(calls) == 2 and len(store.history("reading")) == 1
        with pytest.raises(ValueError, match="另一条"):
            run_turn(store, "reading", "不同的话", complete, turn_id="t1")
        with pytest.raises(ValueError, match="本会话"):
            store.turn("other", "t1")


def test_interrupted_call_is_visible_without_automatic_reexecution(tmp_path):
    path = tmp_path / "agent.db"
    script = """
import os, sys
from pathlib import Path
from evomind.core.chat import run_turn
from evomind.storage.store import open_store
with open_store(Path(sys.argv[1])) as store:
    run_turn(store, 'reading', 'persist me', lambda _: os._exit(17), turn_id='interrupted')
"""
    assert subprocess.run([sys.executable, "-c", script, str(path)]).returncode == 17
    pending = read_after_restart(path, "interrupted")
    assert (pending["user_text"], pending["status"], pending["result"]) == ("persist me", "unfinished", None)
    with open_store(path) as store:
        assert run_turn(store, "reading", "persist me", pytest.fail, turn_id="interrupted") == pending
        assert store.history("reading") == []


def test_length_keeps_visible_answer_for_next_turn(tmp_path):
    path = tmp_path / "truncated.db"
    def truncated(_):
        return {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "已生成的前半段"}}]}
    with open_store(path) as store:
        turn = run_turn(store, "reading", "解释概念", truncated, turn_id="partial", memory_candidates=True)
        assert turn["status"] == "partial" and turn["memory_extraction"] is None
    with open_store(path) as store:
        def continue_reply(payload):
            assert {"role": "assistant", "content": "已生成的前半段"} in payload["messages"]
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "后半段"}}]}
        assert run_turn(store, "reading", "继续", continue_reply, turn_id="next")["status"] == "completed"


def test_v4_migration_keeps_existing_events(tmp_path):
    path = tmp_path / "old.db"
    with open_store(path) as store:
        source = store.remember("reading", "方向", "检索", "plan")
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE inbox")
        db.execute("DROP TABLE research_jobs")
        db.execute("DROP TABLE research_watches")
        db.execute("DROP TABLE memory_reviews")
        db.execute("DROP TABLE turns")
        db.execute("PRAGMA user_version=4")
    with open_store(path) as store:
        assert store.current()[0]["id"] == source
        assert store.begin_turn("reading", "t1", "普通消息")
        assert store.turn("reading", "t1")["user_text"] == "普通消息"


def test_final_write_rolls_back_result_and_trace_together(tmp_path):
    path = tmp_path / "agent.db"
    with open_store(path) as store:
        store.db.execute("""CREATE TRIGGER fail_link BEFORE UPDATE OF run_id ON turns
                            BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
        response = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "已收到"}}]}
        with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
            run_turn(store, "reading", "你好", lambda _: response, turn_id="write-fail")
    with open_store(path) as reopened:
        turn = reopened.turn("reading", "write-fail")
        assert (turn["user_text"], turn["status"], turn["run_id"]) == ("你好", "unfinished", None)
        assert reopened.history("reading") == []


def test_interactive_cli_and_single_turn_across_processes(tmp_path):
    path = tmp_path / "agent.db"
    replay = tmp_path / "replies.json"
    first = "这次讨论的临时代号是薄荷。"
    second = "沿用刚才的代号。"
    answer = "已记录在本次讨论中。"
    replay.write_text(json.dumps([{"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": value}}]} for value in (answer, "继续用薄荷。")]), encoding="utf-8")
    with open_store(path) as store:
        store.remember("reading", "我的论文方向", "旧版本", "plan")
        source = store.remember("reading", "我的论文方向", "图检索", "plan")
        store.remember("reading", "无关事实", "干扰材料", "fact")

    cmd = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path), "--session", "reading", "chat"]
    result = subprocess.run(cmd + ["--replay", str(replay)], input=f"{first}\n\n{second}\n/exit\n",
                            capture_output=True, encoding="utf-8", check=True)
    assert "离线回放" in result.stderr and result.stderr.count("回合 ") == 2
    assert result.stdout.splitlines() == [answer, "继续用薄荷。"]

    # 独立进程启动同一个 CLI 单句入口，回调按实际出站消息取值。
    script = """
import json, sys
from pathlib import Path
from evomind.__main__ import main
def complete(payload):
    messages = payload['messages']
    Path(sys.argv[2]).write_text(json.dumps(messages), encoding='utf-8')
    previous = [m['content'] for m in messages if m['role'] == 'assistant']
    reply = previous[-1] if previous else 'fresh'
    return {'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':reply}}]}
raise SystemExit(main(['--db', sys.argv[1], '--session', sys.argv[3], 'chat', sys.argv[4]], complete=complete))
"""
    capture = tmp_path / "sent.json"
    query = "上轮怎么说的？"
    for session in ("reading", "new"):
        output = subprocess.check_output([sys.executable, "-X", "utf8", "-c", script, str(path),
                                          str(capture), session, query], encoding="utf-8")
        messages = json.loads(capture.read_text(encoding="utf-8"))
        assert messages.pop(0)["role"] == "system"
        # 内置记忆提供当前版本的计划。原始历史仍隔离在所属会话内。
        memory = messages.pop(0)
        assert memory["role"] == "user" and "图检索" in memory["content"]
        assert "干扰材料" not in str(memory) and "旧版本" not in str(memory)
        assert "图检索" not in str(messages)
        if session == "reading":
            assert messages[:-1] == [{"role": role, "content": value} for role, value in
                                      (("user", first), ("assistant", answer), ("user", second), ("assistant", "继续用薄荷。"))]
            assert output.strip() == "继续用薄荷。"
        else:
            assert len(messages) == 1 and output.strip() == "fresh"
        assert messages[-1] == {"role": "user", "content": query}


def test_dialogue_pairs_respect_budget_and_exclude_failed_turns(tmp_path):
    with open_store(tmp_path / "agent.db") as store:
        def ok(_):
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "答"}}]}

        run_turn(store, "s", "问", ok, turn_id="done")
        run_turn(store, "s", "失败的原话", lambda _: {}, turn_id="failed")
        store.begin_turn("s", "pending", "进行中的原话")
        for budget in (5, 6):
            ctx = session_context(store, "s", "继续", budget=budget, conversation=True)
            assert not ctx.recent and ctx.size <= budget
            assert [m["content"] for m in ctx.dialogue] == ([] if budget == 5 else ["问", "答"])
