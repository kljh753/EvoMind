import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from evomind.context.checkpoint import CHECKPOINT_HEADER, load_checkpoint, save_checkpoint, checkpoint_options, unresolved_calls
from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.history import change_access
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


GOAL = "归档演练"
CONSTRAINT = "只使用冷备份 B17"
NEXT_STEP = "检查附件目录"
ORIGINAL = f"归档约束是{CONSTRAINT}。"


def answer(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def seed(store, session="s"):
    set_mode(store, "review", "simple")
    source = run_turn(store, session, ORIGINAL, lambda _: answer("收到约束"), turn_id="early", window=0)["run_id"]
    change_access(store, session, "grant")
    return source


def save(store, source, *, goal=GOAL, base_version=0):
    return save_checkpoint(store, "s", goal=goal, constraints=[CONSTRAINT], next_step=NEXT_STEP,
                           source=source, base_version=base_version)


OFFLINE_RESUME = """
import json
import sys
from evomind.__main__ import main
from evomind.context.checkpoint import CHECKPOINT_HEADER

goal, constraint, next_step, original, source = sys.argv[1:6]
source = int(source)

def complete(payload):
    messages = payload['messages']
    text, = [m['content'] for m in messages if isinstance(m['content'], str) and m['content'].startswith(CHECKPOINT_HEADER)]
    state = json.loads(text[len(CHECKPOINT_HEADER):])
    assert state == dict(version=1, source=source, goal=goal, constraints=[constraint], next_step=next_step)
    if messages[-1]['role'] == 'tool':
        receipt = json.loads(messages[-1]['content'])
        assert any(item['source'] == source and item['text'] == original for item in receipt['items'])
        return {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': state['next_step']}}]}
    assert not any(message.get('tool_calls') for message in messages)
    assert 'read_context' in [tool['function']['name'] for tool in payload['tools']]
    call = {'id': 'resume-source', 'type': 'function', 'function': {
        'name': 'read_context', 'arguments': json.dumps({'source': str(state['source'])})}}
    return {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'tool_calls': [call]}}]}

raise SystemExit(main(sys.argv[6:], complete=complete))
"""


def test_checkpoint_restarts_through_cli_and_reads_original_source(tmp_path):
    path = tmp_path / "task.db"
    with open_store(path) as store:
        set_mode(store, "review", "simple")
        old_call = {"id": "old-tool", "type": "function", "function": {
            "name": "fixture_read", "arguments": json.dumps({"query": "旧进展"})}}
        replies = iter([{"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "tool_calls": [old_call]}}]}, answer("已记录旧进展")])
        origin = run_turn(store, "s", ORIGINAL, lambda _: next(replies), turn_id="early", window=0,
                          task_tools={"fixture_read": ToolSpec("query", lambda query: {"result": query}, "合成只读工具")})
        assert origin["result"]["history"][0]["call"]["request"]["provider_call_id"] == "old-tool"
        source = origin["run_id"]
        change_access(store, "s", "grant")
    options = ["--db", str(path), "--session", "s"]

    def cli(*args):
        return subprocess.run([sys.executable, "-X", "utf8", *args], capture_output=True, encoding="utf8", check=True)

    saved = cli("-m", "evomind", *options, "checkpoint", "save", "--source", str(source),
                "--goal", GOAL, "--constraint", CONSTRAINT, "--next-step", NEXT_STEP)
    assert json.loads(saved.stdout) == {"status": "saved", "source": source, "version": 1}
    shown = json.loads(cli("-m", "evomind", *options, "checkpoint", "show").stdout)
    assert (shown["goal"], shown["constraints"], shown["next_step"]) == (GOAL, [CONSTRAINT], NEXT_STEP)
    result = cli("-c", OFFLINE_RESUME, GOAL, CONSTRAINT, NEXT_STEP, ORIGINAL, str(source), *options,
                 "chat", "--history-bytes", "0", "继续上次任务")
    assert result.stdout.strip() == NEXT_STEP
    turn_id = result.stderr.splitlines()[0].split()[-1]
    with open_store(path) as store:
        turn = store.turn("s", turn_id)
        assert turn["memory_extraction"] is None
        assert turn["result"]["context"]["task_checkpoint"] == {"status": "used", "source": source, "version": 1}
        assert turn["result"]["context"]["history_pairs"] == 0
        assert {"source": source, "session": "s", "role": "user"} in turn["result"]["context"]["history_sources"]
        assert turn["result"]["history"][0]["call"]["request"]["provider_call_id"] == "resume-source"


@pytest.mark.parametrize("reason", ("revoke", "block", "move", "session_only", "other_session"))
def test_checkpoint_requires_current_scope_and_source_permission(tmp_path, reason):
    with open_store(tmp_path / "task.db") as store:
        source = seed(store)
        save(store, source)
        session = "s"
        if reason in ("revoke", "block"):
            change_access(store, session, reason, source)
        elif reason == "move":
            project = manage(store, session, {"action": "create", "name": "隔离项目"})["id"]
            manage(store, session, {"action": "move", "id": project})
            change_access(store, session, "grant")
        elif reason == "other_session":
            session = "another"
            seed(store, session)
        result = run_turn(store, session, "继续上次任务", pytest.fail, turn_id="resume", workspace=True,
                          session_only=reason == "session_only")
        assert result["result"]["stop_reason"] == "task_checkpoint_unavailable"
        assert [event["kind"] for event in store.turn_events(session, "resume")] == ["user_input", "turn_finished"]
        if reason in ("revoke", "block", "move"):
            assert load_checkpoint(store, "s") == {"status": "unavailable", "version": 1}


def test_checkpoint_exact_quotes_and_compare_and_swap(tmp_path):
    path = tmp_path / "task.db"
    with open_store(path) as store, open_store(path) as other:
        source = seed(store)
        assert load_checkpoint(store, "s") == {"status": "missing"}
        with pytest.raises(ValueError, match="逐字"):
            save_checkpoint(store, "s", goal=GOAL, constraints=["从未出现"], next_step=NEXT_STEP, source=source)
        assert save(store, source)["version"] == 1
        assert load_checkpoint(other, "s")["version"] == 1
        assert save(store, source, goal="新目标", base_version=1)["version"] == 2
        with pytest.raises(ValueError, match="版本"):
            save(other, source, goal="过时的目标", base_version=1)
        assert load_checkpoint(other, "s")["goal"] == "新目标"
        spans, = other.db.execute("SELECT constraint_spans FROM task_checkpoints WHERE version=1").fetchone()
        (start, end), = json.loads(spans)
        assert ORIGINAL[start:end] == CONSTRAINT


def test_checkpoint_is_not_injected_into_ordinary_requests_and_respects_input_limit(tmp_path):
    with open_store(tmp_path / "task.db") as store:
        source = seed(store)
        save(store, source, goal="长" * 1500)

        def complete(payload):
            assert CHECKPOINT_HEADER not in str(payload)
            return answer("正常回答")

        normal = run_turn(store, "s", "继续聊聊", complete, turn_id="normal", workspace=True,
                          window=0, input_token_limit=3600)
        assert normal["status"] == "completed"
        stopped = run_turn(store, "s", "继续任务", pytest.fail, turn_id="resume", workspace=True,
                           window=0, input_token_limit=3600)
        assert stopped["result"]["stop_reason"] == "context_budget_exhausted"
        assert stopped["result"]["context"]["task_checkpoint"]["status"] == "selected"


def test_checkpoint_inherits_expiry_from_its_source(tmp_path):
    cutoff = datetime(2026, 12, 12, 12, tzinfo=UTC)
    now = cutoff - timedelta(hours=1)
    with open_store(tmp_path / "task.db", clock=lambda: now) as store:
        set_mode(store, "review", "simple")
        version = store.remember("s", "归档", "测试偏好", "preference", valid_until=cutoff.isoformat())
        source = seed(store)
        save(store, source)
        assert load_checkpoint(store, "s")["memory_ids"] == [version]
        result = run_turn(store, "s", "继续上次任务", lambda _: answer(NEXT_STEP), turn_id="before",
                          workspace=True, window=0)
        assert result["result"]["context"]["inherited_memory_ids"] == [version]
        now = cutoff
        assert load_checkpoint(store, "s")["status"] == "unavailable"
        stopped = run_turn(store, "s", "继续上次任务", pytest.fail, turn_id="after", workspace=True)
        assert stopped["result"]["stop_reason"] == "task_checkpoint_unavailable"


def test_cross_session_task_selection_and_revocation(tmp_path):
    db = tmp_path/"tasks.db"
    with open_store(db) as store:
        p = manage(store,"s",{"action":"create","name":"演练"})["id"]
        for s in ("s","other","target"):
            store.note(s,"同一项目")
            manage(store,s,{"action":"move","id":p})
        first = seed(store)
        save_checkpoint(store,"s",goal=GOAL,source=first,constraints=[CONSTRAINT],next_step=NEXT_STEP,
                        progress="已确认范围",blockers="等待复核",state="blocked")
        other = seed(store,"other")
        save_checkpoint(store,"other",goal="另一项",source=other,constraints=[CONSTRAINT],next_step="检查备份")
        assert len(checkpoint_options(store,"target")) == 2
        turn = run_turn(store,"target","继续任务",pytest.fail,turn_id="choose",workspace=True)
        assert turn["result"]["stop_reason"] == "task_selection_required"
    with open_store(db) as store:
        sent = []
        def model(p):
            sent.append(json.dumps(p,ensure_ascii=False))
            return answer("复核范围")
        t = run_turn(store,"target",f"继续任务 #{first}",model,workspace=True,turn_id="pick")
        assert len(sent) == 1 and "已确认范围" in sent[0] and "等待复核" in sent[0]
        assert "另一项" not in sent[0]
        assert {"source":first,"role":"user","session":"s"} in t["result"]["context"]["history_sources"]
        change_access(store,"s","revoke")
        assert [r["id"] for r in checkpoint_options(store,"target")] == [other]
        assert not store.completed_turns("target",1,source=t["run_id"])
        save_checkpoint(store,"other",goal="另一项",source=other,constraints=[CONSTRAINT],next_step="完成",
                        state="done",base_version=1)
        assert checkpoint_options(store,"target") == []


def test_interrupted_or_timed_out_dispatch_is_visible_without_replay(tmp_path):
    db = tmp_path/"tasks.db"
    with open_store(db) as store:
        store.begin_turn("s","job","合成任务")
        for call_id in ("ok","missing","timeout"):
            store.append_turn_event("s","job","tool_dispatched",dict(tool="read",call_id=call_id))
            if call_id!="missing":
                store.append_turn_event("s","job","tool_result",dict(call_id=call_id,
                                         status="ok" if call_id=="ok" else "unknown"))
    with open_store(db) as store:
        assert {r["call_id"] for r in unresolved_calls(store,"s")} == {"missing","timeout"}
        assert not unresolved_calls(store,"other")
        assert run_turn(store,"s","合成任务",pytest.fail,turn_id="job")["status"] == "unfinished"


def test_numbered_resume_reads_only_latest_authorized_version(tmp_path):
    from evomind.context.checkpoint import resume_checkpoint

    with open_store(tmp_path / "many.db") as store:
        p = manage(store, "s", {"action": "create", "name": "多任务"})["id"]
        for name in ["s", "target", *(f"peer{i}" for i in range(12))]:
            store.note(name, "同一项目")
            manage(store, name, {"action": "move", "id": p})
            if name != "target":
                src = seed(store, name)
                save_checkpoint(store, name, goal=name, constraints=[CONSTRAINT], next_step=NEXT_STEP, source=src)
                if name == "s":
                    first = src
        latest = run_turn(store, "s", ORIGINAL, lambda _: answer("收到"), turn_id="later", window=0)["run_id"]
        change_access(store, "s", "grant")
        save(store, latest, base_version=1)
        statements = []
        store.db.set_trace_callback(statements.append)
        task = resume_checkpoint(store, "target", f"继续任务 #{first}")
        store.db.set_trace_callback(None)
        assert (task["id"], task["source"], task["version"]) == (first, latest, 2)
        assert sum("FROM usable_turns u" in q for q in statements) == 1
        assert resume_checkpoint(store, "target", f"继续任务 #{latest}")["status"] == "unavailable"
        change_access(store, "s", "revoke")
        assert resume_checkpoint(store, "target", f"继续任务 #{first}")["status"] == "unavailable"


def _tool_reply(name, **args):
    call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}}]}


@pytest.mark.parametrize("budget,verified", [(600, True), (150, False)])
def test_resume_prioritizes_all_exact_ranges_before_other_history(tmp_path, budget, verified):
    with open_store(tmp_path / "long.db") as store:
        set_mode(store, "review", "simple")
        run_turn(store, "s", "邻近内容" * 30, lambda _: answer("收到"), turn_id="neighbor", window=0)
        text = "引言" * 500 + CONSTRAINT + "甲" * 3000 + "保留索引。"
        source = run_turn(store, "s", text, lambda _: answer("收到"), turn_id="long", window=0)["run_id"]
        change_access(store, "s", "grant")
        save_checkpoint(store, "s", goal=GOAL, constraints=[CONSTRAINT, "冷备份", "保留索引"],
                        next_step=NEXT_STEP, source=source)
        effects = []
        tools = {"store_result": ToolSpec("value", lambda value: effects.append(value) or {"ok": True},
                                           "合成写入", permission="workspace_write")}
        replies = iter([_tool_reply("read_context", source=str(source)),
                        _tool_reply("store_result", value="ok"), answer("结束")])
        result = run_turn(store, "s", "继续任务", lambda _: next(replies), turn_id="resume", workspace=True,
                          window=0, budget=budget, task_tools=tools)["result"]
        assert result["context"]["checkpoint_verified"] is verified
        assert effects == (["ok"] if verified else [])
        if verified:
            items = result["history"][0]["reply"]["result"]["items"][:2]
            assert [i["text"] for i in items] == [CONSTRAINT, "保留索引"]
            assert all(i["text"] == text[i["start"]:i["end"]] for i in items)
        else:
            assert result["history"][1]["reply"]["result"]["error"] == "checkpoint_unverified"


def test_unrelated_excerpt_from_right_source_does_not_verify_constraints(tmp_path, monkeypatch):
    from evomind.memory import history
    monkeypatch.setattr(history, "configured_encoder", lambda: lambda q, texts: [float(q in t) for t in texts])
    with open_store(tmp_path / "partial.db") as store:
        set_mode(store, "review", "combined")
        text = "anchor " + "x" * 2500 + CONSTRAINT
        source = run_turn(store, "s", text, lambda _: answer("收到"), turn_id="long", window=0)["run_id"]
        change_access(store, "s", "grant")
        save(store, source)
        tools = {"run_probe": ToolSpec("value", pytest.fail, "仅检查授权", permission="workspace_exec")}
        replies = iter([_tool_reply("search_history", query="anchor"), _tool_reply("run_probe", value="no"),
                        answer("待核对")])
        result = run_turn(store, "s", "继续任务", lambda _: next(replies), turn_id="resume", workspace=True,
                          window=0, budget=4096, task_tools=tools)["result"]
        item = result["history"][0]["reply"]["result"]["items"][0]
        assert item["source"] == source and item["role"] == "user" and CONSTRAINT not in item["text"]
        assert result["history"][1]["reply"]["result"]["error"] == "checkpoint_unverified"
        assert result["context"]["checkpoint_verified"] is False


def test_repeated_range_read_does_not_spend_the_budget_again(tmp_path):
    from evomind.context.checkpoint import resume_checkpoint
    from evomind.memory.history import HistoryReader
    with open_store(tmp_path / "repeat.db") as store:
        set_mode(store, "review", "simple")
        source = run_turn(store, "s", "x" * 5000 + CONSTRAINT, lambda _: answer("收到"),
                          turn_id="long", window=0)["run_id"]
        change_access(store, "s", "grant")
        save(store, source)
        reader = HistoryReader(store, 4096, "s")
        reader.checkpoint = resume_checkpoint(store, "s", "继续任务")
        assert reader.neighbors(str(source))["items"][0]["text"] == CONSTRAINT
        remaining = reader.budget
        assert not reader.neighbors(str(source))["items"] and reader.budget == remaining


def test_new_checkpoint_after_readback_blocks_stale_write(tmp_path):
    with open_store(tmp_path / "changed.db") as store:
        source = seed(store)
        save(store, source)
        def provider(payload):
            last = payload["messages"][-1]
            if last["role"] != "tool":
                return _tool_reply("read_context", source=str(source))
            if last["tool_call_id"] == "read_context":
                save(store, source, goal="新目标", base_version=1)
                return _tool_reply("store_result", value="no")
            return answer("请重新恢复")
        tools = {"store_result": ToolSpec("value", pytest.fail, "仅检查授权", permission="workspace_write")}
        result = run_turn(store, "s", "继续任务", provider, turn_id="resume", workspace=True, window=0,
                          task_tools=tools)["result"]
        assert result["context"]["checkpoint_verified"]
        assert result["history"][1]["reply"]["result"]["error"] == "checkpoint_changed"
