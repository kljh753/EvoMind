import json
import sqlite3
from dataclasses import replace
from threading import Event

import pytest

from evomind.__main__ import main
from evomind.core.chat import run_turn
from evomind.core.models import ModelCancelled
from evomind.llm.deepseek_client import DeepSeekClient
from evomind.memory.history import change_access
from evomind.storage.store import open_store
from evomind.tools.files import LocalFiles
from evomind.tools.spec import ToolSpec


def tool_call(identifier, name, **arguments):
    return {"id": identifier, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def reply(*calls):
    message = {"role": "assistant", "tool_calls": list(calls)} if calls else {
        "role": "assistant", "content": "读取结束"}
    return {"choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": message}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 12}}


def kinds(events):
    return [event["kind"] for event in events]


def test_terminal_decision_commits_with_answer_and_rolls_back_on_storage_failure(tmp_path):
    with open_store(tmp_path/"terminal.db") as store:
        sql = []
        store.db.set_trace_callback(sql.append)
        turn = run_turn(store,"s","核对",lambda _:reply(),turn_id="done",workspace=True)
        store.db.set_trace_callback(None)
        assert turn["status"] == "completed"
        marker = next(i for i,q in enumerate(sql) if "'model_action'" in q)
        finish = next(i for i,q in enumerate(sql) if "'turn_finished'" in q)
        assert marker < finish and "COMMIT" not in sql[marker:finish] and sql[finish+1] == "COMMIT"
        with store.db:
            store.db.execute("""CREATE TRIGGER fail_finish BEFORE INSERT ON turn_events
                WHEN NEW.kind='turn_finished' BEGIN SELECT RAISE(ABORT,'simulated failure'); END""")
        with pytest.raises(sqlite3.IntegrityError,match="simulated failure"):
            run_turn(store,"s","核对",lambda _:reply(),turn_id="partial",workspace=True)
        assert store.turn("s","partial")["status"] == "unfinished"
        assert kinds(store.turn_events("s","partial")) == ["user_input","model_request","model_action"]
        assert store.db.execute("SELECT count(*) FROM events WHERE kind='run'").fetchone()[0] == 1


def test_read_only_tool_is_visible_before_finish(tmp_path, capsys):
    path = tmp_path / "turn.sqlite3"
    (tmp_path / "README.md").write_text("synthetic evidence", encoding="utf-8")
    native_read = LocalFiles(tmp_path).registry()["read_file"]
    observed = {}

    def read(**kwargs):
        with open_store(path) as reader:
            observed["dispatch"] = reader.turn_events("owner", "job")
            duplicate = run_turn(reader, "owner", "read", pytest.fail, turn_id="job")
            assert duplicate["status"] == "unfinished"
        return native_read.handler(**kwargs)

    def post(_, wire):
        messages = json.loads(wire)["messages"]
        with open_store(path) as reader:
            if not any(message["role"] == "tool" for message in messages):
                observed["first_request"] = reader.turn_events("owner", "job")
                assert reader.turn("owner", "job")["user_text"] == "read"
                assert reader.db.execute("SELECT status FROM model_requests").fetchone()[0] == "reserved"
                return reply(tool_call("provider-1", "read_file", path="README.md"))
            observed["second_request"] = reader.turn_events("owner", "job")
            assert reader.turn("owner", "job")["run_id"] is None
            sent_result = next(message for message in messages if message["role"] == "tool")
            assert sent_result["tool_call_id"] == "provider-1"
            assert json.loads(sent_result["content"]) == observed["second_request"][-2]["payload"]["result"]
            return reply()

    with open_store(path) as writer:
        client = DeepSeekClient(writer, "test", post=post)
        statements = []
        writer.db.set_trace_callback(statements.append)
        turn = run_turn(writer, "owner", "read",
                        lambda payload: client.complete(payload, session="owner", turn_id="job"),
                        turn_id="job", task_tools={"read_file": replace(native_read, handler=read, timeout=None)})
        writer.db.set_trace_callback(None)
        writes = [q for q in statements if q.startswith(("INSERT INTO turn_events", "COMMIT"))]
        first = next(i for i, q in enumerate(writes) if "'model_action'" in q)
        assert "'tool_dispatched'" in writes[first+1] and writes[first+2] == "COMMIT"
        assert turn["status"] == "completed"
        assert run_turn(writer, "owner", "read", pytest.fail, turn_id="job") == turn
        assert writer.db.execute("SELECT COUNT(*) FROM model_requests WHERE status='settled'").fetchone()[0] == 2

    assert main(["--db", str(path), "--session", "owner", "turn", "job", "--events"]) == 0
    events = json.loads(capsys.readouterr().out)
    assert kinds(observed["first_request"]) == ["user_input", "model_request"]
    assert kinds(observed["dispatch"]) == ["user_input", "model_request", "model_action", "tool_dispatched"]
    assert kinds(observed["second_request"]) == [*kinds(observed["dispatch"]), "tool_result", "model_request"]
    assert kinds(events) == [*kinds(observed["second_request"]), "model_action", "turn_finished"]
    tool_result = events[4]["payload"]
    exchange = turn["result"]["history"][0]
    assert tool_result["status"] == "ok"
    assert "synthetic evidence" in tool_result["result"]["text"]
    assert tool_result["result"] == exchange["reply"]["result"]
    assert tool_result["call_id"] == tool_result["received_id"] == exchange["call"]["call_id"]
    assert tool_result["elapsed_ms"] == turn["result"]["trace"][0]["elapsed_ms"]
    assert events[-1]["payload"] == {"run_id": turn["run_id"], "stop_reason": "final_answer"}


@pytest.mark.parametrize("stop", ["cancel", "budget", "interrupt"])
def test_read_action_survives_a_pre_dispatch_stop(tmp_path, stop):
    path = tmp_path / "stop.db"
    tools = {"read": ToolSpec("query", pytest.fail, "fixture", permission="local_read", artifact_scope="scope")}
    def check():
        assert not writer.db.in_transaction
        if stop == "interrupt":
            raise SystemExit(19)
        if stop == "cancel":
            raise ModelCancelled("取消")
    def ask():
        return run_turn(writer, "owner", "read", lambda _: reply(tool_call("c", "read", query="x")),
                        turn_id="t", task_tools=tools, check_cancelled=check, max_tool_calls=0)

    with open_store(path) as writer:
        if stop == "interrupt":
            with pytest.raises(SystemExit):
                ask()
        else:
            reason = "user_cancelled" if stop == "cancel" else "tool_budget_exhausted"
            assert ask()["result"]["stop_reason"] == reason
    with open_store(path) as reopened:
        events = reopened.turn_events("owner", "t")
        tail = [] if stop == "interrupt" else ["tool_not_dispatched","turn_finished"]
        assert kinds(events) == ["user_input","model_request","model_action",*tail]
        assert events[2]["payload"]["calls"] == [{"provider_call_id":"c","tool":"read"}]


def test_interrupted_batch_preserves_action_and_unknown_dispatch(tmp_path):
    path = tmp_path / "interrupted.sqlite3"

    def interrupt(query):
        raise SystemExit(19)

    tools = {"read": ToolSpec("query", interrupt, "fixture")}
    batch = reply(tool_call("one", "read", query="first"), tool_call("two", "read", query="second"))
    with open_store(path) as writer, pytest.raises(SystemExit, match="19"):
        run_turn(writer, "owner", "batch", lambda _: batch, turn_id="t", task_tools=tools)

    with open_store(path) as reopened:
        turn = run_turn(reopened, "owner", "batch", pytest.fail, turn_id="t")
        events = reopened.turn_events("owner", "t")
        assert turn["status"] == "unfinished"
        assert kinds(events) == ["user_input", "model_request", "model_action", "tool_dispatched"]
        assert events[2]["payload"]["calls"] == [
            {"provider_call_id": "one", "tool": "read"}, {"provider_call_id": "two", "tool": "read"}]
        assert events[3]["payload"]["provider_call_id"] == "one"


def test_budget_stop_and_failed_tool_receipt_are_distinct(tmp_path):
    path = tmp_path / "failure.sqlite3"

    def fail(query):
        raise RuntimeError("private transport fixture")

    registry = {"read": ToolSpec("query", fail, "fixture")}
    action = reply(tool_call("p", "read", query="doc"))
    with open_store(path) as store:
        exhausted = run_turn(store, "s", "budget", lambda _: action, turn_id="zero",
                             max_tool_calls=0, task_tools=registry)
        no_dispatch = store.turn_events("s", "zero")
        assert kinds(no_dispatch)[-2:] == ["tool_not_dispatched", "turn_finished"]
        assert no_dispatch[-2]["payload"]["reason"] == exhausted["result"]["stop_reason"]
        replies = iter([action, reply()])
        failed = run_turn(store, "s", "failed tool", lambda _: next(replies), turn_id="failed", task_tools=registry)
        events = store.turn_events("s", "failed")
        assert events[4]["payload"]["status"] == "error"
        assert events[4]["payload"]["result"] == failed["result"]["history"][0]["reply"]["result"]
        assert "private transport fixture" not in json.dumps(events)


def test_timeout_receipt_preserves_unknown_outcome(tmp_path):
    release = Event()
    returned = Event()

    def wait(query):
        release.wait()
        returned.set()
        return {"data": query}

    action = reply(tool_call("p", "wait", query="example"))
    try:
        with open_store(tmp_path / "timeout.sqlite3") as store:
            replies = iter([action, reply()])
            task_tools = {"wait": ToolSpec("query", wait, "fixture", timeout=.02)}
            turn = run_turn(store, "s", "timeout", lambda _: next(replies), turn_id="t", task_tools=task_tools)
            result = store.turn_events("s", "t")[4]["payload"]
            assert result["status"] == "unknown"
            assert result["result"]["error"] == "tool_timeout"
            assert result["result"] == turn["result"]["history"][0]["reply"]["result"]
            assert not returned.is_set()
    finally:
        release.set()


def test_legacy_v22_and_scope_revocation(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with open_store(path) as store:
        old = run_turn(store, "owner", "existing", lambda _: reply(), turn_id="old")
        change_access(store, "owner", "grant")
    with sqlite3.connect(path) as legacy:
        legacy.execute("DROP TABLE turn_events")
    with open_store(path) as store:
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 22
        assert store.turn("owner", "old") == old
        assert store.turn_events("owner", "old") == []
        assert store.db.execute("SELECT through_id FROM history_grants WHERE session='owner'").fetchone()[0] == old["run_id"]
        run_turn(store, "owner", "new", lambda _: reply(), turn_id="new")
        change_access(store, "owner", "grant")
        assert store.turn_events("other", "new") == []
        change_access(store, "owner", "revoke")
        assert store.turn_events("owner", "new")[2]["payload"] is None
        run_id = store.turn("owner", "new")["run_id"]
        change_access(store, "owner", "block", run_id)
        assert store.turn_events("owner", "new") == []
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []
