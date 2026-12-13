import json
import sqlite3

from evomind.core.chat import run_turn
from evomind.memory.center import change_memory, overview, set_mode
from evomind.memory.evidence import resolve_evidence
from evomind.memory.history import change_access
from evomind.memory.notes import markdown_views
from evomind.memory.policy import search_current
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


def answer(text="收到"):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def call():
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
        {"id": "one", "type": "function", "function": {"name": "read", "arguments": '{"query":"x"}'}}
    ]}}]}


def project(store, session, name):
    store.note(session, "登记")
    identifier = manage(store, session, {"action": "create", "name": name})["id"]
    manage(store, session, {"action": "move", "id": identifier})
    return identifier


def test_same_topic_projects_and_move(tmp_path):
    with open_store(tmp_path / "scope.db") as store:
        a = project(store, "a", "甲")
        b = project(store, "b", "乙")
        first = store.remember("a", "数据库", "SQLite", "fact")
        other = store.remember("b", "数据库", "Postgres", "fact")
        latest = store.remember("a", "数据库", "DuckDB", "fact")
        assert [r["id"] for r in search_current(store, "数据库", scope="a")] == [latest]
        assert [r["id"] for r in search_current(store, "数据库", scope="b")] == [other]
        manage(store, "a", {"action": "move", "id": b})
        assert [r["id"] for r in search_current(store, "数据库", scope="a")] == [other]
        assert [r["id"] for r in store.versions("数据库", scope=f"project:{a}")] == [first, latest]
        change_memory(store, "a", {"action": "forget", "version": latest, "topic": "数据库"})
        assert [r["id"] for r in store.current(scope="b", agent_use=True)] == [other]


def test_correction_blocks_inflight_and_stale_dialogue(tmp_path):
    path = tmp_path / "revision.db"
    with open_store(path) as store:
        old = store.remember("a", "数据库", "旧数据库值", "fact")
        run_turn(store, "a", "数据库", lambda _: answer("推荐旧数据库值"), turn_id="past")
        sent = []

        def read(query):
            with open_store(path) as other:
                change_memory(other, "a", {"action": "correct", "version": old, "topic": "数据库", "value": "新版数据库值"})
            return {"data": query}

        result = run_turn(store, "a", "数据库", lambda payload: sent.append(payload) or call(), turn_id="inflight",
                          task_tools={"read": ToolSpec("query", read, "fixture")})
        assert len(sent) == 1 and result["result"]["stop_reason"] == "model_protocol_error"
        sent.clear()
        run_turn(store, "a", "数据库", lambda payload: sent.append(payload) or answer(), turn_id="next")
        wire = json.dumps(sent, ensure_ascii=False)
        assert "新版数据库值" in wire and "旧数据库值" not in wire
        assert resolve_evidence(store, "a", {"version": old}) is None


def test_simple_semantic_decisions_and_conditions(tmp_path):
    with open_store(tmp_path / "writer.db") as store:
        set_mode(store, "auto", "simple")

        def extract(turn_id, text, value, decision, condition=None):
            item = dict(type="preference", topic="配色", value=value, quote=text, decision=decision)
            if condition:
                item["condition"] = condition
            return run_turn(store, "a", text, lambda p: answer(json.dumps({"candidates": [item]})
                            if "response_format" in p else "收到"), turn_id=turn_id, workspace=True)

        extract("regular", "我偏爱蓝色界面。", "蓝色", "ADD")
        extract("condition", "做演示时我偏爱黑色界面。", "黑色", "ADD", "做演示时")
        extract("temporary", "今天我只用绿色。", "绿色", "UPDATE")
        extract("duplicate", "我偏爱蓝色界面。", "蓝色", "NOOP")
        extract("pending", "我的同主题偏好是灰色。", "灰色", "PENDING")
        data = overview(store, "off", "a")
        assert data["counts"]["preference"] == 2 and data["counts"]["pending"] == 1
        assert {item["value"] for item in search_current(store, "配色", scope="a")} == {"蓝色"}
        assert {item["value"] for item in search_current(store, "做演示时的配色", scope="a")} == {"蓝色", "黑色"}
        assert "蓝色" in markdown_views(store, "a")["preferences.md"]
        assert "黑色" not in markdown_views(store, "a")["preferences.md"]
        old = next(r for r in data["memories"] if not r["condition"])
        extract("changed", "我现在更偏爱白色界面。", "白色", "UPDATE")
        assert {item["value"] for item in search_current(store, "配色", scope="a")} == {"白色"}
        assert resolve_evidence(store, "a", {"version": old["id"]}) is None
        assert resolve_evidence(store, "a", {"kind": "user", "turn_id": "regular"}) is None


def test_evidence_types_old_keys_and_revocation(tmp_path):
    path = tmp_path / "evidence.db"
    with open_store(path) as store:
        set_mode(store, "review", "simple")
        replies = iter([call(), answer("工具获得结果。")])
        turn = run_turn(store, "a", "项目证据", lambda _: next(replies), turn_id="read",
                        task_tools={"read": ToolSpec("query", lambda query: {"data": query}, "fixture")})
        source = turn["run_id"]
        refs = {"source": source, "role": "user"}
        receipt = next(row for row in store.turn_events("a", "read") if row["kind"] == "tool_result")
        tool = {"kind": "tool", "run_id": source, "event_id": receipt["id"]}
        assert resolve_evidence(store, "a", refs)["text"] == "项目证据"
        assert resolve_evidence(store, "a", {**refs, "role": "assistant"})["text"] == "工具获得结果。"
        assert resolve_evidence(store, "a", tool)["value"] == {"data": "x"}
        assert resolve_evidence(store, "a", {"kind": "tool", "run_id": source, "index": 0})["value"] == {"data": "x"}
        change_access(store, "a", "grant")
        assert resolve_evidence(store, "peer", refs)["text"] == "项目证据"
        assert resolve_evidence(store, "peer", tool) is None
        text = "我从复盘得到的经验是先写断言。"
        item = {"type": "experience", "topic": "回归经验", "quote": text, "value": "先写断言", "decision": "ADD"}
        run_turn(store, "a", text, lambda p: answer(json.dumps({"candidates": [item]})
                 if "response_format" in p else "收到"), turn_id="experience", workspace=True)
        run_turn(store, "a", "确认记住", None, turn_id="approve", workspace=True)
        version = store.current(scope="a", agent_use=True)[0]["id"]
        assert resolve_evidence(store, "a", {"version": version})["evidence"]["turn_id"] == "experience"
        assert "先写断言" in markdown_views(store, "a")["MEMORY.md"]
        change_access(store, "a", "revoke")
        assert resolve_evidence(store, "peer", refs) is None
        assert resolve_evidence(store, "a", tool) is None
        assert resolve_evidence(store, "a", {"version": version}) is None
        assert "先写断言" not in markdown_views(store, "a")["MEMORY.md"]
        assert overview(store, "off", "a")["counts"]["invalidated"] == 1


def test_v22_companion_init_preserves_legacy_plan(tmp_path):
    path = tmp_path / "legacy.db"
    with open_store(path) as store:
        project(store, "a", "本机项目")
        version = store.remember("a", "旧计划", "下一次阅读", "plan")
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE memory_identity")
    with open_store(path) as store:
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 22
        assert store.current(scope="a")[0]["id"] == version
        assert store.current(scope="a")[0]["memory_type"] == "plan"
        assert "下一次阅读" not in markdown_views(store, "a")["MEMORY.md"]
        assert not store.db.execute("PRAGMA foreign_key_check").fetchall()
