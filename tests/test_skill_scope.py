import json
import subprocess
import sys

import pytest

from evomind.core.chat import run_turn
from evomind.memory.history import change_access
from evomind.skills.library import change_skill, library, skill_tool
from evomind.storage.projects import manage
from evomind.storage.store import open_store


def seed(store, session="a"):
    reply = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "收到"}}]}
    turn = run_turn(store, session, "处理样本", lambda _: reply, turn_id="example", workspace=True)
    created = change_skill(store, session, dict(action="extract", source=turn["run_id"], name="核对票据",
                                                terms="核对", steps="核对票号"))
    change_skill(store, session, dict(id=created["id"], version=1, action="enable"))
    return created["id"], turn["run_id"]


def test_skill_scope_protects_offers_reads_and_write_operations(tmp_path):
    db = tmp_path / "scope.db"
    with open_store(db) as store:
        pid = manage(store, "a", {"action": "create", "name": "ticket"})["id"]
        for session in ("a", "b"):
            store.note(session, "准备")
            manage(store, session, {"action": "move", "id": pid})
        mid, source = seed(store)
        assert not skill_tool(store, "核对", {}, {}, session="other")
        assert not library(store, "other")
        with pytest.raises(ValueError):
            change_skill(store, "other", dict(id=mid, version=1, action="disable"))
        op = skill_tool(store, "核对", {}, {}, session="b")["read_skill"]
        manage(store, "b", {"action": "move", "id": None})
        assert op.handler(str(mid))["error"] == "skill_unavailable"
        manage(store, "a", {"action": "move", "id": None})
        assert not skill_tool(store, "核对", {}, {}, session="a")
        assert not library(store, "a")
    with open_store(db) as store:
        assert not library(store, "a")
        assert store.db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_pending_edit_and_rejection_keep_active_version_and_blocked_sources_do_not_load(tmp_path):
    db = tmp_path / "pending.db"
    with open_store(db) as store:
        mid, source = seed(store)
        change_skill(store, "a", dict(id=mid, version=1, action="edit", name="修订", terms="核对", steps="未审核"))
    with open_store(db) as store:
        row, = library(store, "b")
        assert row["version"] == 2 and row["active_version"] == 1 and row["state"] == "candidate"
        assert skill_tool(store, "核对", {}, {}, session="b")["read_skill"].handler(str(mid))["steps"] == "核对票号"
        change_skill(store, "a", dict(id=mid, version=2, action="reject"))
        assert library(store, "a")[0]["active_version"] == 1
        assert skill_tool(store, "核对", {}, {}, session="a")["read_skill"].handler(str(mid))["version"] == 1
        with pytest.raises(ValueError):
            change_skill(store, "a", dict(id=mid, version=2, action="enable"))
        op = skill_tool(store, "核对", {}, {}, session="b")["read_skill"]
        change_access(store, "a", "block", source)
        assert op.handler(str(mid))["error"] == "skill_unavailable"
        assert not skill_tool(store, "核对", {}, {}, session="b")
    result = subprocess.check_output([sys.executable, "-B", "-X", "utf8", "-m", "evomind",
                                      "--db", str(db), "--session", "a", "skills"], encoding="utf8")
    assert json.loads(result)[0]["active_version"] == 1


def test_library_streams_old_and_multi_skill_receipts_once(tmp_path):
    from evomind.core.chat import ChatRunResult
    from evomind.skills.library import uses

    with open_store(tmp_path / "usage.db") as store:
        first, _ = seed(store, "a")
        second, _ = seed(store, "b")
        primary = {"id": first, "version": 1}
        other = {"id": second, "version": 1}
        for key, extra in (("old", {}), ("multi", {"used_skills": [primary, other, other]})):
            store.begin_turn("a", key, "只读任务")
            store.finish_turn("a", key, ChatRunResult("完成", "final_answer", [], [],
                              {"used_skill": primary, **extra}))
        run = store.turn("a", "multi")["run_id"]
        change_skill(store, "a", dict(action="feedback", id=first, version=1, run=run, note="仅第一项"))
        queries = []
        store.db.set_trace_callback(queries.append)
        items = {r["id"]: r["uses"] for r in library(store, "a")}
        store.db.set_trace_callback(None)
        assert sum("JOIN method_feedback" in q for q in queries) == 1
        assert items[first] == uses(store, first)
        assert [r["id"] for r in items[first]] == [run, store.turn("a", "old")["run_id"]]
        assert [r["feedback"] for r in items[first]] == ["仅第一项", None]
        assert len(items[second]) == 1 and items[second][0]["feedback"] is None
        assert items[second][0]["version"] == 1 and items[second][0]["outcome"] == "final_answer"
