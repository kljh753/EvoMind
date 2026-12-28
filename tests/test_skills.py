import json
import sqlite3
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import pytest

from evomind.core.chat import run_turn
from evomind.core.models import paper_author_script
from evomind.core.runtime import run
from evomind.tools.catalog import query_registry
from evomind.evaluation.skill_eval import evaluate
from evomind.skills.learning import compile_steps, extract_steps, learn, list_skills, load_skill
from evomind.skills.library import change_skill, library, skill_tool
from evomind.storage.store import open_store


def test_learn_verify_and_apply_from_cli_after_restart(tmp_path):
    def cli(*args):
        result = subprocess.run([sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(tmp_path / "db"),
                                 "--session", "demo", *args], capture_output=True, encoding="utf-8", check=True)
        return json.loads(result.stdout)
    demo = cli("project", "E17")
    skill = cli("learn", str(demo["id"]))
    assert cli("learn", str(demo["id"]))["id"] == skill["id"]
    assert len(cli("skills")) == 1 and skill["source_run"] == demo["id"]
    assert skill["steps"][-1][-1] == "previous.paper_id"
    assert len(skill["validation"]) == 3
    result = cli("project", "E17", "--use-skill")
    assert result["answer"] == "第一作者是林悦。" and result["skill_id"] == skill["id"]
    assert cli("history")[-1]["trace"]["skill_id"] == skill["id"]


def test_reject_failed_tampered_or_foreign_demonstration(tmp_path):
    with open_store(tmp_path / "db") as store:
        failed = store.save_run("a", "E99", run("E99", paper_author_script, registry=query_registry()))
        with pytest.raises(ValueError):
            learn(store, "a", failed)
        good = run("E17", paper_author_script, registry=query_registry())
        record = asdict(good)
        record["history"][-1]["reply"]["call_id"] = "stale"
        with pytest.raises(ValueError, match="pairing"):
            extract_steps("E17", record)
        n = store.save_run("a", "E17", good)
        with pytest.raises(ValueError, match="当前会话"):
            learn(store, "b", n)
        assert not list_skills(store, "a")
        s = learn(store, "a", n)
        reused = store.save_run("a", "E17", good, skill_id=s["id"])
        with pytest.raises(ValueError, match="独立示范"):
            learn(store, "a", reused)
        with pytest.raises(ValueError):
            load_skill(store, "b")
        store.db.execute("UPDATE skills SET definition='{}'")
        with pytest.raises(ValueError, match="摘要"):
            load_skill(store, "a")
        with pytest.raises(ValueError, match="未支持"):
            compile_steps([("send_message", "text", "task")])


def test_held_out_scoring_and_split_guard():
    path = Path(__file__).resolve().parents[1] / "benchmarks/skill-reuse-v1.json"
    raw = path.read_bytes()
    report = evaluate(raw)
    assert report["learned_vs"]["no_library"]["both_passed"] == 6
    assert report["learned_vs"]["static"]["net_gain"] == 0
    for group in report["groups"]:
        assert group["passed"] == group["total"] == 6 and group["tool_calls"] == 12
        assert all(all(c["checks"].values()) for c in group["cases"])
    data = json.loads(raw)
    data["cases"][0]["project"] = data["training"]["project"]
    with pytest.raises(ValueError, match="重合"):
        evaluate(json.dumps(data))


def test_chat_skill_menu_distinguishes_loading_execution_and_negative_control():
    path = Path(__file__).resolve().parents[1] / "benchmarks/skill-reuse-v1.json"
    report = evaluate(path.read_bytes(), runtime=True)["runtime"]
    assert report["scripted"] and report["paired"]["total"] == 6
    assert report["paired"]["both_passed"] == 6 and report["paired"]["net_gain"] == 0
    assert report["reads"] == dict(offered_not_read=["paper-only"], missed_reads=[], false_reads=[],
                                    gains_after_read=[], regressions_after_read=[])
    assert not any(r["offered"] or r["loaded"] for r in report["base"])
    rows = {r["id"]: r for r in report["candidate"]}
    assert rows["new-project"]["sequence_after_load"]
    assert rows["unknown-project"]["loaded"] and not rows["unknown-project"]["sequence_after_load"]
    assert rows["paper-only"]["offered"] and not rows["paper-only"]["loaded"]
    assert rows["paper-only"]["tools"] == ["get_project"]
    base, candidate = report["totals"]["base"], report["totals"]["candidate"]
    assert candidate["loaded"] == candidate["tools"] - base["tools"] == 5
    assert candidate["requests"] - base["requests"] == 5
    assert candidate["estimated_input"] > base["estimated_input"]


def test_v3_upgrade_preserves_legacy_evidence_and_skill_source(tmp_path):
    path = tmp_path / "existing.db"
    with open_store(path) as store:
        goal = store.remember("s", "学习方向", "索引", "plan")
        note = store.note("s", "索引笔记。")
        demo = store.save_run("s", "E17", run("E17", paper_author_script, registry=query_registry()))
    with sqlite3.connect(path) as db:
        db.execute("""INSERT INTO exploration_reads(goal_id,note_id,run_id,status,quote)
            VALUES (?,?,?,?,?)""", (goal, note, demo, "matched", "索引笔记。"))
        db.execute("DROP TABLE inbox")
        db.execute("DROP TABLE research_jobs")
        db.execute("DROP TABLE research_watches")
        db.execute("DROP TABLE memory_reviews")
        db.execute("DROP TABLE turns")
        db.execute("DROP TABLE skills")
        db.execute("PRAGMA user_version=3")
    with open_store(path) as store:
        evidence = store.db.execute("SELECT goal_id,note_id,run_id,quote FROM exploration_reads").fetchone()
        assert tuple(evidence) == (goal, note, demo, "索引笔记。")
        assert not store.db.execute("PRAGMA foreign_key_check").fetchall()
        assert learn(store, "s", demo)["source_run"] == demo


def test_inspector_compares_versions_and_restores_historical_tool_requirements(tmp_path):
    path = tmp_path / "methods.db"
    reply = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "已核对。"}}]}
    with open_store(path) as store:
        turn = run_turn(store, "demo", "核对来源", lambda _: reply, turn_id=str(uuid4()), workspace=True)
        original = dict(name="来源核对", terms="来源核对", steps="列出来源\n检查页码", conditions="报告", notes="保留页码")
        created = change_skill(store, "demo", dict(action="extract", source=turn["run_id"], **original))
        skill_id = created["id"]
        change_skill(store, "demo", dict(id=skill_id, version=1, action="enable"))
        change_skill(store, "demo", dict(original, id=skill_id, version=1, action="edit",
                                       steps="列出来源\n复核日期", notes="保留日期"))
        # Simulate an existing later version recorded with a different tool requirement.
        with store.write_transaction():
            store.db.execute("UPDATE method_versions SET tools=? WHERE method=? AND version=2",
                             (json.dumps(["read_file"]), skill_id))

    with open_store(path) as store:
        (current,) = library(store)
        latest, first = current["versions"]
        assert first["comparison"] is None
        assert latest["comparison"] == {
            "base_version": 1,
            "fields": [
                {"field": "notes", "before": "保留页码", "after": "保留日期"},
                {"field": "tools", "before": [], "after": ["read_file"]},
            ],
            "steps_diff": "--- v1\n+++ v2\n@@ -1,2 +1,2 @@\n 列出来源\n-检查页码\n+复核日期",
        }
        assert first["metadata"]["validation"] == "人工提交，待独立验证"
        change_skill(store, "demo", dict(id=skill_id, version=2, action="restore", target=1, notes="额外覆盖"))

    with open_store(path) as store:
        (current,) = library(store)
        restored, second, first = current["versions"]
        assert (current["id"], current["source"], current["state"]) == (skill_id, turn["run_id"], "candidate")
        assert restored["version"] == 3 and restored["metadata"]["restored_from"] == 1
        assert restored["metadata"]["validation"] == "待独立验证"
        assert restored["metadata"]["notes"] == "保留页码"
        assert restored["tools"] == first["tools"] == "[]" and json.loads(second["tools"]) == ["read_file"]
        assert restored["comparison"]["base_version"] == 2
        assert restored["steps"] == first["steps"] == original["steps"]
        active = skill_tool(store, original["terms"], {}, {})["read_skill"].handler(str(skill_id))
        assert active["version"] == 1 and active["steps"] == original["steps"]
        change_skill(store, "demo", dict(id=skill_id, version=3, action="enable"))
        assert skill_tool(store, original["terms"], {}, {})["read_skill"].handler(str(skill_id))["version"] == 3
