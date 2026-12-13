import json
import sqlite3

import pytest

from evomind.core.chat import run_turn
from evomind.context.builder import session_context
from evomind.memory.review import reviews
from evomind.storage.store import open_store


def candidate_turn(store, turn_id, text, items, *, auto=False, session="A"):
    contents = iter(["答复已保存", json.dumps({"candidates": items})])
    def complete(_):
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": next(contents)}}]}
    return run_turn(store, session, text, complete, turn_id=turn_id, memory_candidates=True, auto_memory=auto)


def respond(store, turn_id, text, session="A"):
    return run_turn(store, session, text, pytest.fail, turn_id=turn_id)


def item(topic, value, quote, kind="plan"):
    return dict(type=kind, topic=topic, value=value, quote=quote)


def test_multiple_review_correct_reject_and_restart(tmp_path):
    path = tmp_path / "db"
    a, b = "我这学期研究检索。", "我偏好短文。"
    with open_store(path) as store:
        candidate_turn(store, "first", a + b, [item("方向", "检索", a), item("文体", "短文", b, "preference")])
        x, y = reviews(store, "A", pending=True)
        assert "第" in respond(store, "unclear", "确认记住")["result"]["text"]
        assert "没有匹配" in respond(store, "isolated", f"确认记住第{x['id']}条", "B")["result"]["text"]
        assert not store.current()
        respond(store, "reject", f"不用记第{y['id']}条")
        corrected = respond(store, "correct", "把这条改为医学检索。")
        assert "医学检索" in corrected["result"]["text"]
    with open_store(path) as store:
        assert respond(store, "correct", "把这条改为医学检索。") == corrected
        assert [r["status"] for r in reviews(store, "A", source_turn="first")] == ["corrected", "rejected"]
        assert len(store.versions("方向")) == 1
        fact, = session_context(store, "B", "方向", conversation=True).memory.facts
        assert (fact["value"], fact["source_turn"], fact["session"]) == ("医学检索", "correct", "A")


def test_auto_policy_and_conflicting_version(tmp_path):
    with open_store(tmp_path / "db") as store:
        for i, value in enumerate(("检索", "表示学习")):
            quote = f"我的研究方向是{value}。"
            candidate_turn(store, str(i), quote, [item("研究方向", value, quote)], auto=True)
        auto, pending = reviews(store, "A")
        assert (auto["status"], pending["status"], pending["previous_value"]) == ("automatic", "pending", "检索")
        respond(store, "accept", "确认记住")
        assert [r["value"] for r in store.versions("研究方向")] == ["检索", "表示学习"]
        assert reviews(store, "A")[1]["decision_turn"] == "accept"
        text = "我的计划是可能学摄影。"
        candidate_turn(store, "maybe", text, [item("计划", "可能学摄影", text)], auto=True)
        assert reviews(store, "A", pending=True)[0]["source_turn"] == "maybe"


def test_stale_forget_and_transaction_rollback(tmp_path):
    with open_store(tmp_path / "db") as store:
        text = "我想长期阅读。"
        candidate = item("计划", "长期阅读", text)
        candidate_turn(store, "first", text, [candidate])
        store.remember("B", "计划", "独立纠正", "plan")
        assert "版本" in respond(store, "accept", "确认记住")["result"]["text"]
        assert store.current()[0]["value"] == "独立纠正" and reviews(store, "A")[0]["status"] == "obsolete"
        candidate_turn(store, "second", text, [candidate])
        store.db.execute("""CREATE TRIGGER fail_decision BEFORE UPDATE OF run_id ON turns
                            BEGIN SELECT RAISE(ABORT,'test rollback'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="rollback"):
            respond(store, "interrupted", "确认记住")
        assert len(store.versions("计划")) == 1 and len(reviews(store, "A", pending=True)) == 1
        store.forget("计划")
        assert not reviews(store, "A", pending=True) and not store.current()


def test_v6_candidates_backfilled_once(tmp_path):
    path = tmp_path / "db"
    with open_store(path) as store:
        text = "我的偏好是短文。"
        candidate_turn(store, "old", text, [item("偏好", "短文", text, "preference")])
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE inbox")
        db.execute("DROP TABLE research_jobs")
        db.execute("DROP TABLE research_watches")
        db.execute("DROP TABLE memory_reviews")
        db.execute("PRAGMA user_version=6")
    with open_store(path) as store:
        assert len(reviews(store, "A", pending=True)) == 1
        respond(store, "ok", "确认记住")
    with open_store(path) as store:
        assert len(reviews(store, "A")) == len(store.versions("偏好")) == 1


def test_reviewed_goal_classified_as_fact_remains_available_without_other_facts(tmp_path):
    with open_store(tmp_path / "db") as store:
        for topic, value in (("职业目标", "做档案员"), ("通勤方式", "步行")):
            quote = f"我的{topic}是{value}。"
            candidate_turn(store, topic, quote, [item(topic, value, quote, "fact")])
            respond(store, "同意" + topic, "确认记住")
        store.remember("A", "他人目标", "干扰项", "fact")
        facts = session_context(store, "B", "接下来呢？", conversation=True).memory.facts
        assert [f["value"] for f in facts] == ["做档案员"]
        store.remember("A", "学习方式", "先做实验", "preference")
        facts = session_context(store, "B", "按职业目标和我的习惯该怎样学习？", conversation=True).memory.facts
        assert [f["value"] for f in facts] == ["做档案员", "先做实验"]
