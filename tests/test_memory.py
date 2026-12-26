import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Barrier

import pytest

from evomind.llm.chat_adapter import ChatAdapter
from evomind.core.chat import chat, run_with_context
from evomind.context.builder import build_context, session_context
from evomind.core.runtime import run
from evomind.storage.store import open_store
from evomind.evaluation.memory_eval import evaluate


def test_separate_processes_preserve_sessions_and_trace(tmp_path):
    db = tmp_path / "state.sqlite3"

    def cli(session, *args):
        cmd = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(db), "--session", session, *args]
        output = subprocess.check_output(cmd, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8")
        return json.loads(output)

    cli("reading", "project", "E17")
    source = cli("reading", "remember", "阅读重点", "ReAct", "--type", "plan")
    cli("work", "note", "只在 work 可见")
    assert cli("work", "sessions") == ["reading", "work"]
    reading = cli("reading", "history")
    assert reading[0]["trace"]["history"][1]["reply"]["result"] == {"first_author": "林悦"}
    assert [r["subject"] for r in cli("work", "history")] == ["只在 work 可见"]
    found = cli("work", "ask", "我目前的阅读重点是什么？", "--explain")
    assert found["facts"][0]["id"] == source["source_id"]
    assert found["facts"][0]["session"] == "reading"
    assert cli("work", "ask", "阅读重点", "--mode", "window", "--explain")["facts"] == []
    assert cli("work", "memories", "react")[0]["subject"] == "阅读重点"


def test_update_as_of_and_forget_across_restart(tmp_path):
    db = tmp_path / "state.sqlite3"
    with open_store(db, clock=lambda: datetime.fromisoformat("2025-01-01T00:00:00+00:00")) as store:
        first = store.remember("s1", " Reading ", "ReAct", "plan")
        assert store.remember("s1", "Ｒｅａｄｉｎｇ", "ReAct", "plan") == first
        original = store.versions("reading")[0]
    with open_store(db) as store:
        later = store.remember("s2", "reading", "LongMemEval", "plan")
        assert original["session"] == "s1" and later > first
    with open_store(db) as store:
        assert [r["value"] for r in store.versions("reading")] == ["ReAct", "LongMemEval"]
        assert build_context(store, "s3", "reading").facts[0]["id"] == later
        assert build_context(store, "s3", "reading", at="2025-01-02T08:00:00+08:00").facts[0]["id"] == first
        assert store.forget("reading") == 2
    with open_store(db) as store:
        assert store.versions("reading") == store.history("s1") == []
        assert build_context(store, "s3", "reading", at="2025-01-02T00:00:00Z").facts == ()
        assert store.forget("reading") == 0


def test_concurrent_identical_updates_are_idempotent(tmp_path):
    db = tmp_path / "state.sqlite3"
    ready = Barrier(2)

    def write(session):
        with open_store(db) as store:
            ready.wait(timeout=10)
            return store.remember(session, "编辑器", "VS Code", "preference")

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(write, ["a", "b"]))
    assert ids[0] == ids[1]
    with open_store(db) as store:
        assert len(store.versions("编辑器")) == 1


def test_explicit_chat_statements_do_not_promote_inference(tmp_path):
    with open_store(tmp_path / "state.sqlite3") as store:
        assert chat(store, "a", "我可能对论文感兴趣") == "证据不足。"
        assert "例如" in chat(store, "a", "请记住这件事")
        assert store.current() == []
        chat(store, "a", "记住计划：阅读重点=ReAct")
        chat(store, "b", "纠正计划：阅读重点=LongMemEval")
        assert "LongMemEval" in chat(store, "c", "阅读重点是什么？")
        assert len(store.versions("阅读重点")) == 2


def test_context_budget_and_adapter_entry(tmp_path):
    with open_store(tmp_path / "state.sqlite3") as store:
        store.note("a", "我也许喜欢 Rust")
        assert build_context(store, "a", "Rust").facts == ()
        store.remember("a", "开发语言", "Python", "preference")
        full = build_context(store, "b", "开发语言")
        fits = build_context(store, "b", "开发语言", budget=full.size)
        short = build_context(store, "b", "开发语言", budget=full.size - 1)
        assert fits == full and short.facts == () and short.omitted == 1 and short.size == 0
        with pytest.raises(ValueError, match="时区"):
            build_context(store, "b", "开发语言", at="2026-01-01")

    def complete(payload):
        evidence, question = payload["messages"]
        assert evidence["role"] == "user" and question["content"] == "开发语言"
        fact = json.loads(evidence["content"].split("\n", 1)[1])
        return {"choices": [{"message": {"role": "assistant", "content": fact["value"]}, "finish_reason": "stop"}]}

    assert run("开发语言", ChatAdapter(complete, memory_evidence=full.evidence)).text == "Python"


def test_short_topic_and_partially_fitting_evidence(tmp_path):
    with open_store(tmp_path / "state.sqlite3") as store:
        store.remember("a", "go", "1.24", "fact")
        store.remember("a", "编辑器", "Vim", "preference")
        assert build_context(store, "s", "Django").facts == ()
        full = build_context(store, "s", "go 和编辑器")
        assert len(full.facts) == 2
        limited = build_context(store, "s", "go 和编辑器", budget=full.size - 1)
        assert len(limited.facts) == limited.omitted == 1
        assert limited.size <= full.size - 1
        assert "超出预算" in limited.answer()


def test_paired_memory_evaluation_retains_known_failure():
    dataset = Path(__file__).resolve().parents[1] / "benchmarks/memory-v1.json"
    report = evaluate(dataset.read_bytes(), selector="qualified")
    window, memory = report["groups"]
    assert report["memory_vs_window"]["net_gain"] == 5 / 12
    assert (window["passed"], memory["passed"], memory["total"]) == (6, 11, 12)
    assert [r["id"] for r in memory["cases"] if not r["passed"]] == ["lexical-miss"]


def test_model_receives_only_own_window_and_selected_global_memory(tmp_path):
    with open_store(tmp_path / "sample.db") as store:
        store.note("home", "家庭笔记")
        store.remember("home", "阅读重点", "ReAct", "plan")
        store.note("work", "先跑测试")
        store.note("work", "再整理结果")
        selected = session_context(store, "work", "阅读重点")
        assert [e["text"] for e in selected.recent] == ["先跑测试", "再整理结果"]
        small = session_context(store, "work", "阅读重点", budget=selected.memory.size)
        assert small.memory == selected.memory and not small.recent and small.omitted_recent == 2

        def complete(payload):
            recent, memory, question = payload["messages"]
            assert [json.loads(line) for line in recent["content"].splitlines()[1:]] == list(selected.recent)
            assert json.loads(memory["content"].splitlines()[1]) == selected.memory.facts[0]
            assert question == {"role": "user", "content": "阅读重点"}
            assert "家庭笔记" not in str(payload["messages"])
            return {"choices": [{"message": {"role": "assistant", "content": "ReAct"}, "finish_reason": "stop"}]}

        assert run_with_context(store, "work", "阅读重点", complete).text == "ReAct"


def test_specificity_polarity_and_independent_mentions(tmp_path):
    with open_store(tmp_path / "sample.db") as store:
        for topic, value in [("配色", "蓝色"), ("配色备注", "用于标题"), ("排除名单", "橙色")]:
            store.remember("design", topic, value, "fact")
        def topics(question):
            return {f["topic"] for f in build_context(store, "review", question).facts}
        assert topics("配色备注是什么") == {"配色备注"}
        assert topics("请对照配色和配色备注") == {"配色", "配色备注"}
        assert topics("我禁用的配色有哪些") == set()
        assert topics("排除名单是什么？配色是什么？") == {"排除名单", "配色"}
        assert topics("哪些配色是我拒绝过的；配色备注是什么") == {"配色备注"}
        assert topics("我拒绝哪些配色\n配色备注是什么") == {"配色备注"}
        store.remember("design", "印刷,配色", "灰度", "fact")
        assert topics("印刷，配色是什么") == {"印刷,配色"}


def test_paraphrase_uses_current_source_and_respects_context_budget(tmp_path):
    question = "我通常编程的时候用哪款应用？"
    path = tmp_path / "state.db"
    with open_store(path) as store:
        store.remember("home", "偏好编辑器", "Zed", "preference")
        source = store.remember("work", "偏好编辑器", "Helix", "preference")
    with open_store(path) as store:
        ctx = build_context(store, "new", question)
        assert (ctx.matched_by, ctx.facts[0]["id"]) == ("paraphrase", source)
        assert ctx.facts[0]["value"] == "Helix"
        assert chat(store, "new", question) == ctx.answer()
        assert session_context(store, "new", question).memory == ctx
        assert build_context(store, "new", question, mode="window").facts == ()
        short = build_context(store, "new", question, budget=ctx.size - 1)
        assert short.omitted == 1 and not short.facts
        assert store.forget("偏好编辑器") == 2
        assert build_context(store, "new", question).answer() == "证据不足。"


def test_paraphrase_ambiguity_type_and_explicit_topic(tmp_path):
    question = "开组会用哪间教室"
    with open_store(tmp_path / "state.db") as store:
        store.remember("lab", "组会地点", "R101", "fact")
        store.remember("lab", "组会会议室", "R203", "fact")
        ambiguous = build_context(store, "other", question)
        assert set(ambiguous.ambiguous_topics) == {"组会地点", "组会会议室"}
        assert not ambiguous.facts and "请指定" in ambiguous.answer()
        assert "R101" in chat(store, "other", "组会地点")
        store.remember("lab", question, "临时教室", "fact")
        assert "临时教室" in chat(store, "other", question + "？")
        store.remember("lab", "偏好编辑器", "准备比较三款工具", "plan")
        assert chat(store, "other", "用哪个软件编程？") == "证据不足。"


def test_paraphrase_cli_returns_citation_for_supported_wording(tmp_path):
    args = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(tmp_path / "cli.db")]
    subprocess.run([*args, "--session", "lab", "remember", "阅读重点", "SQLite 事务", "--type", "plan"],
                   check=True, capture_output=True)
    result = subprocess.check_output([*args, "--session", "work", "ask", "目前在阅读什么文献？", "--explain"],
                                     encoding="utf-8")
    record = json.loads(result)
    assert record["matched_by"] == "paraphrase" and record["facts"][0]["session"] == "lab"
    assert "SQLite 事务" in record["answer"]


def test_paraphrase_honors_prior_version_and_rejects_changed_question(tmp_path):
    path = tmp_path / "state.db"
    past = "2026-04-01T12:00:00+00:00"
    with open_store(path, clock=lambda: datetime.fromisoformat(past)) as store:
        original = store.remember("home", "阅读重点", "SQLite", "plan")
    with open_store(path, clock=lambda: datetime.fromisoformat("2026-04-02T12:00:00+00:00")) as store:
        store.remember("home", "阅读重点", "尚未定下", "fact")
        question = "现在主要在阅读什么文章？"
        assert build_context(store, "new", question, at=past).facts[0]["id"] == original
        assert not build_context(store, "new", question).facts
        for changed in ("我朋友现在主要在阅读什么文章？", "现在主要在阅读什么文章的摘要？",
                        "现在主要在阅读什么文章？它的作者呢？"):
            assert build_context(store, "new", changed, at=past).answer() == "证据不足。"
