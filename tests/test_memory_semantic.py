"""Online write protocol through the real runtime, with synthetic, offline model replies."""

import json

import pytest

from evomind.__main__ import main
from evomind.context.budget import estimate_input_tokens
from evomind.context.limits import TurnLimits
from evomind.core.chat import run_turn
from evomind.core.models import ModelCancelled
from evomind.llm.deepseek_client import DeepSeekClient
from evomind.memory.center import change_memory, initialize_memory, memory_mode, set_mode
from evomind.memory.history import change_access
from evomind.memory.policy import policy_state
from evomind.memory.review import reviews
from evomind.memory.signal import INSTRUCTION, SignalStream, split_signal
from evomind.storage.projects import manage
from evomind.storage.store import open_store


def reply(text, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"role": "assistant", "content": text}}]}


def entry(quote, value, topic="常住地", **metadata):
    return {**dict(quote=quote, topic=topic, type="fact", value=value, decision="ADD"), **metadata}


def ask(store, text, items=(), *, label="Y", key="t", **kwargs):
    requests = []

    def complete(payload):
        requests.append(payload)
        if "response_format" in payload:
            return reply(json.dumps(dict(candidates=items), ensure_ascii=False))
        tail = "\n@wm:" + label if label and INSTRUCTION in payload["messages"][0]["content"] else ""
        return reply("答复。" + tail)

    turn = run_turn(store, "s", text, complete, turn_id=key, workspace=True, **kwargs)
    assert turn["result"]["text"] == "答复。"
    assert turn["status"] == "completed" and len(requests) <= 2
    assert "@wm:" not in json.dumps(turn["result"], ensure_ascii=False)
    return turn, requests


@pytest.mark.parametrize("wire,visible,label", [
    ("普通答复", "普通答复", None),
    ("正文\n@wm:Y", "正文", "YES"),
    ("正文\r\n @wm:M\r\n", "正文", "MAYBE"),
    ("正文\n[[memory:123]]\n@wm:N", "正文\n[[memory:123]]", "NO"),
    ("正文\n@wm:Q", "正文", None),
    ("正文\n@wm:bad", "正文", None),
    ("正文\n@wm:", "正文", None),
    ("行内 @wm:Y", "行内 @wm:Y", None),
    ("第一行\n[链接](example)\n", "第一行\n[链接](example)\n", None),
    ("示例\n@wm:Y\n解释", "示例\n@wm:Y\n解释", None),
    ("~~~\n@wm:Y\n~~~\n@wm:N", "~~~\n@wm:Y\n~~~", "NO"),
])
def test_stream_and_final_agree_for_every_split(wire, visible, label):
    assert split_signal(wire) == (visible, label)
    for pieces in [[wire[:pos], wire[pos:]] for pos in range(len(wire) + 1)] + [list(wire)]:
        output = []
        stream = SignalStream(output.append)
        for piece in pieces:
            stream(piece)
            assert len(stream.tail) <= 32
            if visible == "正文":
                assert "@w" not in "".join(output)
        stream.finish()
        assert "".join(output) == visible


def test_streaming_transport_neither_delays_the_body_nor_exposes_the_footer(tmp_path):
    chunks = []
    def post(key, body, *, on_token):
        assert json.loads(body)["stream"]
        on_token("正文")
        assert chunks == ["正文"]
        for char in "\n@wm:N":
            on_token(char)
            assert chunks == ["正文"]
        return {**reply("正文\n@wm:N"), "usage": {"prompt_tokens": 10, "completion_tokens": 8}}

    with open_store(tmp_path / "stream.db") as store:
        client = DeepSeekClient(store, "fixture", "0.10", 1, post=post)
        turn = run_turn(store, "s", "我想问一个问题", lambda p: client.complete(
            p, session="s", turn_id="t", on_token=chunks.append), turn_id="t", workspace=True)
        assert turn["result"]["text"] == "".join(chunks) == "正文"
        assert turn["memory_extraction"] is None
        assert store.db.execute("SELECT COUNT(*) FROM model_requests").fetchone()[0] == 1


@pytest.mark.parametrize("label,expected,auto", [
    ("Y", 2, True), ("M", 2, False), ("N", 1, False), ("?", 1, False), ("", 1, False)
])
def test_gating_is_in_the_answer_without_a_probe_or_regex_fallback(tmp_path, label, expected, auto):
    text = "常住昆明。" if label in ("Y", "M") else "我常住昆明。"
    with open_store(tmp_path / "db") as store:
        result, sent = ask(store, text, [entry(text, "昆明")], label=label)
        assert len(sent) == expected and INSTRUCTION in sent[0]["messages"][0]["content"]
        assert bool(store.current()) == auto
        assert bool(reviews(store, "s", pending=True)) == (label == "M")
        if expected == 2:
            assert "tools" not in sent[1]
            assert [m["content"] for m in sent[1]["messages"][1:]] == ["[]", text]
            assert result["memory_extraction"]["status"] == "complete"
        assert run_turn(store, "s", text, pytest.fail, turn_id="t", workspace=True) == result


def test_first_model_does_not_authorize_extraction_on_intermediate_tool_turns(tmp_path):
    sent = []
    def tool(payload):
        sent.append(payload)
        if len(sent) == 1:
            message = reply("查一下。\n@wm:Y", "tool_calls")
            message["choices"][0]["message"]["tool_calls"] = [
                dict(id="first", type="function", function=dict(name="memory_profile", arguments='{"scope":"recent"}'))]
            return message
        return reply("没有其他资料。\n@wm:N")

    with open_store(tmp_path / "tools.db") as store:
        turn = run_turn(store, "s", "查询偏好", tool, turn_id="tools", workspace=True)
        assert len(sent) == 2 and turn["memory_extraction"] is None
        assert sent[1]["messages"][-2]["content"] == "查一下。"
        assert sent[1]["messages"][-1]["tool_call_id"] == "first"
        assert turn["result"]["history"][0]["call"]["request"]["assistant_content"] == "查一下。"
        assert turn["result"]["text"] == "没有其他资料。"


@pytest.mark.parametrize("status", ["partial_answer", "user_cancelled"])
def test_no_extraction_on_truncation_or_cancellation(tmp_path, status):
    def complete(payload):
        assert "response_format" not in payload
        if status == "user_cancelled":
            raise ModelCancelled("用户已取消", partial_text="片段")
        return reply("片段\n@wm:Y", "length")
    with open_store(tmp_path / "stop.db") as store:
        turn = run_turn(store, "s", "我常住杭州。", complete, turn_id="s", workspace=True)
        assert turn["result"]["stop_reason"] == status and turn["result"]["text"] == "片段"
        assert not turn["memory_extraction"] and not store.current()


def test_answer_commits_before_a_failed_or_unfunded_extraction(tmp_path):
    path = tmp_path / "budget.db"
    with open_store(path) as store:
        calls = []
        def complete(payload):
            calls.append(payload)
            if "response_format" in payload:
                with open_store(path) as other:
                    saved = other.turn("s", "once")
                    assert saved["result"]["text"] == "正常答复"
                    assert saved["memory_extraction"]["status"] == "pending"
                raise TimeoutError("confidential")
            return reply("正常答复\n@wm:Y")
        turn = run_turn(store, "s", "常住西安。", complete, workspace=True, turn_id="once", window=0)
        assert "TimeoutError" in turn["memory_extraction"]["error"] and "confidential" not in str(turn)
        assert turn["result"]["text"] == "正常答复" and len(calls) == 2
        limit = estimate_input_tokens(calls[0]) + 512
        turn = run_turn(store, "s", "常住西安。", complete, workspace=True, turn_id="twice", window=0,
                        limits=TurnLimits(total_tokens=limit))
        assert len(calls) == 3 and turn["result"]["text"] == "正常答复"
        assert "额度不足" in turn["memory_extraction"]["error"]


@pytest.mark.parametrize("text", [
    "我常住昆明，请不要保存。", "别把我住在昆明这件事写入记忆。", "我的密码是合成占位符。",
    "Please don't remember my home address.", "API_KEY = synthetic placeholder",
    "别记这件事，我常住昆明。", "不要将本条消息保存到记忆中。",
])
def test_private_input_cannot_reach_extractor(tmp_path, text):
    with open_store(tmp_path / "db") as store:
        turn, sent = ask(store, text, [entry(text, "昆明")])
        assert len(sent) == 1 and turn["memory_extraction"] is None and not store.current()
        assert turn["result"]["context"]["private_turn"]


@pytest.mark.parametrize("text", [
    "我今天住在昆明。", "我可能会改用英文。", "我的室友常住厦门。", "同事说：“我常住厦门。”", "假如我搬去杭州，通勤方便吗？",
])
def test_impossible_single_statement_never_spends_an_extraction_request(tmp_path, text):
    with open_store(tmp_path / "guard.db") as store:
        turn, sent = ask(store, text)
        assert turn["result"]["context"]["memory_signal"] == "YES"
        assert len(sent) == 1 and turn["memory_extraction"] is None
        q = "以后默认用中文。"
        mixed, calls = ask(store, text + q, [entry(q, "中文", "语言")], key="two")
        assert len(calls) == 2 and mixed["memory_extraction"]["status"] == "complete"
        assert store.current()[0]["value"] == "中文"


def test_language_about_friends_and_dated_preferences_still_works(tmp_path):
    with open_store(tmp_path / "guard.db") as store:
        q = "我和朋友每周都在昆明训练。"
        ask(store, q, [entry(q, "昆明", "训练地")])
        assert store.current()[0]["value"] == "昆明"
        deadline = "2099-02-01T00:00:00Z"
        q = "我暂时偏好日语，有效期到" + deadline + "。"
        ask(store, q, [entry(q, "日语", "语言", type="preference", valid_until=deadline)], key="two")
        assert store.current()[0]["value"] == "日语"


@pytest.mark.parametrize("access", ["session_only", "public_only"])
def test_one_turn_privacy_does_not_change_following_turns(tmp_path, access):
    with open_store(tmp_path / "db") as store:
        initialize_memory(store)
        store.remember("s", "偏好", "合成隐私内容", "preference")
        private, sent = ask(store, "按我的偏好说明", **{access: True})
        assert "合成隐私内容" not in str(sent) and len(sent) == 1
        assert not private["result"]["context"]["memory_sources"]
        text = "以后使用简体中文。"
        _, next_turn = ask(store, text, [entry(text, "简体中文", "语言")], key="next")
        assert len(next_turn) == 2 and len(store.current()) == 2


@pytest.mark.parametrize("text,quote,value", [
    ("我不喜欢甜食。", "我不喜欢甜食。", "喜欢甜食"),
    ("我不喜欢甜食。", "喜欢甜食。", "甜食"),
    ("以前我常住昆明，后来已经搬走。", "以前我常住昆明，后来已经搬走。", "昆明"),
    ("他对我说：“我常住昆明。”", "我常住昆明。", "昆明"),
    ("要是我住在昆明呢？", "要是我住在昆明呢？", "昆明"),
    ("我只在写报告时用英文。", "我只在写报告时用英文。", "英文"),
    ("我今天在昆明。", "我今天在昆明。", "昆明"),
    ("I don't like tea.", "I don't like tea.", "like tea"),
])
def test_incomplete_or_unowned_evidence_is_not_saved(tmp_path, text, quote, value):
    with open_store(tmp_path / "db") as store:
        ask(store, text, [entry(quote, value)])
        assert not reviews(store, "s") and not store.current()


def test_bad_items_do_not_suppress_independent_facts_preferences_or_experience(tmp_path):
    a, b, c, d = "从今天起常住南京。", "只在工作时用日语。", "我不爱喝茶。", "多次验证后确认，先备份能避免损失。"
    with open_store(tmp_path / "db") as store:
        turn, _ = ask(store, a+b+c+d, [entry(a, "南京"), entry(b, "日语", "语言", type="preference", condition="工作时"),
                                        entry(c, "爱喝茶", "饮食"), entry(d, "先备份能避免损失", "备份", type="experience"),
                                        {"ignored": "unknown"}, entry(a, "南京")])
        assert len(turn["memory_extraction"]["rejected"]) == 2
        assert {(r["subject"], r["condition"]) for r in store.current(include_conditions=True)} == {
            ("常住地", ""), ("语言", "工作时"), ("备份", "")}
        for row in reviews(store, "s"):
            item = row["candidate"]
            assert (a+b+c+d)[item["start"]:item["end"]] == item["quote"]


def test_identical_values_are_noops_even_if_extractor_requests_a_write(tmp_path):
    with open_store(tmp_path / "no-op.db") as store:
        initial = store.remember("s", "常住地", "武汉", "fact")
        q = "常住武汉。"
        for i, decision in enumerate(("ADD", "UPDATE", "PENDING")):
            turn, _ = ask(store, q, [entry(q, "武汉", decision=decision)], key=str(i))
            assert turn["memory_extraction"]["candidates"] == []
        assert not reviews(store, "s") and [r["id"] for r in store.versions("常住地")] == [initial]


def test_a_fact_before_a_question_is_reviewable_but_never_an_automatic_overwrite(tmp_path):
    with open_store(tmp_path / "mixed.db") as store:
        q = "常住厦门，附近有什么步道？"
        _, sent = ask(store, q, [entry("常住厦门", "厦门")])
        assert len(sent) == 2 and not store.current()
        assert reviews(store, "s", pending=True)[0]["candidate"]["value"] == "厦门"


def test_conflicting_evidence_remains_pending_and_uncertainty_cannot_overwrite(tmp_path):
    a, b, c = "我常住武汉。", "常住青岛。", "以后默认使用英文。"
    with open_store(tmp_path / "db") as store:
        ask(store, a+b+c, [entry(a, "武汉"), entry(b, "青岛"), entry(c, "英文", "语言")])
        assert [(r["subject"], r["value"]) for r in store.current()] == [("语言", "英文")]
        assert len(reviews(store, "s", pending=True)) == 2
        q = "我现在的默认语言好像是日语。"
        ask(store, q, [entry(q, "日语", "语言", decision="UPDATE", transition="change")], key="u")
        assert store.current()[0]["value"] == "英文"
        assert len(reviews(store, "s", pending=True)) == 3


def test_topics_use_allowed_scope_relevance_and_no_values(tmp_path):
    with open_store(tmp_path / "topics.db") as store:
        initialize_memory(store)
        project = manage(store, "other", {"action": "create", "name": "其他项目"})["id"]
        store.note("other", "准备")
        manage(store, "other", {"action": "move", "id": project})
        store.remember("other", "隔离主题", "项目秘密", "fact")
        initial = store.remember("s", "周报时间", "上个版本私有", "preference")
        for i in range(20):
            store.remember("s", f"无关主题{i}", "合成旧值", "fact")
        hidden = store.remember("s", "停用主题", "已停用", "fact")
        change_memory(store, "s", dict(action="disable", topic="停用主题", version=hidden))
        refs = store.current(scope="s", agent_use=True, include_conditions=True, topic_refs=True)
        assert all(set(row) == {"subject", "condition", "id"} for row in refs)
        assert [row["id"] for row in refs] == [row["id"] for row in store.current(
            scope="s", agent_use=True, include_conditions=True)]
        q = "我今后将周报时间改为周五。"
        turn, sent = ask(store, q, [entry(q, "周五", "周报时间", type="preference", decision="UPDATE", transition="change")])
        topics = json.loads(sent[1]["messages"][1]["content"])
        assert len(topics) == 16 and topics[0] == "周报时间"
        assert all(token not in str(sent[1]) for token in ("上个版本私有", "合成旧值", "隔离主题", "停用主题"))
        assert turn["memory_extraction"]["candidates"][0]["base_version"] == initial
        assert store.current(subjects=("周报时间",))[0]["value"] == "周五"


@pytest.mark.parametrize("phase", ["answer", "extract", "disable", "block"])
def test_stale_answer_never_overwrites_a_concurrent_change(tmp_path, phase):
    path = tmp_path / "race.db"
    q = "我目前常住郑州。"
    with open_store(path) as store:
        initialize_memory(store)
        original = store.remember("s", "常住地", "南京", "fact")
        def complete(payload):
            extracting = "response_format" in payload
            if (not extracting and phase == "answer") or (extracting and phase != "answer"):
                with open_store(path) as other:
                    if phase == "disable":
                        change_memory(other, "s", dict(action="disable", topic="常住地", version=original))
                    elif phase == "block":
                        set_mode(other, "off")
                    else:
                        other.remember("s", "常住地", "宁波", "fact")
            if extracting:
                return reply(json.dumps({"candidates": [entry(q, "郑州", decision="UPDATE", transition="change")]}))
            return reply("答复\n@wm:Y")
        turn = run_turn(store, "s", q, complete, turn_id="t", workspace=True)
        assert turn["status"] == "completed"
        assert not any(r["value"] == "郑州" for r in store.versions("常住地"))
        if phase == "block":
            assert turn["memory_extraction"]["status"] == "failed"


def test_legacy_disabled_material_and_history_need_individual_reauthorization(tmp_path):
    with open_store(tmp_path / "old.db") as store:
        version = store.remember("s", "配色", "暖色", "preference")
        run_turn(store, "s", "原始记录", lambda _: reply("旧答复"), turn_id="old")
        change_access(store, "s", "grant")
        set_mode(store, "off", "simple")
        initialize_memory(store)
        assert memory_mode(store, None) == "auto" and policy_state(store)["strategy"] == "combined"
        assert not store.current() and not store.db.execute("SELECT 1 FROM history_grants").fetchall()
        change_access(store, "s", "grant")
        change_memory(store, "s", dict(action="restore", topic="配色", version=version))
        initialize_memory(store)
        assert store.current()[0]["value"] == "暖色" and store.db.execute("SELECT 1 FROM history_grants").fetchone()


def test_topic_prefilter_has_identical_ranking_to_full_token_intersection():
    from evomind.core.retrieval import tokens
    from evomind.memory.formation import related_topics
    from evomind.storage.values import normalized

    keys = [f"资料{i}" for i in range(20)] + ["在线协作", "复盘时间\n周五", "API Endpoint", "béta", "仕様書"]
    versions = {normalized(key): i for i, key in enumerate(reversed(keys), 1)}
    for q in ("协作与复盘", "复盘周五", "api endpoint", "Endpoint", "béta", "仕様書", "nothing", ""):
        terms = set(tokens(q))
        expected = sorted(versions, key=lambda key: (len(terms.intersection(tokens(key))), versions[key]), reverse=True)
        assert list(related_topics(q, versions)) == expected[:16]


def test_frozen_replay_counts_automatic_pending_and_missed_separately():
    from benchmarks.run_memory_writes import cases, replay, summarize

    samples = list(cases())
    assert len(samples) == len({s["id"] for s in samples}) == len({s["text"] for s in samples}) == 200
    selected = [s for s in samples if s["id"].endswith("/0")]
    summary = summarize([replay(s) for s in selected])
    assert summary["turns"] == summary["answer_ok"] == 40
    assert summary["correct"] + summary["pending_correct"] + summary["missed"] == summary["targets"] == 30
    assert summary["wrong"] == summary["wrong_overwrite"] == summary["privacy_extractions"] == 0
    assert summary["correct"] >= 23 and summary["requests"] <= 71


@pytest.mark.parametrize("command", ["chat", "web"])
@pytest.mark.parametrize("option", ["--auto-memory", "--memory-candidates"])
def test_removed_memory_flags(command, option):
    with pytest.raises(SystemExit) as error:
        main([command, option])
    assert error.value.code == 2
