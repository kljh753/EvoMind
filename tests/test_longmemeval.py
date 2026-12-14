import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event

import pytest

from benchmarks.run_longmemeval import summarize
from evomind.core.chat import ChatRunResult
from evomind.core.models import ModelBudgetError, ModelOutputLimit
from evomind.core.retrieval import rank_text
from evomind.evaluation import longmemeval as lm
from evomind.evaluation.longmemeval_budget import Ledger, NANO, estimate_nusd
from evomind.memory import history, policy
from evomind.memory.center import set_mode
from evomind.memory.formation import batch_candidates
from evomind.memory.recall import recall
from evomind.storage.projects import manage
from evomind.storage.store import open_store


def response(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_cache_hit_tokens": 10}}


def test_semantic_ranking_and_vector_alignment():
    docs = [(1, "", "automobile"), (2, "", "novel")]
    assert rank_text("car", docs, encoder=lambda q, d: [0.85, 0.02]) == [1]
    assert rank_text("car", docs, encoder=lambda q, d: [float("nan"), -1]) == []
    with pytest.raises(ValueError):
        rank_text("car", docs, encoder=lambda q, d: [0.85])


def test_only_permitted_text_embedded_and_rechecked_after_revocation(tmp_path, monkeypatch):
    embedded = []

    def similarity(query, items):
        embedded.extend(items)
        return [0.9 if "automobile" in x else 0.1 for x in items]

    monkeypatch.setattr(history, "configured_encoder", lambda: similarity)
    monkeypatch.setattr(policy, "configured_encoder", lambda: similarity)
    with open_store(tmp_path / "memory") as store:
        set_mode(store, "auto", "combined")
        for name, message in [("a", "prefix " * 200 + "automobile"), ("b", "secret other project")]:
            store.begin_turn(name, "1", message)
            store.finish_turn(name, "1", ChatRunResult("ok", "final_answer", [], [], {"depends_on_context": False}))
        pid = manage(store, "b", {"action": "create", "name": "elsewhere"})["id"]
        manage(store, "b", {"action": "move", "id": pid})
        history.change_access(store, "b", "grant")
        store.remember("b", "car", "secret note", "fact")
        store.remember("a", "transport", "old version", "fact")
        store.remember("a", "transport", "automobile", "fact")
        assert not history.HistoryReader(store, 4000, "reader").search("car")["items"]
        assert policy.MemoryReader(store, "reader", 4000).search("car")["items"][0]["value"] == "automobile"
        history.change_access(store, "a", "grant")
        hit, = history.HistoryReader(store, 4000, "reader").search("car")["items"]
        assert hit["start"] > 0 and hit["text"].endswith("automobile")
        assert not history.HistoryReader(store, 4000, "reader").search("car", until="2020-01-01T00:00:00Z")["items"]
        assert all("secret" not in text and "old version" not in text for text in embedded)
        assert not recall(store, "reader", "car", encoder=similarity, byte_limit=1)["context"]
        history.change_access(store, "a", "revoke")
        assert not history.HistoryReader(store, 4000, "reader").search("car")["items"]
        set_mode(store, "off")
        with pytest.raises(ValueError):
            recall(store, "reader", "car", encoder=similarity)


def test_selection_is_stable_balanced_and_includes_abstention():
    data = [{"question_id": f"{k}-{i}" + ("_abs" if i == 1 and k == lm.TYPES[0] else ""), "question_type": k}
            for k in lm.TYPES for i in range(20)]
    pilot = lm.sample(data)
    assert pilot == lm.sample(data[::-1])
    assert Counter(c["question_type"] for c in pilot) == dict.fromkeys(lm.TYPES, 5)
    assert sum(map(lm.abstention, pilot)) == 1


def test_same_day_history_is_not_erased_by_inconsistent_clock_times():
    now = lm.timestamp("2023/05/26 (Fri) 00:18")
    histories = [[{"role": "user", "content": "Green notebook"}],
                 [{"role": "user", "content": "Future notebook"}]]
    events = lm.turns(["2023/05/26 (Fri) 23:59", "2023/05/27 (Sat) 00:01"], histories, now)
    evidence = lm.build_context(events, now, "notebook", None, lambda q, d: [0.9] * len(d))
    assert "Green notebook" in evidence["context"] and "23:59" in evidence["context"]
    assert "Future" not in evidence["context"]


def test_batch_candidates_can_only_select_valid_existing_quotes():
    def choose(instruction, text):
        assert "quoted" not in text and "ignored" not in text
        return json.dumps({"fact": {"0": "city", "1": "quote", "99": "unknown"},
                           "preference": {"0": "again"}, "plan": {"2": "plan"}})
    selected, rejected = batch_candidates([("now", "I live in Lima."), ("now", '"I am quoted"'),
                                             ("now", "ignored")], choose)
    assert list(selected) == [0] and rejected == 1
    assert selected[0]["value"] == selected[0]["quote"] == "I live in Lima."


@pytest.mark.parametrize("bad", ['{"items":[[0,"free text","city"]]}', '{"fact":{}}', "truncated"])
def test_invalid_batch_format_or_output_limit_tries_id_only_once(bad):
    requests = []

    def choose(system, payload):
        requests.append(payload)
        if len(requests) == 1:
            if bad == "truncated":
                raise ModelOutputLimit('{"fact":{"0":"broken')
            return bad
        return '{"fact":[0,37,false],"preference":[],"experience":[]}'

    selected, _ = batch_candidates([("now", "I live in Lima.")], choose)
    assert len(requests) == 2 and list(selected) == [0]
    assert selected[0]["type"] == "fact" and selected[0]["quote"] == "I live in Lima."
    with pytest.raises(ValueError):
        batch_candidates([("now", "I live in Lima.")], lambda *args: '{"items":[]}')


def test_no_retry_after_budget_stop_and_no_silent_empty_index():
    calls = []

    def blocked(*args):
        calls.append(True)
        raise ModelBudgetError("budget")

    with pytest.raises(ModelBudgetError):
        batch_candidates([("now", "I live in Lima.")], blocked)
    assert len(calls) == 1
    when = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="没有写入"):
        lm.build_context([dict(when=when, user="I live in Lima.")] * 100, when, "city",
                         lambda *args: '{"fact":[]}' if "Numbers only" in args[1] else '{"fact":{}}', None)


def test_replay_updates_dated_notes_keeps_original_and_isolates_labels():
    day = "2024/04/01 (Mon) 08:00"
    case = {
        "question_id": "hidden_abs", "question_type": "knowledge-update", "answer": "hidden_gold",
        "question": "ask_token current city?", "question_date": "2024/05/01 (Wed) 09:00",
        "answer_session_ids": ["answer_hidden"], "haystack_session_ids": ["normal", "answer_hidden", "future"],
        "haystack_dates": [day, "2024/04/03 (Wed) 15:00", "2024/06/03 (Mon) 09:00"],
        "haystack_sessions": [
            [{"role": "assistant", "content": "Opening message"}, {"role": "user", "content": "My city was Lima."}],
            [{"role": "user", "content": "My city is now Oslo.", "has_answer": True},
             {"role": "assistant", "content": "Enjoy Oslo!"}, {"role": "assistant", "content": "Last message"}],
            [{"role": "user", "content": "My city in the future."}]],
    }
    stages = []

    def fake(phase, messages, ordinal):
        stages.append(phase)
        payload = json.dumps(messages)
        assert "answer_hidden" not in payload and "has_answer" not in payload and "hidden_abs" not in payload
        if phase != "judge":
            assert "hidden_gold" not in payload and "in the future" not in payload
        if phase == "extract":
            assert "ask_token" not in payload
            return response('{"fact":{"1":"city","2":"city"},"experience":{},"preference":{}}')
        if phase == "answer":
            assert "ask_token" in payload and "Lima" in payload and "Oslo" in payload
            assert "Opening message" in payload and "Last message" in payload
            assert "2024-04-03T15:00" in payload and "2063" not in payload
            return response("Oslo")
        assert "abstain" in payload and "hidden_gold" in payload and "Oslo" in payload
        return response("No.")

    record = lm.evaluate_case(case, lambda q, d: [0.7] * len(d), {"abs": "abstain {} {} {}"}, fake)
    assert stages == ["extract", "answer", "judge"]
    assert not record["correct"] and record["hypothesis"] == "Oslo"
    assert record["evidence"]["versions"] == 2 and record["evidence"]["notes"] == 1
    assert record["retrieval"]["session_hits"] == record["retrieval"]["full_message_hits"] == 1


def ledger(path, post, cap=NANO, limit=6):
    return Ledger(path, "synthetic", {"sample": [1]}, cap_nusd=cap, max_requests=limit, post=post)


def test_concurrent_budget_reserves_before_dispatch_and_restart_reuses_receipts(tmp_path):
    path = tmp_path / "ledger"
    started, release = Event(), Event()

    def post(key, raw):
        assert b"synthetic" not in raw
        started.set()
        assert release.wait(5)
        return response("yes")

    client = ledger(path, post, cap=1_000_000)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.request, "first", "judge", [])
        assert started.wait(3)
        try:
            with pytest.raises(ModelBudgetError):
                client.request("second", "judge", [])
        finally:
            release.set()
        assert future.result() == response("yes")
    again = ledger(path, None, cap=1_000_000)
    assert again.request("first", "judge", []) == response("yes")
    assert len(again.receipts()) == 1 and again.receipts()[0]["charged"] == 36000
    with pytest.raises(ValueError):
        again.request("first", "judge", [{"role": "user", "content": "changed"}])
    with pytest.raises(ValueError):
        ledger(path, None, cap=1_000_001)


def test_uncertain_charge_retained_and_request_limit_includes_retries(tmp_path):
    attempts = []

    def flaky(key, body):
        attempts.append(True)
        if len(attempts) == 1:
            raise TimeoutError
        return response("ok")

    client = ledger(tmp_path / "db", flaky, limit=2)
    client.request("q", "answer", [])
    first, second = client.receipts()
    assert first["charged"] == first["reserved"] and second["status"] == "ok"
    with pytest.raises(ModelBudgetError):
        client.request("other", "answer", [])
    assert len(attempts) == 2


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 5, "completion_tokens": 10000000}])
def test_invalid_usage_stops_following_requests(tmp_path, usage):
    client = ledger(tmp_path / "db", lambda *args: {"usage": usage})
    with pytest.raises(ModelBudgetError):
        client.request("q", "judge", [])
    with pytest.raises(ModelBudgetError):
        client.request("q2", "judge", [])
    assert len(client.receipts()) == 1


def test_cost_and_time_extrapolate_by_population():
    assert estimate_nusd(datetime(2026, 12, 13, 2, tzinfo=UTC), 100, 10, 5) == 16530
    assert estimate_nusd(datetime(2026, 12, 14, 2, tzinfo=UTC), 100, 10, 5) == 33060
    cases = [dict(question_id=k, question_type=k, abstention=True, timings={"time": i + 1}, correct=True)
             for i, k in enumerate(lm.TYPES)]
    calls = [dict(qid=k, phase="judge", estimate=i+1, charged=2*(i+1), usage={}, status="ok")
             for i, k in enumerate(lm.TYPES)]
    sizes = Counter(lm.TYPES)
    sizes[lm.TYPES[-1]] += 1
    report = summarize(cases, calls, sizes, 21)
    assert report["projection"]["seconds"] == 27
    assert report["projection"]["usd"]["estimate"] == 27/NANO
