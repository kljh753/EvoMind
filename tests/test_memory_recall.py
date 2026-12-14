"""Offline counterexamples for batch selection, chronology, grants and passage reuse."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from evomind.core.chat import ChatRunResult
from evomind.core.semantic import CorpusEncoder
from evomind.evaluation import longmemeval as lm
from evomind.memory import history
from evomind.memory.center import set_mode
from evomind.memory.formation import BATCH_LIMIT, batch_candidates
from evomind.memory.policy import MemoryReader
from evomind.memory.recall import _pack, recall
from evomind.memory.timeline import reading_hints
from evomind.storage.store import open_store


def test_typed_selection_caps_only_valid_records_and_keeps_recency_and_minority_types():
    records = [("2024", f"I have archive entry {i}.") for i in range(90)]
    records[0] = ("2024", "I agree only today.")
    raw = {"fact": {str(i): f"file {i}" for i in range(70)},
           "preference": {"70": "taste", "71": "flavour", "1": "duplicate"},
           "experience": {str(i): "visit" for i in range(72, 90)}}
    stats = {}
    selected, rejected = batch_candidates(records, lambda *_: json.dumps(raw), stats=stats)
    assert len(selected) == BATCH_LIMIT and rejected == 91 - BATCH_LIMIT
    assert 0 not in selected and {69, 70, 71, 89} <= selected.keys()
    assert stats["kept"] == {"fact": 28, "preference": 2, "experience": 18}
    assert stats["valid"] == {"fact": 69, "preference": 2, "experience": 18}
    assert all(candidate["quote"] == records[n][1] for n, candidate in selected.items())


def test_each_batch_has_independent_ids_and_quota():
    records = [("2024", f"I filed {i} " + "x" * 1100) for i in range(80)]
    stats = {}

    def select(_, payload):
        numbers = [json.loads(line)[0] for line in payload.split("\n\nEnd of history.")[0].splitlines()]
        return json.dumps({"fact": {str(k): "item" for k in numbers + [1000]}})

    selected, _ = batch_candidates(records, select, stats=stats)
    assert stats["batches"] == 2 and stats["eligible"] == 80
    assert 1000 not in selected and 79 in selected and len(selected) > 48


def test_relative_anchors_use_the_statement_clock_and_keep_imprecise_ranges():
    stamp = "2024-03-01T23:00:00+08:00"
    dates = reading_hints("Yesterday, three weeks ago, last month, 2 months ago", stamp)["dates"]
    assert dates == {"Yesterday": "2024-02-29", "three weeks ago": "2024-02-09",
                     "last month": "2024-02", "2 months ago": "2024-01"}
    assert reading_hints("前天、上个月、2天前、去年", "2024-01-01")["dates"] == {
        "前天": "2023-12-30", "上个月": "2023-12", "2天前": "2023-12-30", "去年": "2023"}
    assert reading_hints("last week", "2024-01-01")["dates"] == {"last week": "2023-12-25/2023-12-31"}
    assert "dates" not in reading_hints("999999 weeks ago", "2024-01-01")


@pytest.mark.parametrize("text,op,amount", [
    ("I have a total of 12 notebooks.", "snapshot", 12),
    ("I just added a new notebook.", "add", 1),
    ("我又买了3本书。", "add", 3),
    ("I sold two notebooks.", "remove", -2),
    ("I just canceled my subscription.", "cancel", None),
    ("我退订了一个月刊。", "cancel", None),
    ("I switched from A to B.", "replace", None),
    ("I renewed the same plan.", "renew", None),
])
def test_state_cues_are_extractive_and_do_not_invent_counts(text, op, amount):
    event, = reading_hints(text, "2024-01-01")["changes"]
    assert event["op"] == op and event["cue"] in text
    assert event.get("count", event.get("delta")) == amount


@pytest.mark.parametrize("text", [
    'If I bought 15 books, would they fit?', 'Someone wrote "I sold a notebook."',
    "I did not cancel my membership.", "I have three months left.", "I have a lot of books.",
    "我打算取消了这个计划。", "假设我买了3本书。",
])
def test_dont_promote_quoted_hypothetical_negated_or_ambiguous_counts(text):
    assert "changes" not in reading_hints(text, "2024-01-01")


def test_prior_state_chain_survives_weak_lexical_matches_without_copying_to_active_value():
    dates = [f"2024/03/0{n} 09:00" for n in range(1, 4)]
    texts = ["I have 10 stamps.", "I added three stamps yesterday.", "I sold two stamps."]
    now = lm.timestamp("2024/03/09 09:00")
    events = lm.turns(dates, [[dict(role="user", content=t)] for t in texts], now)
    result = lm.build_context(events, now, "inventory",
                              lambda *_: '{"fact":{"0":"inventory","1":"inventory","2":"inventory"}}',
                              lambda q, texts: [0.0] * len(texts))
    rows = [json.loads(line) for line in result["context"].splitlines()]
    assert [r[3] for r in rows] == texts
    assert [r[4]["version"] for r in rows] == ["previous", "previous", "current"]
    assert len({r[4]["group"] for r in rows}) == 1
    assert [ref["channel"] for ref in result["included"]] == ["previous", "previous", "memory"]
    assert result["versions"] == 3 and result["notes"] == 1
    assert rows[1][4]["dates"]["yesterday"] == "2024-03-01"
    assert [r[4]["changes"][0].get("delta") for r in rows] == [None, 3, -2]


def test_history_excerpt_can_be_expanded_but_not_after_revocation(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "configured_encoder", lambda: lambda q, txt: [float("target" in t) for t in txt])
    with open_store(tmp_path / "a.sqlite") as store:
        set_mode(store, "review", "combined")
        text = "I wrote 9 pages yesterday. " + "filler " * 150 + "target"
        store.begin_turn("a", "x", text)
        store.finish_turn("a", "x", ChatRunResult("noted", "final_answer", [], [], {"depends_on_context": False}))
        history.change_access(store, "a", "grant")
        reader = history.HistoryReader(store, 6000, "b")
        first, = reader.search("target")["items"]
        assert "dates" not in first and "start" in first
        expanded = reader.neighbors(first["source"])["items"]
        assert any(item["text"] == text and "dates" in item for item in expanded)
        assert not reader.neighbors(first["source"])["items"]
        assert len(reader.sources) == 2
        history.change_access(store, "a", "revoke")
        assert reader.neighbors(first["source"])["error"] == "source_unavailable"
        assert recall(store, "b", "target", encoder=None)["context"] == ""


def test_live_combined_history_distinguishes_latest_without_modifying_stored_original(tmp_path):
    with open_store(tmp_path / "db") as store:
        set_mode(store, "review", "combined")
        old = store.remember("a", "pass", "I subscribed to a monthly pass.", "fact")
        current = store.remember("a", "pass", "I canceled my pass yesterday.", "fact")
        items = MemoryReader(store, "a", 4096).history("pass")["items"]
        assert [(r["id"], r["current"]) for r in items] == [(current, True), (old, False)]
        assert items[0]["changes"][0]["op"] == "cancel" and items[0]["transition"] == "changed"
        assert "yesterday" in items[0]["dates"]
        assert store.current(scope="a")[0]["value"] == "I canceled my pass yesterday."


def test_pack_prefers_correct_speaker_and_accounts_for_utf8_and_missing_partners():
    user = dict(session="a", turn_id="0", source=1, role="user", time="2024-01-02T09:00", text="我喜欢蓝色。")
    reply = dict(user, role="assistant", text="Try this palette")
    # Neither hit has a neighboring turn to accidentally provide its partner.
    for hit, question in [(reply, "我的偏好"), (user, "What did you recommend?")]:
        result = _pack([], [hit], [user, reply], 2048, query=question)
        assert {ref["channel"] for ref in result["included"]} == {"history", "pair"}
        size = len(result["context"].encode())
        tight = _pack([], [hit], [user, reply], size - 1, query=question)
        assert len(tight["context"].encode()) <= size - 1 and len(tight["included"]) == 1
        solo = _pack([], [hit], [hit], 2048, query=question)
        assert len(solo["included"]) == 1


def test_corpus_cache_is_per_run_bounded_deterministic_and_single_flight():
    started, release = Event(), Event()

    class Fake:
        calls = 0
        nbytes = 128

        def encode(self, texts):
            self.calls += 1
            if self.calls == 1:
                started.set()
                assert release.wait(5)
            return self

    model = Fake()
    cache = CorpusEncoder(model, 128)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache._vectors, ["one", "two"])
        assert started.wait(3)
        duplicate = pool.submit(cache._vectors, ["one", "two"])
        release.set()
        assert first.result() is duplicate.result()
    assert model.calls == 1 and cache.stats()["reused_vectors"] == 2
    cache._vectors(["two", "one"])
    cache._vectors(["one", "two"])
    assert model.calls == 3 and cache.stats()["resident_bytes"] == 128
    assert all(isinstance(key, bytes) and len(key) == 32 for key in cache.cache)
    assert not CorpusEncoder(model).cache
