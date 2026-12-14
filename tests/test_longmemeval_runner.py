"""No vendor, private settings, model files or benchmark questions in these tests."""

import csv
import json
import sqlite3
import sys
from collections import Counter

import pytest

from benchmarks import run_longmemeval as runner
from evomind.core.models import ModelBudgetError
from evomind.evaluation import longmemeval as lm
from evomind.evaluation.longmemeval_budget import Ledger, NANO


def synthetic(qid):
    return dict(question_id=qid, question_type=lm.TYPES[0], question_date="2025/06/12 12:00",
                question="What was my favorite fruit?", answer="private_rubric",
                haystack_sessions=[[{"role": "user", "content": "My favorite fruit is kiwi.", "has_answer": True}]],
                haystack_dates=["2025/06/02 10:00"], haystack_session_ids=["hidden_session_id"],
                answer_session_ids=["hidden_session_id"])


def response(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_cache_hit_tokens": 10}}


def fake_transport(stages):
    def post(key, body):
        data = json.loads(body)
        assert key == "offline" and "tools" not in data
        assert "hidden_session_id" not in str(data) and "has_answer" not in str(data)
        if "response_format" in data:
            assert "private_rubric" not in str(data) and "What was" not in str(data)
            stages.append("extract")
            return response('{"preference":{"0":"favorite fruit"}}')
        if len(data["messages"]) == 2:
            stages.append("answer")
            assert "private_rubric" not in str(data)
            return response("=kiwi")
        stages.append("judge")
        assert "private_rubric" in str(data)
        return response("yes")
    return post


def trial(path, stages, ids, *, split="fresh", workers=1, cap=NANO, limit=12, extend=False, revision=1):
    manifest = dict(ids=["a", "b", "c", "d"], pilot_ids=["d"], population={lm.TYPES[0]: 4},
                    workers=workers, revision=revision)
    return runner.execute(path, [synthetic(k) for k in ids], lambda q, d: [0.9]*len(d),
                          {lm.TYPES[0]: "{} {} {}"}, manifest, cap, limit, split=split,
                          post=fake_transport(stages), extend=extend)


def test_fixed_splits_cover_corpus_without_reusing_development_cases():
    cases = [dict(question_id=f"{k}-{i}" + ("_abs" if i < 2 else ""), question_type=k)
             for k, n in zip(lm.TYPES, (70, 56, 30, 78, 133, 133)) for i in range(n)]
    splits = lm.splits(cases)
    assert splits == lm.splits(cases[::-1])
    assert {k: len(v) for k, v in splits.items()} == {"pilot": 30, "fresh": 60, "holdout": 470, "full": 500}
    assert splits["full"] == splits["holdout"] + splits["pilot"]
    assert splits["holdout"][:60] == splits["fresh"]
    assert Counter(r["question_type"] for r in splits["fresh"]) == dict.fromkeys(lm.TYPES, 10)
    assert len({r["question_id"] for r in splits["full"]}) == 500


def test_resume_mid_question_reuses_successes_and_needs_explicit_budget_extension(tmp_path):
    stages = []
    with pytest.raises(ModelBudgetError):
        trial(tmp_path, stages, "a", limit=2)
    assert stages == ["extract", "answer"]
    incomplete = json.loads((tmp_path / "fresh/report.json").read_bytes())["summary"]
    assert incomplete["total"] == 0 and incomplete["missing"] == ["a"] and "projection" not in incomplete
    with pytest.raises(ValueError):
        trial(tmp_path, stages, "a", limit=3)
    result = trial(tmp_path, stages, "a", limit=3, extend=True)
    assert stages == ["extract", "answer", "judge"]
    assert result["correct"] == 1 and result["cumulative_requests"] == 3
    assert result["labeled_by_channel"] == {"memory": 1}
    assert result["cumulative_upper_usd"] == 3 * 36000/NANO
    assert result["outside_original_pilot"] == [1, 1]


def test_split_growth_counts_cached_questions_once_and_preserves_old_exports(tmp_path):
    stages = []
    first = trial(tmp_path, stages, "ab", workers=2)
    prior = (tmp_path / "fresh/report.json").read_bytes()
    assert first["correct"] == 2 and len(stages) == 6
    full = trial(tmp_path, stages, "abcd", workers=2, split="full")
    assert full["correct"] == 4 and full["reused"] == 2 and full["requests"] == 12
    assert full["outside_original_pilot"] == [3, 3]
    assert full["projection"]["seconds"] == pytest.approx(full["cumulative_seconds"])
    assert len(stages) == 12 and (tmp_path / "fresh/report.json").read_bytes() == prior
    cached = trial(tmp_path, stages, "abcd", workers=2, split="full")
    assert cached["reused"] == 4 and cached["cumulative_requests"] == 12 and len(stages) == 12
    assert cached["projection"]["seconds"] == pytest.approx(full["projection"]["seconds"])
    with (tmp_path / "full/results.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.reader(f))
    assert len(table) == 5 and table[1][6] == "'=kiwi"
    assert [json.loads(line)["hypothesis"] for line in
            (tmp_path / "full/hypotheses.jsonl").read_text(encoding="utf-8").splitlines()] == ["=kiwi"]*4
    assert not json.loads((tmp_path / "full/failures.json").read_bytes())


def test_changed_source_or_damaged_checkpoint_cannot_mix_or_trigger_new_charges(tmp_path):
    stages = []
    trial(tmp_path, stages, "a")
    with pytest.raises(ValueError):
        trial(tmp_path, stages, "ab", revision=2, cap=NANO*2, extend=True)
    with sqlite3.connect(tmp_path / "calls.sqlite3") as db:
        db.execute("UPDATE results SET data='{}'")
    with pytest.raises(ValueError, match="不一致"):
        trial(tmp_path, stages, "ab")
    assert len(stages) == 3


def test_judge_format_retry_is_separate_and_counted():
    sent = []
    def request(phase, messages, ordinal):
        sent.append((phase, ordinal))
        if phase == "judge" and not ordinal:
            return response("?!")
        return fake_transport([])("offline", json.dumps({"messages": messages,
                                **({"response_format": {}} if phase == "extract" else {})}))
    record = lm.evaluate_case(synthetic("q"), lambda q, d: [0.9]*len(d), {lm.TYPES[0]: "{} {} {}"}, request)
    assert record["correct"] and sent[-2:] == [("judge", 0), ("judge", 1)]


def test_out_of_scope_question_and_decreased_caps_stop_before_send(tmp_path):
    path = tmp_path / "budget"
    manifest = dict(ids=["allowed"])
    client = Ledger(path, "offline", manifest, cap_nusd=NANO, max_requests=5, post=lambda *a: pytest.fail("sent"))
    with pytest.raises(ValueError, match="题号"):
        client.request("foreign", "judge", [])
    with pytest.raises(ValueError):
        Ledger(path, "offline", manifest, cap_nusd=NANO*2, max_requests=4, extend=True)
    assert client.usage() == (0, 0)


@pytest.mark.parametrize("flags", [["--execute"], ["--execute", "--budget-usd", "1"],
                                   ["--execute", "--budget-usd", "NaN", "--max-requests", "1"],
                                   ["--run", "../escape"]])
def test_no_paid_default_or_implicit_request_limit(flags, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_longmemeval", "--root", "private/example", *flags])
    monkeypatch.setattr(runner, "prepare", lambda *a: pytest.fail("should stop before data or payment"))
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
