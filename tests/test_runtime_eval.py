import json
from pathlib import Path

from evomind.evaluation.runtime_eval import run_case, score
from evomind.tools.catalog import QueryIndex, get_project


DATA = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/runtime-v1.json").read_bytes())
CASES = {case["id"]: case for case in DATA["cases"]}


def run_fixture(case_id, budget=3):
    case = CASES[case_id]
    return run_case(case, QueryIndex(**DATA["indexes"][case["index"]]), budget)


def test_only_transient_fault_needs_third_dispatch():
    for case in CASES.values():
        assert run_fixture(case["id"], 2)["passed"] == (not case.get("stale_once", False))
        assert run_fixture(case["id"], 3)["passed"]


def test_correct_answer_without_tools_fails():
    result = {"text": "第一作者是沈宁。", "stop_reason": "final_answer", "trace": [], "history": []}
    checks = score(CASES["e17-updated"], result)
    assert checks["answer"]
    assert not checks["attempts"]
    assert not checks["tool_evidence"]


def test_old_paper_with_correct_answer_fails():
    old = run_fixture("e17-reference")["run"]
    old["text"] = "第一作者是沈宁。"
    checks = score(CASES["e17-updated"], old)
    assert checks["answer"]
    assert not checks["attempts"]
    assert not checks["tool_evidence"]


def test_unmatched_reply_cannot_be_used_as_evidence():
    case = CASES["stale-paper-reply"]
    result = run_fixture(case["id"])["run"]
    result["history"][-1]["reply"]["call_id"] = "stale-call"
    assert not score(case, result)["pairing"]


def test_contradiction_containing_correct_name_fails():
    result = run_fixture("e17-reference")["run"]
    result["text"] = "第一作者不是林悦，是其他人。"
    assert not score(CASES["e17-reference"], result)["answer"]


def test_changed_index_is_scoped_to_case():
    assert run_fixture("e17-updated")["run"]["history"][0]["reply"]["result"] == {"paper_id": "P07"}
    assert get_project("E17") == {"paper_id": "P19"}
