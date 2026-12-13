import pytest

from benchmarks.run_memory_text_retrieval import DATASET, evaluate
from evomind.core.retrieval import rank_text
from evomind.memory.policy import search_current


def test_fixed_keyword_benchmark_records_relevance_and_evidence():
    report = evaluate(DATASET.read_bytes())
    cases = {case["id"]: case for case in report["cases"]}
    metrics = report["metrics"]
    assert len(cases) == 26 and len(report["corpus"]) == 18
    assert metrics["hit_at_1"] == {"count": 12, "total": 20, "rate": 0.6}
    assert metrics["hit_at_6"]["count"] == 15
    assert metrics["micro_recall_at_6"]["total"] == 22
    assert metrics["excluded_leak_cases"]["count"] == 0
    assert metrics["verified_returned_evidence"]["rate"] == 1
    assert report["model_calls"] == 0

    assert cases["backup-paraphrase"]["missing"] == ["atlas-backup"]
    assert cases["shift-distractor"]["first_relevant_rank"] == 2
    assert cases["unasked-aspect"]["irrelevant_versions"]
    assert cases["granted-peer"]["ranked"][0]["evidence_verified"]
    assert report["corpus"]["atlas-db"]["evidence_ref"]["start"] > 0


def test_same_topic_results_with_wrong_versions_do_not_count_as_hits():
    def wrong_versions(store, query, *, scope):
        if scope == "atlas" and query == "数据库选型":
            current = search_current(store, query, scope=scope)[0]["id"]
            return [row for row in store.versions(query) if row["id"] != current]
        return search_current(store, query, scope=scope)

    report = evaluate(DATASET.read_bytes(), retrieve=wrong_versions)
    case = next(case for case in report["cases"] if case["id"] == "atlas-current-db")
    assert case["first_relevant_rank"] is None
    assert case["missing"] == ["atlas-db"]
    assert case["excluded_returned"] == ["atlas-db-old", "birch-db"]
    assert case["evidence_failures"] == [row["version"] for row in case["ranked"]]
    assert report["metrics"]["excluded_leak_cases"]["count"] == 1


@pytest.mark.parametrize("method", ["bm25","embedding","hybrid"])
def test_ranking_always_filters_versions_and_grants_before_scoring(method):
    def retrieve(store,query,*,scope):
        return search_current(store,query,scope=scope,method=method)
    report = evaluate(DATASET.read_bytes(),retrieve=retrieve)
    assert report["metrics"]["excluded_leak_cases"]["count"] == 0
    assert report["metrics"]["verified_returned_evidence"]["rate"] == 1
    assert report["metrics"]["hit_at_1"]["count"] >= 12
    assert report["metrics"]["correct_empty"]["count"] >= 5


def test_injected_word_vectors_are_ranked_independently_of_keyword_matches():
    vectors = {"car":{0:1},"automobile":{0:0.98,1:0.01},"novel":{1:1}}
    docs = [(1,"novel",""),(2,"automobile","")]
    assert not rank_text("car",docs,method="bm25")
    assert rank_text("car",docs,vectors=vectors) == [2]
    assert not rank_text("unrelated",docs,vectors=vectors)
    assert rank_text("localRoot",[(1,"local_root","")],method="bm25") == [1]
