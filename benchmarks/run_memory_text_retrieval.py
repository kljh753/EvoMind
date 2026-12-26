"""Score the current text retriever against fixed relevance and EvidenceRef labels."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from evomind.core.runtime import RunResult
from evomind.core import retrieval, semantic
from evomind.evaluation import paired
from evomind.memory import evidence, history, notes, policy
from evomind.storage import projects, store as storage
from evomind.storage.values import MEMORY_TYPES, normalized


DATASET = Path(__file__).with_name("memory-text-retrieval-v1.json")
TOP_K = 6
METHODS = ("keyword", "bm25", "embedding", "hybrid")


def seed_corpus(store, fixture):
    for project, sessions in fixture["projects"].items():
        project_id = projects.manage(store, sessions[0], {"action": "create", "name": project})["id"]
        for session in sessions:
            store.note(session, "合成会话")
            projects.manage(store, session, {"action": "move", "id": project_id})

    corpus = {}
    for memory in fixture["memories"]:
        key, quote = memory["id"], memory["quote"]
        ref = memory["evidence_ref"]
        text = memory.get("source_text", quote)
        kind = memory["type"]
        if (
            key in corpus or ref["kind"] != "user" or kind not in MEMORY_TYPES or kind == "plan"
            or not quote or memory["value"] not in quote or text.count(quote) != 1
        ):
            raise ValueError(f"Invalid memory or evidence annotation for {key}")
        start = text.index(quote)
        ref = dict(ref, start=start, end=start + len(quote))
        session, turn_id = ref["session"], ref["turn_id"]
        if not store.begin_turn(session, turn_id, text):
            raise ValueError(f"Duplicate evidence turn for {key}")
        store.finish_turn(session, turn_id, RunResult("已登记合成来源。", "final_answer", [], []))
        trace = json.dumps(dict(value_turn=turn_id, source_turn=turn_id, start=ref["start"], end=ref["end"]))
        # The corpus represents already-confirmed notes, independent of extraction.
        with store.write_transaction():
            version = store._append(
                session, "memory", normalized(memory["topic"]), memory["value"], kind, trace,
                condition=normalized(memory.get("condition", "")), valid_until=memory.get("valid_until"),
            )
        corpus[key] = dict(version=version, evidence_ref=ref, quote=quote)
    for session in fixture["grant_sessions"]:
        history.change_access(store, session, "grant")
    for session in fixture["revoke_sessions"]:
        history.change_access(store, session, "revoke")
    return corpus


def verify_evidence(store, session, annotation):
    ref = {"kind": "memory", "version": annotation["version"]}
    note = evidence.resolve_evidence(store, session, ref)
    if note is None or note["evidence"] != annotation["evidence_ref"]:
        return False
    original = evidence.resolve_evidence(store, session, note["evidence"])
    return original is not None and original["text"] == annotation["quote"]


def score_case(store, case, corpus, ids_by_version, retrieve):
    session, query = case["session"], case["query"]
    relevant = case["relevant"]
    excluded = case.get("excluded", [])
    if (
        len(relevant) != len(set(relevant)) or set(relevant) & set(excluded)
        or set(relevant + excluded) - corpus.keys()
    ):
        raise ValueError(f"Invalid relevance annotation for {case['id']}")
    for key in relevant:
        if not verify_evidence(store, session, corpus[key]):
            raise ValueError(f"Unresolvable gold evidence for {case['id']}: {key}")

    rows = []
    for row in retrieve(store, query, scope=session)[:TOP_K]:
        key = ids_by_version.get(row["id"])
        rows.append(dict(id=key, version=row["id"], topic=row["subject"],
                         evidence_verified=key is not None and verify_evidence(store, session, corpus[key])))
    returned = [row["id"] for row in rows]
    rank = next((rank for rank, key in enumerate(returned, 1) if key in relevant), None)
    missing = [key for key in relevant if key not in returned]
    irrelevant = [row["version"] for row in rows if row["id"] not in relevant]
    excluded_returned = [key for key in excluded if key in returned]
    evidence_failures = [row["version"] for row in rows if not row["evidence_verified"]]
    issues = []
    for name, applies in (("missing_relevant", missing), ("irrelevant_results", irrelevant),
                          ("excluded_result", excluded_returned), ("unverified_evidence", evidence_failures),
                          ("relevant_below_first", rank is not None and rank > 1)):
        if applies:
            issues.append(name)
    return dict(**case, ranked=rows, first_relevant_rank=rank, missing=missing, irrelevant_versions=irrelevant,
                excluded_returned=excluded_returned, evidence_failures=evidence_failures, issues=issues)


def rate(count, total):
    return dict(count=count, total=total, rate=count / total if total else None)


def summarize(cases):
    positive = [case for case in cases if case["relevant"]]
    negative = [case for case in cases if not case["relevant"]]
    exclusions = [case for case in cases if case.get("excluded")]
    returned = sum(len(case["ranked"]) for case in cases)
    expected = sum(len(case["relevant"]) for case in positive)
    found = sum(len(case["relevant"]) - len(case["missing"]) for case in positive)
    verified = sum(row["evidence_verified"] for case in cases for row in case["ranked"])
    return {
        **{f"hit_at_{k}": rate(sum(0 < (case["first_relevant_rank"] or 0) <= k for case in positive), len(positive))
           for k in (1, 3, TOP_K)},
        f"micro_recall_at_{TOP_K}": rate(found, expected),
        "correct_empty": rate(sum(not case["ranked"] for case in negative), len(negative)),
        "excluded_leak_cases": rate(sum(bool(case["excluded_returned"]) for case in exclusions), len(exclusions)),
        "verified_returned_evidence": rate(verified, returned),
    }


def evaluate(raw, *, retrieve=policy.search_current):
    fixture = json.loads(raw)
    if len({case["id"] for case in fixture["cases"]}) != len(fixture["cases"]):
        raise ValueError("Duplicate case IDs")
    now = datetime.fromisoformat(fixture["seed_at"])
    with TemporaryDirectory(prefix="evomind-text-retrieval-") as directory:
        db_path = Path(directory) / "retrieval.sqlite3"
        with storage.open_store(db_path, clock=lambda: now) as store:
            corpus = seed_corpus(store, fixture)
        now = datetime.fromisoformat(fixture["as_of"])
        ids_by_version = {annotation["version"]: key for key, annotation in corpus.items()}
        with storage.open_store(db_path, clock=lambda: now) as store:
            cases = [score_case(store, case, corpus, ids_by_version, retrieve) for case in fixture["cases"]]
    modules = (policy, evidence, notes, history, projects, storage, retrieval, semantic, paired)
    fingerprints = {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                    for module in modules}
    fingerprints[Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(dataset=fixture["version"], dataset_sha256=hashlib.sha256(raw).hexdigest(),
                retriever=f"{retrieve.__module__}.{retrieve.__name__}", top_k=TOP_K,
                seed_at=fixture["seed_at"], as_of=fixture["as_of"], model_calls=0, model_tokens=0, code_sha256=fingerprints,
                corpus=corpus, metrics=summarize(cases), cases=cases)


def compare(base, candidate):
    if base["dataset_sha256"] != candidate["dataset_sha256"] or base["top_k"] != candidate["top_k"]:
        raise ValueError("配对检索要求相同题集和返回上限。")

    def score(row, k):
        if row["excluded_returned"] or row["evidence_failures"]:
            return False
        if not row["relevant"]:
            return not row["ranked"]
        return 0 < (row["first_relevant_rank"] or 0) <= k

    def group(positive, k):
        rows = [[r for r in report["cases"] if positive is None or bool(r["relevant"]) == positive]
                for report in (base, candidate)]
        return paired.compare_cases(*rows, score=lambda row: score(row, k))

    return {"hit_at_1": group(True, 1), "hit_at_6": group(True, TOP_K),
            "correct_empty": group(False, TOP_K), "hit_or_empty": group(None, TOP_K)}


def measure(raw, method, encoder_dir=None):
    encoder = semantic.LocalEncoder(encoder_dir) if encoder_dir else None
    item_bytes = 0

    def ranked(store, query, *, scope):
        nonlocal item_bytes
        rows = policy.search_current(store, query, scope=scope, method=method, encoder=encoder)
        # Same dated representation for both arms, before any reader budget clipping.
        item_bytes += sum(len(json.dumps(policy.MemoryReader.entry(r, dated=True),
                                         ensure_ascii=False).encode("utf8")) for r in rows[:TOP_K])
        return rows

    report = evaluate(raw, retrieve=ranked)
    report.update(method=method, dated_item_bytes=item_bytes)
    if encoder_dir:
        report["encoder_sha256"] = {}
        for filename in ("model.onnx", "tokenizer.json"):
            with (encoder_dir / filename).open("rb") as stream:
                report["encoder_sha256"][filename] = hashlib.file_digest(stream, "sha256").hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=METHODS, default="keyword")
    parser.add_argument("--baseline", choices=METHODS, help="Pair with a built-in retriever on the same cases")
    parser.add_argument("--encoder-dir", type=Path, help="Existing local ONNX model for the candidate only")
    args = parser.parse_args()
    if args.encoder_dir and args.method not in ("embedding", "hybrid"):
        parser.error("--encoder-dir requires --method embedding or hybrid")
    raw = args.dataset.read_bytes()
    report = measure(raw, args.method, args.encoder_dir)
    if args.baseline:
        base = measure(raw, args.baseline)
        report["baseline"] = {key: base[key] for key in ("method", "metrics", "dated_item_bytes", "cases")}
        report["paired"] = compare(base, report)
        print("paired retrieval", json.dumps(report["paired"], ensure_ascii=False))
        print("dated item bytes", base["dated_item_bytes"], report["dated_item_bytes"])
    print(f"{report['dataset']}: {len(report['cases'])} cases, {len(report['corpus'])} memory versions")
    for name, result in report["metrics"].items():
        print(f"{name}: {result['count']}/{result['total']}")
    for case in report["cases"]:
        if case["issues"]:
            print(f"{case['id']}: {', '.join(case['issues'])}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
