"""在临时 SQLite 库回放合成记忆事件，比较会话窗口与长期记忆。"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evomind.context.builder import build_context
from evomind.evaluation.paired import compare_cases
from evomind.storage.store import open_store


def evaluate(raw: bytes, selector: str = "paraphrase") -> dict:
    data = json.loads(raw)
    start = perf_counter()
    groups = []
    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "memory.sqlite3"
        sources = {}
        for number, event in enumerate(data["events"], 1):
            stamp = datetime.fromisoformat(event["date"] + "T12:00:00+00:00")
            with open_store(db_path, clock=lambda: stamp) as store:
                if "forget" in event:
                    store.forget(event["forget"])
                elif "note" in event:
                    store.note(event["session"], event["note"])
                else:
                    sources[number] = store.remember(event["session"], event["topic"], event["value"], event["type"])

        for mode in ("window", "memory"):
            rows = []
            with open_store(db_path) as store:
                for case in data["cases"]:
                    ctx = build_context(store, case["session"], case["query"], at=case.get("at"), mode=mode,
                                        window=2, budget=case.get("budget", 256), selector=selector)
                    values = [fact["value"] for fact in ctx.facts]
                    ids = [fact["id"] for fact in ctx.facts]
                    wanted = [sources[n] for n in case["sources"]]
                    if wanted:
                        expected_answer = "；".join(
                            f"{data['events'][n - 1]['topic']}：{value}（来源 {data['events'][n - 1]['session']} #{sources[n]}）"
                            for n, value in zip(case["sources"], case["expected"], strict=True)
                        )
                    else:
                        expected_answer = case.get("abstention", "证据不足。")
                    rows.append({
                        "id": case["id"], "expected": case["expected"], "values": values,
                        "expected_sources": wanted, "sources": ids, "answer": ctx.answer(), "expected_answer": expected_answer,
                        "context_bytes": ctx.size, "omitted": ctx.omitted,
                        "passed": values == case["expected"] and ids == wanted and ctx.answer() == expected_answer,
                    })
            groups.append({"mode": mode, "passed": sum(r["passed"] for r in rows), "total": len(rows),
                           "context_bytes": sum(r["context_bytes"] for r in rows), "cases": rows})
    files = ("storage/store.py", "context/builder.py", "evaluation/memory_eval.py", "evaluation/paired.py",
             "context/paraphrase.py", "storage/values.py")
    return {
        "dataset": data["version"], "sha256": hashlib.sha256(raw).hexdigest(), "selector": selector,
        "code_sha256": {f: hashlib.sha256((Path(__file__).resolve().parents[1] / f).read_bytes()).hexdigest() for f in files},
        "window_size": 2, "default_evidence_budget_bytes": 256, "groups": groups,
        "memory_vs_window": compare_cases(groups[0]["cases"], groups[1]["cases"]),
        "elapsed_seconds": perf_counter() - start, "model_calls": 0, "model_tokens": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/memory-v1.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selector", choices=("literal", "qualified", "paraphrase"), default="paraphrase")
    args = parser.parse_args()
    report = evaluate(args.dataset.read_bytes(), args.selector)
    for group in report["groups"]:
        failed = [c["id"] for c in group["cases"] if not c["passed"]]
        print(f"{group['mode']}：{group['passed']}/{group['total']}，未通过 {failed}")
    print("memory vs window", json.dumps(report["memory_vs_window"], ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
