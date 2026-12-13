"""Recompute EM-018 summaries from synthetic live receipts and explicit semantic grades."""

import argparse
import json
from pathlib import Path
from statistics import median

def summarize(rows, grade, latest):
    assert {r["case"] for r in rows} == set(grade) and len(rows) == len(grade)
    relevant = [r for r in rows if r["need"]]
    hits = sum(len(set(r["need"]) & set(r["read"])) for r in relevant)
    receipts = [receipt for row in rows for receipt in row["receipts"]]
    return dict(answers=[sum(grade[r["case"]][0] for r in rows), len(rows)],
                retrieved_hits=hits, retrieved=sum(len(r["read"]) for r in relevant),
                relevant=sum(len(r["need"]) for r in relevant), latest=[int(latest), 1],
                missed_candidates=sum(len(r["missed"]) for r in rows),
                extra_candidates=sum(len(r["unexpected"]) for r in rows),
                wrong_base=sum(r["wrong_base"] for r in rows),
                unnecessary_dispatched=sum(r["unnecessary"] for r in rows),
                protocol_stops=sum(r["stop"] == "model_protocol_error" for r in rows),
                calls=len(receipts), extraction_calls=sum(r["phase"] == "extraction" for r in receipts),
                input_tokens=sum(r["prompt_tokens"] for r in receipts),
                output_tokens=sum(r["completion_tokens"] for r in receipts),
                estimated_usd=sum(r["estimated_nusd"] for r in receipts) / 1e9,
                elapsed_ms=sum(r["elapsed_ms"] for r in rows), median_ms=median(r["elapsed_ms"] for r in rows),
                billed_usd=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("grades", type=Path)
    args = parser.parse_args()
    data = json.loads(args.receipts.read_text(encoding="utf8"))
    grades = json.loads(args.grades.read_text(encoding="utf8"))
    for group in ("baseline", "adaptive"):
        rows = [r for r in data["records"] if r["strategy"] == group]
        print(group, json.dumps(summarize(rows, grades[group], grades["latest_H"][group]), ensure_ascii=False))
