"""EM-019: deterministic lexical retrieval ablation over current confirmed versions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evomind.memory.policy import search_current
from evomind.storage.store import open_store


def evaluate(store, queries, exact, idf):
    records = []
    for query, relevant in queries:
        rows = search_current(store, query, exact=exact, idf=idf)
        topics = [r["subject"] for r in rows]
        hits = len(set(relevant) & set(topics))
        rank = next((i for i, t in enumerate(topics, 1) if t in relevant), None)
        records.append(dict(query=query, expected=relevant, returned=topics, versions=[r["id"] for r in rows],
                            hits=hits, rr=1 / rank if rank else 0))
    hits = sum(r["hits"] for r in records)
    relevant = sum(len(r["expected"]) for r in records)
    retrieved = sum(len(r["returned"]) for r in records)
    return dict(hits=hits, returned=retrieved, relevant=relevant, precision=hits/retrieved if retrieved else 0,
                recall=hits/relevant, mrr=sum(r["rr"] for r in records)/sum(bool(r["expected"]) for r in records),
                correct_empty=sum(not r["expected"] and not r["returned"] for r in records),
                empty_cases=sum(not r["expected"] for r in records), records=records)


if __name__ == "__main__":
    fixture = json.loads(Path(__file__).with_name("memory-ranking-v1.json").read_text(encoding="utf8"))
    with TemporaryDirectory() as folder, open_store(Path(folder) / "test.db") as store:
        for topic, value in fixture["records"]:
            store.remember("合成手册", topic, value, "fact")
        groups = {name: evaluate(store, fixture["queries"], exact, idf)
                  for name, exact, idf in [("original", False, False), ("idf", False, True),
                                           ("exact", True, False), ("combined", True, True)]}
    print(json.dumps(groups, ensure_ascii=False, indent=2))
