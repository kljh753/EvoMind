"""EM-018. Run from the repository root. Default transport never accesses the network."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from evomind.core.chat import run_turn
from evomind.llm.deepseek_client import DeepSeekClient, budget_status
from evomind.llm.deepseek_transport import MODEL, load_key
from evomind.memory.center import set_mode
from evomind.memory.policy import consolidate
from evomind.storage.store import open_store


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).with_name("memory-holdout-v1.json")
SESSION = "新日记"


def dry_post(_key, body):
    payload = json.loads(body)
    content = '{"candidates":[]}' if "response_format" in payload else "仅验证传输记录。"
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "model": "offline-plumbing", "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


def run_case(path, seeds, case, strategy, key, post):
    with open_store(path) as store:
        ids = {}
        for tag, session, topic, value, kind, date in seeds:
            store.clock = lambda d=date: datetime.fromisoformat(d).replace(tzinfo=UTC)
            ids[tag] = store.remember(session, topic, value, kind)
        store.clock = lambda: datetime(2026, 5, 1, tzinfo=UTC)
        set_mode(store, "review", strategy)
        consolidate(store)
        client = DeepSeekClient(store, key, "0.006", 5, post=post)
        start = monotonic()
        turn = run_turn(store, SESSION, case["text"], partial(client.complete, session=SESSION, turn_id=case["id"]),
                        turn_id=case["id"], profile="general", memory_candidates=True, link_topics=True,
                        adaptive=strategy == "adaptive", history_bytes=4096, budget=1024, max_tool_calls=3)
        elapsed = round((monotonic() - start) * 1000)
        result = turn["result"]
        names = {v: k for k, v in ids.items()}
        read = sorted({names[r["id"]] for r in result["context"]["memory_sources"]})
        tools = [s["call"]["request"]["name"] for s in result["history"]]
        candidates = (turn["memory_extraction"] or {}).get("candidates", [])
        remaining = list(candidates)
        misses = []
        for target in case["write"]:
            match = next((c for c in remaining if target in c["value"] and
                          ("base" not in case or c["base_version"] == ids[case["base"]])), None)
            if match is None:
                misses.append(target)
            else:
                remaining.remove(match)
        ledger = budget_status(store)["requests"]
        return dict(case=case["id"], strategy=strategy, question=case["text"], answer=result["text"],
                    stop=result["stop_reason"], read=read, need=case["need"], tools=tools,
                    unnecessary=sum(t.startswith("memory_") for t in tools) if case["id"] in ("K","T","S") else 0,
                    extraction=turn["memory_extraction"], missed=misses, unexpected=remaining,
                    wrong_base=sum(c.get("base_version") != ids[case["base"]] for c in candidates)
                               if "base" in case else 0,
                    history=result["history"], receipts=ledger, elapsed_ms=elapsed, billed_usd=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, help="结果 JSON 路径，默认写入 private/benchmarks/")
    args = parser.parse_args()
    data = json.loads(DATA.read_text(encoding="utf8"))
    key = load_key() if args.live else "mock"
    if not key:
        parser.error("缺少模型配置")
    output = []
    with TemporaryDirectory() as temp:
        directory = ROOT / "private/em018-live-v1" if args.live else Path(temp)
        if args.live:
            directory.mkdir(exist_ok=False)  # A previous or interrupted paid run may contain reservations.
        aborted = False
        for index, case in enumerate(data["cases"]):
            groups = ("baseline", "adaptive") if index % 2 == 0 else ("adaptive", "baseline")
            for group in groups:
                row = run_case(directory / f"{group}-{case['id']}.db", data["seeds"], case, group, key,
                               None if args.live else dry_post)
                output.append(row)
                if args.live:
                    (directory / f"{group}-{case['id']}.json").write_text(
                        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf8")
                if any(r["status"] != "settled" for r in row["receipts"]):
                    aborted = True
                    break
            if aborted:
                break
    label = "live" if args.live else "dry"
    report = dict(transport=label, model=MODEL if args.live else "offline-plumbing", aborted=aborted,
                  data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(), records=output)
    path = args.output or ROOT / f"private/benchmarks/memory-holdout-{label}-v1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"{label}: {len(output)}/20 groups recorded; halted={aborted}")


if __name__ == "__main__":
    main()
