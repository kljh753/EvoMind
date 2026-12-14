"""Validate the pinned LongMemEval_S corpus. Only --execute enables external requests."""

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from threading import Event
from time import monotonic

from evomind.core.semantic import CorpusEncoder, LocalEncoder
from evomind.evaluation import longmemeval as lm
from evomind.evaluation.longmemeval_budget import Ledger, NANO
from evomind.llm.deepseek_transport import MODEL, load_key


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize(results, calls, sizes, elapsed):
    kinds = {case["question_id"]: case["question_type"] for case in results}
    scored = Counter(kinds.values())
    correct = Counter(case["question_type"] for case in results if case["correct"])
    positive = [r["retrieval"] for r in results if not r["abstention"] and r["retrieval"]["gold_sessions"]]
    usage = Counter()
    for c in calls:
        info = c["usage"] or {}
        for key in ("prompt_tokens", "prompt_cache_hit_tokens", "completion_tokens"):
            usage[key] += info.get(key, 0) or 0
    evidence = Counter()
    for record in positive:
        evidence.update(record.get("by_channel", {}))
    phases = Counter()
    valid, kept = Counter(), Counter()
    retries = len({c["qid"] for c in calls if c["phase"] == "judge" and c.get("ordinal", 0) > 0})
    for row in results:
        phases.update(row["timings"])
        selection = row.get("evidence", {}).get("selection", {})
        valid.update(selection.get("valid", {}))
        kept.update(selection.get("kept", {}))
        retries += selection.get("compact_retries", 0)
    report = dict(
        total=len(results), correct=sum(correct.values()), elapsed_seconds=elapsed,
        accuracy=sum(correct.values()) / len(results) if results else None,
        labeled_by_channel=evidence, stage_seconds=phases,
        by_type={k: dict(total=scored[k], correct=correct[k], population=sizes.get(k, 0)) for k in lm.TYPES},
        abstentions=[sum(r["correct"] for r in results if r["abstention"]), sum(r["abstention"] for r in results)],
        history_hit_at_5=[sum(d["history_hit_at_5"] for d in positive), len(positive)],
        all_sessions_in_prompt=[sum(d["session_hits"] == d["gold_sessions"] for d in positive), len(positive)],
        full_labeled_messages=[sum(d["full_message_hits"] for d in positive), sum(d["labeled_messages"] for d in positive)],
        requests=len(calls), phases=Counter(c["phase"] for c in calls), usage=usage,
        charged_upper_usd=sum(c["charged"] for c in calls)/NANO,
        estimated_usd=sum(c["estimate"] if c["estimate"] is not None else c["charged"] for c in calls)/NANO,
        failed_requests=sum(c["status"] != "ok" for c in calls),
        format_retries=retries, valid_candidates=valid, selected_candidates=kept,
    )
    if results and all(scored[k] for k in sizes) and all(c["qid"] in kinds for c in calls):
        # Reweight the balanced pilot by the real type distribution of the S split.
        weight = {k: sizes[k] / scored[k] for k in sizes}
        projected = {metric: sum(c[metric] * weight[kinds[c["qid"]]] for c in calls)/NANO
                     for metric in ("charged", "estimate") if all(c[metric] is not None for c in calls)}
        work = [sum(r["timings"].values()) for r in results]
        scaled = sum(w * weight[r["question_type"]] for w, r in zip(work, results))
        report["projection"] = dict(total_questions=sum(sizes.values()), usd=projected,
                                    seconds=elapsed * scaled / sum(work) if sum(work) else None)
    return report


def prepare(root, workers, split="pilot"):
    assets = root / "assets"
    dataset = json.loads(lm.verified(assets / "longmemeval_s_cleaned.json", lm.DATA_SHA))
    if len(dataset) != 500:
        raise ValueError("需要 LongMemEval_S cleaned 完整 500 题。")
    judge = lm.templates(assets / "evaluate_qa.py")
    lm.verified(root / "model" / "model.onnx", lm.ENCODER_SHA)
    lm.verified(root / "model" / "tokenizer.json", lm.TOKENIZER_SHA)
    encoder = CorpusEncoder(LocalEncoder(root / "model"))
    groups = lm.splits(dataset)
    selected = groups[split]
    sizes = Counter(case["question_type"] for case in dataset)
    for case in selected:
        now = lm.timestamp(case["question_date"])
        if (not lm.turns(case["haystack_dates"], case["haystack_sessions"], now)
                or len(case["haystack_session_ids"]) != len(case["haystack_sessions"])):
            raise ValueError("数据格式异常，禁止发送。")
    repo = Path(__file__).resolve().parents[1]
    files = [Path(__file__).resolve(), *sorted((repo / "src").rglob("*.py"))]
    sources = {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    manifest = dict(seed=lm.SEED, model=MODEL, workers=workers, population=sizes, python=platform.python_version(),
                    packages={p: version(p) for p in ("numpy", "onnxruntime", "tokenizers")},
                    data=lm.DATA_SHA, judge=lm.JUDGE_SHA, encoder=lm.ENCODER_SHA, tokenizer=lm.TOKENIZER_SHA,
                    git_head=revision, source_hashes=sources, ids=[c["question_id"] for c in groups["full"]],
                    pilot_ids=[c["question_id"] for c in groups["pilot"]],
                    fresh_ids=[c["question_id"] for c in groups["fresh"]])
    return selected, encoder, judge, manifest


def export(out, summary, results, calls):
    out.mkdir(exist_ok=True)
    write_json(out / "report.json", dict(summary=summary, cases=results))
    write_json(out / "receipts.json", calls)
    write_json(out / "failures.json", [row for row in results if not row["correct"]])
    costs = Counter()
    for call in calls:
        costs[call["qid"]] += call["estimate"] if call["estimate"] is not None else call["charged"]
    with (out / "hypotheses.jsonl").open("w", encoding="utf-8") as answers, \
            (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["题号", "题型", "拒答题", "判对", "问题", "参考答案", "模型回答", "标注消息",
                         "完整送达", "记忆", "直接历史", "配对原话", "相邻原文", "前一版本", "估算美元", "单题秒数"])
        for row in results:
            answers.write(json.dumps({k: row[k] for k in ("question_id", "hypothesis")}, ensure_ascii=False) + "\n")
            diag = row["retrieval"]
            counts = diag["by_channel"]
            values = [row[k] for k in ("question_id", "question_type", "abstention", "correct", "question",
                                       "reference", "hypothesis")]
            # Model text and data can start with spreadsheet formula characters.
            safe = ["'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                    for v in values]
            writer.writerow([*safe, diag["labeled_messages"], diag["full_message_hits"],
                             *(counts.get(k, 0) for k in ("memory", "history", "pair", "neighbor", "previous")),
                             costs[row["question_id"]] / NANO, round(sum(row["timings"].values()), 3)])


def execute(out, selected, encoder, judge, manifest, cap, limit, *, split, extend=False, post=None):
    out.mkdir(exist_ok=True, parents=True)
    transport = {} if post is None else {"post": post}
    ledger = Ledger(out / "calls.sqlite3", load_key() if post is None else "offline", manifest,
                    cap_nusd=cap, max_requests=limit, extend=extend, **transport)
    write_json(out / "manifest.json", manifest)
    stop = Event()
    workers = manifest["workers"]
    started = monotonic()
    start_utc = datetime.now(UTC).isoformat()
    ids = [item["question_id"] for item in selected]
    id_set = set(ids)
    cached = ledger.completed(id_set)
    todo = iter(case for case in selected if case["question_id"] not in cached)

    def task(case):
        def request(phase, messages, ordinal):
            if stop.is_set():
                raise InterruptedError("已在发送前停止。")
            return ledger.request(case["question_id"], phase, messages, ordinal)
        try:
            ledger.save(lm.evaluate_case(case, encoder, judge, request))
        except BaseException:
            stop.set()
            raise

    error = None
    done = len(cached)
    with ThreadPoolExecutor(workers) as pool:
        pending = set()
        try:
            while True:
                while not stop.is_set() and len(pending) < workers:
                    case = next(todo, None)
                    if case is None:
                        break
                    pending.add(pool.submit(task, case))
                if not pending:
                    break
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    if future.exception():
                        if error is None or isinstance(error, InterruptedError):
                            error = future.exception()
                    else:
                        done += 1
                count, used = ledger.usage()
                print(f"{done}/{len(ids)}  {count} cumulative requests  peak incl. reserves "
                      f"USD {used/NANO:.5f}  {monotonic()-started:.1f}s", flush=True)
        except BaseException as exc:
            error = exc
        finally:
            stop.set()
    elapsed = monotonic() - started
    results = ledger.completed(id_set)
    ordered = [results[qid] for qid in ids if qid in results]
    all_calls = ledger.receipts()
    calls = [c for c in all_calls if c["qid"] in id_set]
    total_seconds = ledger.finish(start_utc, split, elapsed, len(ordered) - len(cached), len(cached))
    summary = summarize(ordered, calls, manifest["population"], elapsed)
    summary.update(split=split, target=len(ids), reused=len(cached), started=start_utc, workers=workers,
                   finished=datetime.now(UTC).isoformat(), budget_usd=cap/NANO, max_requests=limit,
                   cumulative_requests=len(all_calls), cumulative_upper_usd=sum(c["charged"] for c in all_calls)/NANO,
                   cumulative_seconds=total_seconds, missing=[k for k in ids if k not in results])
    if hasattr(encoder, "stats"):
        summary["semantic_cache"] = encoder.stats()
    if error or len(ordered) != len(ids) or len(all_calls) != len(calls):
        summary.pop("projection", None)
    elif summary.get("projection", {}).get("seconds") is not None and elapsed:
        # Previous executions may have completed many of these cases before resume.
        summary["projection"]["seconds"] *= total_seconds / elapsed
    development = set(manifest["pilot_ids"])
    unseen = [r for r in ordered if r["question_id"] not in development]
    summary["outside_original_pilot"] = [sum(r["correct"] for r in unseen), len(unseen)]
    export(out / split, summary, ordered, calls)
    print(json.dumps({k: v for k, v in summary.items() if k != "missing"}, indent=2), flush=True)
    if error:
        raise error
    if len(ordered) != len(ids):
        raise RuntimeError("有题目未完成。")
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=("pilot", "fresh", "holdout", "full"), default="pilot")
    cli.add_argument("--run", default="memory-v3", help="共享预算及断点目录名")
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--budget-usd", type=Decimal, default=Decimal("0"))
    cli.add_argument("--max-requests", type=int, default=0)
    cli.add_argument("--extend-budget", action="store_true", help="显式提高同一账本的累计上限")
    args = cli.parse_args()
    out = args.root / "runs" / args.run
    private = Path("private").resolve()
    if (not args.root.resolve().is_relative_to(private) or not out.resolve().is_relative_to(private)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.run)):
        cli.error("请使用 private/ 下的独立目录和有效运行名。")
    if args.execute and (not args.budget_usd.is_finite() or not Decimal("0.000000001") <= args.budget_usd < Decimal(2**63)/NANO
                         or not 0 < args.max_requests < 2**63):
        cli.error("付费执行必须同时指定累计 --budget-usd 和 --max-requests。")
    selected, encoder, judge, manifest = prepare(args.root, args.workers, args.split)
    print(f"LongMemEval_S cleaned: {args.split} {len(selected)}/500, seed={lm.SEED}, "
          f"abstentions={sum(map(lm.abstention, selected))}, model={MODEL}", flush=True)
    if args.execute:
        execute(out, selected, encoder, judge, manifest, int(args.budget_usd * NANO), args.max_requests,
                split=args.split, extend=args.extend_budget)
    else:
        print("Validated local files only. No API calls.")


if __name__ == "__main__":
    main()
