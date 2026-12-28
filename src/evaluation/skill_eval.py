"""提取、验证、留出测试分开运行；对照已有脚本、静态技能和轨迹提取技能。"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evomind.tools.executor import query_registry
from evomind.core.models import paper_author_script
from evomind.core.runtime import run
from evomind.evaluation.paired import compare_cases
from evomind.skills.validation import run_case, score
from evomind.skills.learning import STATIC_STEPS, compile_steps, learn, load_skill
from evomind.storage.store import open_store
from evomind.tools.catalog import QueryIndex


def _index(case):
    return QueryIndex({case["project"]: case["paper"]} if case["paper"] else {},
                      {case["paper"]: case["author"]} if case["author"] else {})


def _chat_case(store, case, turn_id, *, paper_only=False):
    """A deterministic reader exercises the real menu and receipts, without seeing the answer key."""
    from evomind.core.chat import run_turn

    project = case["project"]
    task = project + (" 只查论文编号，不查第一作者" if paper_only else " 的第一作者")

    def call(name, **args):
        tool = {"type": "function", "id": name, "function": {"name": name, "arguments": json.dumps(args)}}
        return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [tool]}}]}

    def complete(payload):
        menu = {t["function"]["name"]: t["function"] for t in payload.get("tools", ())}
        receipts = [json.loads(m["content"]) for m in payload["messages"] if m["role"] == "tool"]
        if not receipts and "read_skill" in menu and not paper_only:
            ids = menu["read_skill"]["parameters"]["properties"]["skill"]["enum"]
            return call("read_skill", skill=ids[0])
        last = receipts[-1] if receipts else {}
        sequence = ["get_project", "get_paper"]
        if receipts and "steps" in receipts[0]:
            # The scripted reader can follow only this fixture's two-tool method.
            # An incomplete or incompatible skill must not count as adopted.
            skill = receipts[0]
            if not skill["steps"] or skill["next"] is not None or skill["tools"] != sequence:
                return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "方法不适用"}}]}
            sequence = skill["tools"]
        if not receipts or "steps" in last:
            return call(sequence[0], project_id=project)
        if "error" in last:
            text = last["message"]
        elif "first_author" in last:
            text = f"第一作者是{last['first_author']}。"
        elif paper_only:
            text = last["paper_id"]
        else:
            return call(sequence[1], paper_id=last["paper_id"])
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}

    return run_turn(store, "demo", task, complete, turn_id=turn_id, workspace=True, window=0,
                    task_tools=query_registry(_index(case)), max_tool_calls=3)


def _runtime_transfer(data):
    from evomind.skills.library import change_skill

    # Transport retry injection belongs to run_case. Exercise an opposite instruction
    # on the same subject here to check that offering a method does not force loading it.
    cases = [(c["id"], c, False) for c in data["cases"] if not c.get("stale_once")]
    sample = next((case for _, case, _ in cases if case["paper"]), None)
    if sample:
        cases.append(("paper-only", sample, True))
    arms = {}
    with open_store(Path(":memory:")) as store:
        train = _chat_case(store, data["training"], "training")
        mid = change_skill(store, "demo", dict(action="extract", source=train["run_id"]))["id"]
        for arm in ("base", "candidate"):
            if arm == "candidate":
                change_skill(store, "demo", dict(action="enable", id=mid, version=1))
            rows = arms[arm] = []
            for key, case, paper_only in cases:
                run_result = _chat_case(store, case, arm + "-" + key, paper_only=paper_only)["result"]
                ctx = run_result["context"]
                tools = [step["call"]["request"]["name"] for step in run_result["history"]]
                offered = any(r["id"] == mid for r in ctx.get("skill_matches", ()))
                loaded = {"id": mid, "version": 1} in ctx.get("used_skills", ())
                if paper_only:
                    passed = (tools == ["get_project"] and run_result["text"] == case["paper"]
                              and run_result["stop_reason"] == "final_answer")
                else:
                    task_run = run_result.copy()
                    for field in ("history", "trace"):
                        task_run[field] = [step for step in run_result[field]
                                           if step["call"]["request"]["name"] != "read_skill"]
                    passed = all(score(case, task_run).values())
                rows.append(dict(id=key, passed=passed, offered=offered, loaded=loaded, tools=tools,
                                 should_load=not paper_only,
                                 sequence_after_load=loaded and tools == ["read_skill", "get_project", "get_paper"]
                                 and passed, requests=len(ctx["input_budget"]),
                                 estimated_input=sum(b["estimated_input_tokens"] for b in ctx["input_budget"])))
    totals = {name: dict(offered=sum(r["offered"] for r in rows), loaded=sum(r["loaded"] for r in rows),
                         sequence_after_load=sum(r["sequence_after_load"] for r in rows),
                         requests=sum(r["requests"] for r in rows), tools=sum(len(r["tools"]) for r in rows),
                         estimated_input=sum(r["estimated_input"] for r in rows)) for name, rows in arms.items()}
    # Attribute an observed gain only when that same task has a successful read receipt.
    gains = compare_cases(arms["base"], arms["candidate"])
    loaded = {r["id"] for r in arms["candidate"] if r["loaded"]}
    counts = dict(offered_not_read=[r["id"] for r in arms["candidate"] if r["offered"] and not r["loaded"]],
                  missed_reads=[r["id"] for r in arms["candidate"] if r["should_load"] and not r["loaded"]],
                  false_reads=[r["id"] for r in arms["candidate"] if not r["should_load"] and r["loaded"]],
                  gains_after_read=[key for key in gains["benefit_ids"] if key in loaded],
                  regressions_after_read=[key for key in gains["regression_ids"] if key in loaded])
    return {**arms, "paired": gains, "reads": counts, "totals": totals, "scripted": True}


def evaluate(raw, *, runtime=False):
    data = json.loads(raw)
    train = data["training"]
    train_values = {train[k] for k in ("project", "paper", "author")}
    if any(train_values.intersection(c[k] for k in ("project", "paper", "author")) for c in data["cases"]):
        raise ValueError("评测数据与提取示范存在重合")
    start = perf_counter()
    registry = query_registry(_index(train))
    reference = run(train["project"], paper_author_script, registry=registry)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "skills.db"
        with open_store(path) as store:
            source = store.save_run("demo", train["project"], reference)
            skill = learn(store, "demo", source)
        with open_store(path) as store:
            _, learned = load_skill(store, "demo")
    groups = []
    for mode, model in [("no_library", paper_author_script), ("static", compile_steps(STATIC_STEPS)), ("learned", learned)]:
        rows = [run_case(c, _index(c), 3, model=model) for c in data["cases"]]
        groups.append({"mode": mode, "passed": sum(r["passed"] for r in rows), "total": len(rows),
                       "tool_calls": sum(len(r["run"]["trace"]) for r in rows), "cases": rows})
    files = ("evaluation/skill_eval.py", "skills/learning.py", "storage/store.py", "evaluation/runtime_eval.py", "core/runtime.py", "core/models.py", "tools/catalog.py", "tools/executor.py", "skills/validation.py", "storage/values.py")
    files += ("evaluation/paired.py",)
    if runtime:
        files += ("core/chat.py", "skills/library.py", "skills/lifecycle.py", "core/retrieval.py", "llm/chat_adapter.py")
    return {"dataset": data["version"], "sha256": hashlib.sha256(raw).hexdigest(),
            **({"runtime": _runtime_transfer(data)} if runtime else {}),
            "learned_vs": {g["mode"]: compare_cases(g["cases"], groups[-1]["cases"], key="case")
                           for g in groups[:-1]},
            "code_sha256": {f: hashlib.sha256((Path(__file__).resolve().parents[1] / f).read_bytes()).hexdigest() for f in files},
            "training_trace": asdict(reference), "skill": skill, "groups": groups, "max_tool_calls_per_test": 3,
            "elapsed_seconds": perf_counter() - start, "model_calls": 0, "model_tokens": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/skill-reuse-v1.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runtime", action="store_true", help="同时回放真实技能菜单、按需加载和反向约束")
    args = parser.parse_args()
    report = evaluate(args.dataset.read_bytes(), runtime=args.runtime)
    for group in report["groups"]:
        print(f"{group['mode']}：通过 {group['passed']}/{group['total']}，{group['tool_calls']} 次工具分派")
    print("learned vs", json.dumps(report["learned_vs"], ensure_ascii=False))
    if args.runtime:
        print("scripted runtime", json.dumps(report["runtime"]["paired"], ensure_ascii=False))
        print("scripted totals", json.dumps(report["runtime"]["totals"]))
        print("scripted read receipts", json.dumps(report["runtime"]["reads"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
