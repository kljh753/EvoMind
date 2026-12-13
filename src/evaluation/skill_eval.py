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
from evomind.skills.validation import run_case
from evomind.skills.learning import STATIC_STEPS, compile_steps, learn, load_skill
from evomind.storage.store import open_store
from evomind.tools.catalog import QueryIndex


def _index(case):
    return QueryIndex({case["project"]: case["paper"]} if case["paper"] else {},
                      {case["paper"]: case["author"]} if case["author"] else {})


def evaluate(raw):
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
    return {"dataset": data["version"], "sha256": hashlib.sha256(raw).hexdigest(),
            "code_sha256": {f: hashlib.sha256((Path(__file__).resolve().parents[1] / f).read_bytes()).hexdigest() for f in files},
            "training_trace": asdict(reference), "skill": skill, "groups": groups, "max_tool_calls_per_test": 3,
            "elapsed_seconds": perf_counter() - start, "model_calls": 0, "model_tokens": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/skill-reuse-v1.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.dataset.read_bytes())
    for group in report["groups"]:
        print(f"{group['mode']}：通过 {group['passed']}/{group['total']}，{group['tool_calls']} 次工具分派")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
