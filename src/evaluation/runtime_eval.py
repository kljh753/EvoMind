"""从仓库根目录运行 python -m evomind.evaluation.runtime_eval。全部查询使用合成数据。"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from evomind.tools.catalog import QueryIndex
from evomind.skills.validation import run_case, score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/runtime-v1.json"))
    parser.add_argument("--output", type=Path, help="保存逐项判分与合成轨迹")
    parser.add_argument("--replay-e17", type=Path, help="单独复核已保存的 E17 实测报告")
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    dataset = json.loads(raw)
    report = {"dataset": dataset["version"], "sha256": hashlib.sha256(raw).hexdigest(), "mode": "offline"}
    ok = True
    if args.replay_e17:
        archived = json.loads(args.replay_e17.read_text(encoding="utf-8"))
        case = next(c for c in dataset["cases"] if c["id"] == "e17-reference")
        checks = score(case, archived["run"])
        ok = all(checks.values())
        report["replay"] = {"case": case["id"], "passed": ok, "checks": checks}
        print(f"历史 E17 轨迹复核：{checks}")
    else:
        started = perf_counter()
        source_root = Path(__file__).resolve().parents[1]
        report["source_sha256"] = {
            name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
            for name in ("evaluation/runtime_eval.py", "tools/executor.py", "tools/catalog.py", "core/runtime.py", "core/models.py", "skills/validation.py")
        }
        groups = []
        for budget in (2, 3):
            rows = [
                run_case(case, QueryIndex(**dataset["indexes"][case["index"]]), budget)
                for case in dataset["cases"]
            ]
            failures = [r["case"] for r in rows if not r["passed"]]
            passed = len(rows) - len(failures)
            groups.append({"tool_budget": budget, "passed": passed, "total": len(rows), "cases": rows})
            print(f"工具预算 {budget}：{passed}/{len(rows)} 通过；失败样例 {failures}")
            if budget == 3:
                ok = not failures
        report["groups"] = groups
        report["elapsed_seconds"] = perf_counter() - started
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
