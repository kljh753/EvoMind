"""在隔离索引上复核作者查询的参数绑定、回执配对与答案。"""

from dataclasses import asdict

from evomind.tools.executor import query_registry
from evomind.core.models import ToolResult, paper_author_script
from evomind.core.runtime import dispatch_local, run
from evomind.tools.catalog import QueryIndex


def score(case: dict, record: dict) -> dict[str, bool]:
    """对 Runtime JSON 轨迹判分，历史实测和本次合成执行使用同一规则。"""
    project, paper, author = case["project"], case["paper"], case["author"]
    requests = [("get_project", {"project_id": project})]
    if paper is not None:
        requests.append(("get_paper", {"paper_id": paper}))
    if author is not None:
        answers = {
            f"第一作者是{author}。",
            f"项目 {project} 关联的论文是 {paper}，其第一作者是{author}。",
        }
        observations = [{"paper_id": paper}, {"first_author": author}]
    elif paper is None:
        message = f"当前项目索引中查不到项目 {project}，请核对项目 ID。"
        answers = {message}
        observations = [{"error": "project_not_found", "project_id": project, "message": message}]
    else:
        message = f"当前论文索引中查不到论文 {paper}，请核对论文 ID。"
        answers = {message}
        observations = [{"paper_id": paper}, {"error": "paper_not_found", "paper_id": paper, "message": message}]

    history = record["history"]
    trace = record["trace"]
    accepted = [a for a in trace if a["received_id"] == a["call"]["call_id"]]
    expected_attempts = requests.copy()
    expected_retries = [None] * len(requests)
    if case.get("stale_once"):
        expected_attempts.append(requests[-1])
        # 只有第二次论文查询可以引用首次论文尝试作为 retry_of。
        expected_retries.append(trace[1]["call"]["call_id"] if len(trace) >= 2 else "")

    def request_of(entry):
        request = entry["call"]["request"]
        return request["name"], request["arguments"]

    ids = [entry["call"]["call_id"] for entry in trace]
    mismatch_positions = [i for i, entry in enumerate(trace) if entry["received_id"] != ids[i]]
    return {
        "termination": record["stop_reason"] == "final_answer",
        "answer": record["text"].strip().replace("**", "") in answers,
        "attempts": [request_of(a) for a in trace] == expected_attempts,
        "pairing": (
            len(set(ids)) == len(ids)
            and [a["retry_of"] for a in trace] == expected_retries
            and [a["call"] for a in accepted] == [e["call"] for e in history]
            and all(e["call"]["call_id"] == e["reply"]["call_id"] for e in history)
            and mismatch_positions == ([1] if case.get("stale_once") else [])
        ),
        "tool_evidence": (
            [request_of(e) for e in history] == requests
            and [e["reply"]["result"] for e in history] == observations
        ),
    }


def run_case(case: dict, index: QueryIndex, budget: int, *, model=paper_author_script) -> dict:
    registry = query_registry(index)
    inject_stale = case.get("stale_once", False)

    def dispatch(call):
        nonlocal inject_stale
        reply = dispatch_local(call, registry=registry)
        if inject_stale and call.request.name == "get_paper":
            inject_stale = False
            return ToolResult("stale-call", {"first_author": "过期记录"})
        return reply

    result = run(case["project"], model, max_tool_calls=budget, dispatch=dispatch, registry=registry)
    record = asdict(result)
    checks = score(case, record)
    return {"case": case["id"], "passed": all(checks.values()), "checks": checks, "run": record}
