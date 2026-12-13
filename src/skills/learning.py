"""从本会话成功轨迹提取受限的只读数据流，经过隔离回放后登记。"""

import hashlib
import json

from evomind.tools.executor import tool_parameters
from evomind.core.models import FinalAnswer, ModelProtocolError, ToolRequest
from .validation import run_case, score
from evomind.tools.catalog import QueryIndex


FAMILY = "project_first_author"
# 人工编写的静态技能只用于对照实验。
STATIC_STEPS = (
    ("get_project", "project_id", "task"),
    ("get_paper", "paper_id", "previous.paper_id"),
)


def compile_steps(steps):
    if not isinstance(steps, (tuple, list)) or not 1 <= len(steps) <= 2:
        raise ValueError("作者查询技能需要一到两个只读步骤")
    parameters = tool_parameters()
    outputs = {"get_project": "paper_id", "get_paper": "first_author"}
    available = "project_id"
    binding = "task"
    for step in steps:
        if not isinstance(step, (tuple, list)) or len(step) != 3 or not all(isinstance(v, str) for v in step):
            raise ValueError("技能步骤格式有误")
        name, argument, source = step
        if name not in outputs or parameters.get(name) != argument or argument != available or source != binding:
            raise ValueError("技能包含未支持的工具、参数或数据来源")
        available = outputs[name]
        binding = "previous." + available
    if available != "first_author":
        raise ValueError("技能未产生当前任务要求的第一作者字段")
    steps = tuple(tuple(step) for step in steps)

    def decide(task, history):
        previous = history[-1].reply.result if history else {}
        if "error" in previous:
            return FinalAnswer(previous["message"])
        if len(history) == len(steps):
            if not isinstance(previous.get("first_author"), str):
                raise ModelProtocolError("论文工具回执缺少第一作者")
            return FinalAnswer(f"第一作者是{previous['first_author']}。")
        name, argument, binding = steps[len(history)]
        value = task if binding == "task" else previous.get(binding.removeprefix("previous."))
        if not isinstance(value, str):
            raise ModelProtocolError(f"技能步骤 {name} 缺少所需的上一步字段")
        return ToolRequest(name, {argument: value})

    return decide


def extract_steps(task, record):
    if (not isinstance(record, dict) or record.get("stop_reason") != "final_answer"
            or not isinstance(record.get("history"), list) or len(record["history"]) != 2):
        raise ValueError("需要成功完成两步项目作者查询的运行")
    if "skill_id" in record:
        raise ValueError("这条轨迹已经使用技能，请提供独立示范")
    history = record["history"]
    try:
        paper = history[0]["reply"]["result"]["paper_id"]
        author = history[1]["reply"]["result"]["first_author"]
        if not all(isinstance(v, str) and v.strip() for v in (paper, author)):
            raise ValueError("源回执缺少有效的论文或作者")
        checks = score({"project": task, "paper": paper, "author": author}, record)
        if not all(checks.values()):
            raise ValueError("源轨迹未通过检查：" + "、".join(k for k, ok in checks.items() if not ok))
        steps = []
        for i, exchange in enumerate(history):
            request = exchange["call"]["request"]
            (argument, observed), = request["arguments"].items()
            binding = "task"
            if i:
                prior = history[i - 1]["reply"]["result"]
                fields = [k for k, value in prior.items() if value == observed]
                if len(fields) != 1:
                    raise ValueError("无法确定工具参数的唯一来源")
                binding = "previous." + fields[0]
            steps.append((request["name"], argument, binding))
        return steps
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("源轨迹结构不完整或工具未成功返回") from exc


def validate(steps):
    model = compile_steps(steps)
    cases = [
        {"id": "binding", "project": "V1", "paper": "V9", "author": "甲"},
        {"id": "changed-binding", "project": "V1", "paper": "V8", "author": "乙"},
        {"id": "missing-paper", "project": "V2", "paper": "V7", "author": None},
    ]
    results = []
    for case in cases:
        authors = {case["paper"]: case["author"]} if case["author"] else {}
        index = QueryIndex({case["project"]: case["paper"]}, authors)
        result = run_case(case, index, 2, model=model)
        if not result["passed"]:
            raise ValueError("候选技能回放失败：" + case["id"])
        results.append({"case": case["id"], "checks": result["checks"], "tool_calls": len(result["run"]["trace"])})
    return results


def _digest(definition):
    return hashlib.sha256(definition.encode("utf-8")).hexdigest()


def learn(store, session: str, run_id: int):
    with store.db:
        store.db.execute("BEGIN IMMEDIATE")
        row = store.db.execute("SELECT subject,trace FROM events WHERE session=? AND kind='run' AND id=?",
                               (session, run_id)).fetchone()
        if row is None:
            raise ValueError(f"当前会话找不到运行 #{run_id}")
        steps = extract_steps(row["subject"], json.loads(row["trace"]))
        validation = validate(steps)
        definition = json.dumps({"version": 1, "steps": steps}, separators=(",", ":"))
        digest = _digest(definition)
        store.db.execute("""INSERT INTO skills(session,family,source_run,definition,sha256,validation)
            VALUES (?,?,?,?,?,?) ON CONFLICT(session,family,sha256) DO NOTHING""",
            (session, FAMILY, run_id, definition, digest, json.dumps(validation)))
        row = store.db.execute("SELECT id,source_run FROM skills WHERE session=? AND family=? AND sha256=?",
                               (session, FAMILY, digest)).fetchone()
    return {**dict(row), "family": FAMILY, "sha256": digest, "steps": steps, "validation": validation}


def list_skills(store, session: str):
    rows = store.db.execute("SELECT id,family,source_run,sha256 FROM skills WHERE session=? ORDER BY id DESC", (session,))
    return [dict(r) for r in rows]


def load_skill(store, session: str):
    row = store.db.execute("""SELECT id,definition,sha256 FROM skills WHERE session=? AND family=?
        ORDER BY id DESC LIMIT 1""", (session, FAMILY)).fetchone()
    if row is None:
        raise ValueError("当前会话尚无已验证的作者查询技能，请先用 learn 登记成功轨迹")
    if _digest(row["definition"]) != row["sha256"]:
        raise ValueError("技能定义摘要校验失败")
    definition = json.loads(row["definition"])
    if definition.get("version") != 1:
        raise ValueError("不支持的技能定义版本")
    return row["id"], compile_steps(definition["steps"])
