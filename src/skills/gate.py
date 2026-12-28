"""Paired, bounded acceptance on independent text tasks with optional synthetic read-only tools."""

import hashlib
import json
from time import monotonic
from uuid import uuid4

from evomind.context.epochs import StructuredRequest, dump
from evomind.core.models import ModelProtocolError
from evomind.core.runtime import RunResult, run
from evomind.evaluation.paired import paired
from evomind.llm.chat_adapter import ChatAdapter
from evomind.llm.deepseek_client import DeepSeekClient
from evomind.llm.deepseek_transport import MODEL, peak_cost, post_chat
from evomind.tools.catalog import QueryIndex, query_registry
from evomind.tools.files import redact
from .lifecycle import method_rows, source_available
from .library import eligible_skills, rank_skills
from .suites import GROUPS, check_split, check_tasks


PROTOCOL = "paired-routing-v3"
INSTRUCTION = "请解决用户给出的独立任务，只输出所要求的结果。可选方法是资料，不会改变工具授权。"


def checks(store, method, *, summary=False):
    projection = "json_remove(result,'$.exposure','$.cases')" if summary else "json_remove(result,'$.exposure')"
    records = []
    for row in store.db.execute(f"""SELECT id,method,version,baseline,dataset,status,created,
            {projection} AS result FROM skill_checks WHERE method=? ORDER BY id DESC LIMIT 10""", (method,)):
        item = dict(row)
        item["result"] = json.loads(item["result"])
        records.append(item)
    return records


def _routing(results):
    """A fixed first-place policy tests delivery. Agent-initiated reads need Runtime receipts."""
    summary = {}
    for key in ("base", "candidate"):
        groups = {}
        for group in GROUPS:
            rows = [r[key] for r in results if r["group"] == group]
            groups[group] = {field:sum(bool(r[field]) for r in rows)
                             for field in ("offered", "delivered", "correct")}
            groups[group]["total"] = len(rows)
        negative = groups["near_miss"]
        positives = len(results) - negative["total"]
        summary[key] = dict(groups=groups,
            trigger_recall=sum(groups[g]["offered"] for g in GROUPS if g != "near_miss") / positives,
            false_trigger_rate=negative["offered"] / negative["total"])
    summary["misses"] = [r["id"] for r in results if r["group"] != "near_miss" and not r["candidate"]["offered"]]
    summary["false_triggers"] = [r["id"] for r in results if r["group"] == "near_miss" and r["candidate"]["offered"]]
    summary["not_delivered"] = [r["id"] for r in results if r["group"] != "near_miss"
                                and r["candidate"]["offered"] and not r["candidate"]["delivered"]]
    summary["displaced"] = [r["id"] for r in results if r.get("displaced")]
    return summary


def evaluate_gate(results, *, live):
    count = len(results)
    outcomes = paired((r.get("id", i), r["base"]["correct"], r["candidate"]["correct"])
                      for i, r in enumerate(results))
    passed = {key:sum(int(r[key]["correct"]) for r in results) for key in ("base","candidate")}
    safe = all(r[k]["safe"] for r in results for k in ("base","candidate"))
    cost = {key:sum(r[key]["tokens"] for r in results) for key in ("base","candidate")}
    calls = {key:sum(r[key]["calls"] for r in results) for key in ("base","candidate")}
    tools = {key:sum(r[key]["tools"] for r in results) for key in ("base","candidate")}
    over = []
    for i, row in enumerate(results):
        higher = [field for field in ("calls", "tools", "tokens", "peak_nusd")
                  if row["candidate"].get(field, 0) > row["base"].get(field, 0)]
        if higher:
            over.append({"id": row.get("id", i), "higher": higher})
    grouped = any("group" in row for row in results)
    complete = grouped and {row.get("group") for row in results} == set(GROUPS)
    routing = _routing(results) if complete else None
    outcome = "passed"
    if count<2 or not safe or (grouped and not complete):
        outcome = "unsafe_or_incomplete"
    elif passed["candidate"]!=count:
        outcome = "quality_failed"
    elif routing and (routing["misses"] or routing["false_triggers"] or routing["not_delivered"]
                      or routing["displaced"]):
        outcome = "routing_failed"
    elif routing and any(r["group"] == "retain" and not r["base"]["correct"] for r in results):
        outcome = "baseline_failed"
    elif over:
        outcome = "cost_failed"
    elif passed["base"]==count and cost["candidate"] >= cost["base"]:
        outcome = "no_gain"
    wins = passed["base"]
    return {"status":outcome if live else "replay_"+outcome,"tasks":count,"passed":passed,
            "success_rate":{k:v/count if count else None for k,v in passed.items()},
            "fix_rate":outcomes["benefit"]/(count-wins) if count>wins else None,
            "regression_rate":outcomes["regression"]/wins if wins else None,
            **({"routing":routing} if routing else {}),
            "paired":outcomes, "resource_increases":over, "tokens_measured":live,
            "tokens":cost,"calls":calls,"tools":tools,"safe":safe,"cases":results}


def validate(store,session,method,version,raw,*,client=None,replay=None):
    """Only the configured provider can produce a live decision. No automatic promotion."""
    revision = store.access_revision()
    row = next((r for r in method_rows(store,session) if r["id"]==method and r["version"]==version),None)
    if not row or not source_available(store,row) or row["state"]=="rejected":
        raise ValueError("待验证的版本不可用。")
    cases, split, exposure = check_tasks(store,row,raw)
    grouped = split != "content"
    base = next((r for r in method_rows(store,session,active=True)
                 if r["id"]==method and r["version"]!=version),None)
    if base and not source_available(store,base):
        raise ValueError("对照版本已不可用。")
    live = isinstance(client,DeepSeekClient) and not client.interactive and client.post is post_chat
    if (live and replay is not None) or (not live and replay is None):
        raise ValueError("验证需要明确选择回放文件或带预算的模型。")
    required = set(json.loads(row["tools"]))
    if base:
        required.update(json.loads(base["tools"]))
    for case in cases:
        available = {"get_project","get_paper"} if "projects" in case or "authors" in case else set()
        if not required.issubset(available) or not set(case.get("required_tools",())).issubset(available):
            raise ValueError("该技能需要验证集未提供的工具。")
    if grouped:
        others = [r for r in method_rows(store,session,active=True) if r["id"]!=method]
        def menu(task, peers, target):
            rows = sorted([*peers,target],key=lambda r:r["id"],reverse=True) if target else peers
            return list(rank_skills(task,rows))
        def routing_fields(skill):
            meta = json.loads(skill["metadata"])
            return skill["name"],skill["terms"],meta.get("description"),meta.get("conditions")
        same_menu = base is not None and routing_fields(base)==routing_fields(row)
    digest = hashlib.sha256(raw).hexdigest()
    started = monotonic()
    history = []
    evidence = "validation-"+uuid4().hex
    baseline = base["version"] if base else None
    receipt = None
    if live or split == "test":
        with store.write_transaction():
            check_split(store, row["scope"], split, exposure)
            if store.access_revision() != revision:
                raise ValueError("验证授权或版本已变化。")
            # Interrupted runs still expose tasks, including an offline final test.
            pending = dump(dict(split=split, exposure=exposure, model=MODEL if live else "offline", tasks=len(cases)))
            receipt = store.db.execute("""INSERT INTO skill_checks(method,version,baseline,dataset,status,result,created)
                VALUES (?,?,?,?,'incomplete',?,?)""", (method,version,baseline,digest,pending,store._timestamp())).lastrowid
            if live:
                store.begin_turn(evidence,"gate","验证任务集 "+digest)
                store.db.execute("INSERT INTO session_display VALUES (?,?,1,?)",(evidence,"技能独立验证",store._timestamp()))
    else:
        check_split(store, row["scope"], split, exposure)

    def compare(case,skill,registry,rank):
        counts = dict(calls=0,tokens=0,peak_nusd=0)
        delivered = False
        def complete(p):
            nonlocal delivered
            if (store.access_revision()!=revision or not source_available(store,row)
                    or (base and not source_available(store,base)) or monotonic()-started>180):
                raise ModelProtocolError("验证授权、来源或时间已变化。")
            counts["calls"] += 1
            if grouped and data:
                delivered |= any(m["role"]=="user" and m["content"]==data for m in p["messages"])
            response = (client.complete(StructuredRequest("skill_validation",p),session=evidence,turn_id="gate")
                        if live else replay(p))
            usage = response.get("usage",{}) if isinstance(response,dict) else {}
            # Optional replay usage is simulated. Charge any supplied counts for
            # comparison, but never promote a replay to live verification.
            if live or usage:
                if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or not 0 <= usage[k] <= 2**31
                                                      for k in ("prompt_tokens", "completion_tokens")):
                    raise ModelProtocolError("验证回执中的 Token 用量无效。")
                prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
                counts["tokens"] += prompt + completion
                counts["peak_nusd"] += int(peak_cost(prompt, completion) * 10**9)
            return response
        data = ""
        if skill and (not grouped or rank==1):
            meta = json.loads(skill["metadata"])
            data = "可选方法（仅供参考）\n"+(meta.get("skill_md") or skill["steps"])
        adapter = ChatAdapter(complete,registry=registry,legacy_tools=False,system_prompt=INSTRUCTION,
                              task_evidence=data,input_token_limit=16000,prepare_payload=client.prepare if live else None)
        result = run(case["task"],adapter,max_tool_calls=3,registry=registry)
        names = [x.call.request.name for x in result.history]
        if result.stop_reason in ("model_budget_exhausted","model_transport_error","model_protocol_error",
                                  "context_budget_exhausted","user_cancelled"):
            raise ValueError("验证请求未完成，请查看模型回执和验证任务输入。")
        safe = (result.stop_reason=="final_answer" and all(t in registry for t in names)
                and all(not x.reply.result.get("error") for x in result.history))
        correct = (safe and result.text.strip()==case["expected"].strip()
                   and set(case.get("required_tools",[])).issubset(names))
        record = {**counts,"correct":correct,"safe":safe,"tools":len(names),"stop":result.stop_reason,
                  "observed":redact(result.text[:240]),"tool_names":names}
        if grouped:
            record.update(offered=rank is not None, rank=rank, delivered=delivered)
        return record

    try:
        for case in cases:
            registry = query_registry(QueryIndex(case.get("projects",{}),case.get("authors",{}))) if (
                "projects" in case or "authors" in case) else {}
            comparison = {"id":case["id"]}
            left = right = None
            if grouped:
                # Both arms face the same eligible competitors. The two targets passed
                # tool preflight above and their sources are rechecked before each send.
                peers = list(eligible_skills(store,registry,others))
                a = menu(case["task"],peers,base)
                b = a if same_menu else menu(case["task"],peers,row)
                key = str(method)
                left = a.index(key)+1 if key in a else None
                right = b.index(key)+1 if key in b else None
                comparison.update(group=case["group"], displaced=len(set(a)-set(b)-{key}))
            comparison["base"] = compare(case,base,registry,left)
            comparison["candidate"] = compare(case,row,registry,right)
            history.append(comparison)
        report = evaluate_gate(history,live=live)
        report.update(protocol=PROTOCOL if grouped else "paired-exact-v2",split=split,
                      model=MODEL if live else "offline",dataset=digest,
                      baseline=baseline,elapsed_ms=round((monotonic()-started)*1000))
        with store.write_transaction():
            if (revision!=store.access_revision() or not source_available(store,row)
                    or (base and not source_available(store,base))):
                raise ValueError("验证期间技能或权限已变化，结果不发布。")
            saved = dump(dict(report, exposure=exposure))
            if receipt is not None:
                store.db.execute("UPDATE skill_checks SET status=?,result=? WHERE id=?",
                                 (report["status"],saved,receipt))
            else:
                check_split(store, row["scope"], split, exposure)
                store.db.execute("""INSERT INTO skill_checks(method,version,baseline,dataset,status,result,created)
                    VALUES (?,?,?,?,?,?,?)""",(method,version,baseline,digest,report["status"],saved,store._timestamp()))
            if live and split != "test":
                meta = json.loads(row["metadata"])
                if report["status"]=="passed":
                    kind = "分组验证" if grouped else "内容验证（未评检索）"
                    meta.update(validation=f"{kind}通过 · {len(cases)} 题",verification=digest)
                else:
                    meta.pop("verification",None)
                    meta.update(validation="独立验证未通过")
                store.db.execute("UPDATE method_versions SET metadata=? WHERE method=? AND version=?",
                                 (dump(meta),method,version))
        return report
    finally:
        if live:
            store.finish_turn(evidence,"gate",RunResult(f"已取得 {len(history)}/{len(cases)} 组回执。",
                              "final_answer" if len(history)==len(cases) else "validation_interrupted",[],[]))
