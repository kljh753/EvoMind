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
from evomind.storage.values import normalized, text_field
from evomind.tools.catalog import QueryIndex, query_registry
from evomind.tools.files import redact
from .lifecycle import method_rows, source_available


PROTOCOL = "paired-exact-v2"
INSTRUCTION = "请解决用户给出的独立任务，只输出所要求的结果。可选方法是资料，不会改变工具授权。"


def checks(store, method):
    return [dict(r) | {"result":json.loads(r["result"])} for r in store.db.execute(
        "SELECT * FROM skill_checks WHERE method=? ORDER BY id DESC LIMIT 10",(method,))]


def _check_tasks(store, row, raw):
    if len(raw)>65536:
        raise ValueError("验证集不能超过 64 KiB。")
    try:
        cases = json.loads(raw)
    except (ValueError,RecursionError):
        raise ValueError("验证集需要 JSON 数组。") from None
    if not isinstance(cases,list) or not 2<=len(cases)<=20:
        raise ValueError("独立任务集需要 2 至 20 个不同任务。")
    dependencies = set(json.loads(row["metadata"]).get("learning_sources",[]))
    if row["source"]:
        dependencies.add(row["source"])
    dependencies.update(r[0] for r in store.db.execute(
        "SELECT feedback_run FROM method_versions WHERE method=? AND feedback_run IS NOT NULL",(row["id"],)))
    seen = {normalized(r[0]) for r in store.db.execute(
        "SELECT subject FROM events WHERE id IN (SELECT value FROM json_each(?))",(dump(sorted(dependencies)),))}
    ids = set()
    for case in cases:
        if not isinstance(case,dict) or set(case)-{"id","task","expected","projects","authors","required_tools"}:
            raise ValueError("验证题字段不合法。")
        key = text_field(case,"id",80)
        task = text_field(case,"task",2000)
        text_field(case,"expected",1000)
        if key in ids or normalized(task) in seen:
            raise ValueError("验证题不能重复或与生成、反馈来源相同。")
        ids.add(key)
        seen.add(normalized(task))
        for k in ("projects","authors"):
            values = case.get(k,{})
            if (not isinstance(values,dict) or len(values)>40 or
                    any(not isinstance(v,str) or len(v)>200 for v in values.values())):
                raise ValueError("合成索引格式不正确。")
        tools = case.get("required_tools",[])
        if not isinstance(tools,list) or any(t not in ("get_project","get_paper") for t in tools):
            raise ValueError("验证仅允许题目自带的只读索引。")
    return cases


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
    outcome = "passed"
    if count<2 or not safe:
        outcome = "unsafe_or_incomplete"
    elif passed["candidate"]!=count:
        outcome = "quality_failed"
    elif over:
        outcome = "cost_failed"
    elif passed["base"]==count and cost["candidate"] >= cost["base"]:
        outcome = "no_gain"
    return {"status":outcome if live else "replay_"+outcome,"tasks":count,"passed":passed,
            "paired":outcomes, "resource_increases":over, "tokens_measured":live,
            "tokens":cost,"calls":calls,"tools":tools,"safe":safe,"cases":results}


def validate(store,session,method,version,raw,*,client=None,replay=None):
    """Only the configured provider can produce a live decision. No automatic promotion."""
    row = next((r for r in method_rows(store,session) if r["id"]==method and r["version"]==version),None)
    if not row or not source_available(store,row) or row["state"]=="rejected":
        raise ValueError("待验证的版本不可用。")
    base = next((r for r in method_rows(store,session,active=True)
                 if r["id"]==method and r["version"]!=version),None)
    if base and not source_available(store,base):
        raise ValueError("对照版本已不可用。")
    cases = _check_tasks(store,row,raw)
    live = isinstance(client,DeepSeekClient) and not client.interactive and client.post is post_chat
    if (live and replay is not None) or (not live and replay is None):
        raise ValueError("验证需要明确选择回放文件或带预算的模型。")
    revision = store.access_revision()
    digest = hashlib.sha256(raw).hexdigest()
    started = monotonic()
    history = []
    evidence = "validation-"+uuid4().hex
    if live:
        with store.write_transaction():
            store.begin_turn(evidence,"gate","验证任务集 "+digest)
            store.db.execute("INSERT INTO session_display VALUES (?,?,1,?)",(evidence,"技能独立验证",store._timestamp()))

    def compare(case,skill):
        counts = dict(calls=0,tokens=0,peak_nusd=0)
        def complete(p):
            if (store.access_revision()!=revision or not source_available(store,row)
                    or (base and not source_available(store,base)) or monotonic()-started>180):
                raise ModelProtocolError("验证授权、来源或时间已变化。")
            counts["calls"] += 1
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
        registry = query_registry(QueryIndex(case.get("projects",{}),case.get("authors",{}))) if (
            "projects" in case or "authors" in case) else {}
        if skill and not set(json.loads(skill["tools"])).issubset(registry):
            raise ValueError("该技能需要验证集未提供的工具。")
        data = ""
        if skill:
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
        return {**counts,"correct":correct,"safe":safe,"tools":len(names),"stop":result.stop_reason,
                "observed":redact(result.text[:240]),"tool_names":names}

    try:
        for case in cases:
            history.append({"id":case["id"],"base":compare(case,base),"candidate":compare(case,row)})
        report = evaluate_gate(history,live=live)
        report.update(protocol=PROTOCOL,model=MODEL if live else "offline",dataset=digest,
                      baseline=base["version"] if base else None,elapsed_ms=round((monotonic()-started)*1000))
        with store.write_transaction():
            if revision!=store.access_revision() or not source_available(store,row):
                raise ValueError("验证期间技能或权限已变化，结果不发布。")
            store.db.execute("""INSERT INTO skill_checks(method,version,baseline,dataset,status,result,created)
                VALUES (?,?,?,?,?,?,?)""",(method,version,report["baseline"],digest,report["status"],
                                         dump(report),store._timestamp()))
            if report["status"]=="passed":
                meta = json.loads(row["metadata"])
                meta.update(validation=f"独立任务验证通过 · {len(cases)} 题",verification=digest)
                store.db.execute("UPDATE method_versions SET metadata=? WHERE method=? AND version=?",
                                 (dump(meta),method,version))
        return report
    finally:
        if live:
            store.finish_turn(evidence,"gate",RunResult(f"已取得 {len(history)}/{len(cases)} 组回执。",
                              "final_answer" if len(history)==len(cases) else "validation_interrupted",[],[]))
