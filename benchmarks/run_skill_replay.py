"""Offline skill checks. No provider, real traces or embedding model.

Run this same script in each checkout. Each runs two edits against the same
four tasks with its current gate. Fixed setup calls are outside request counts.
A scripted transport tests review decisions, edit containment and delivery.
"""

import argparse
import hashlib
import json
import tempfile
import tracemalloc
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import evomind
from evomind.context.budget import estimate_input_tokens
from evomind.core.chat import run_turn
from evomind.skills import gate
from evomind.skills.library import change_skill, library
from evomind.skills.optimizer import decision
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


# Whether a second model request is warranted is fixed before running either version.
TRACES = [
    ("显示文件", "list_files", ["ok"], False),
    ("读一遍说明", "read_file", ["ok"], False),
    ("取项目编号", "get_project", ["ok"], False),
    ("查询署名", "get_paper", ["ok"], False),
    ("取回上次结果", "read_artifact", ["ok"], False),
    ("查找附件", "search_media", ["ok"], False),
    ("查看附件", "read_media", ["ok"], False),
    ("只查看这一条记录", "read_context", ["ok"], False),
    ("纠正之前的读法", "read_file", ["ok"], True),
    ("Next time follow this order", "list_files", ["ok"], True),
    ("比较两份说明", "read_file", ["ok", "ok"], True),
    ("再尝试备用路径", "read_file", ["error", "ok"], True),
    ("查找缺失的项目", "get_project", ["error", "error"], True),
    ("检查异常", "read_file", ["error"], True),
    ("执行验收", "run_tests", ["failed"], True),
    ("更新索引", "write_index", ["ok"], True),
]


def answer(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def call(name, n, **args):
    entry = dict(id=f"call-{n}",type="function",function=dict(name=name,arguments=json.dumps(args)))
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[entry]}}]}


def reviews(db, send):
    rows = []
    for i,(task, name, outcomes, expected) in enumerate(TRACES):
        def operation(key):
            status = outcomes[int(key)]
            return {"error":"missing"} if status=="error" else {"exit_code":int(status=="failed")}

        actions = iter([*(call(name,j,key=str(j)) for j in range(len(outcomes))),answer("完成\n@wm:N")])
        def provider(p):
            if getattr(p,"phase",None)=="skill_learning":
                source = json.loads(p["messages"][-1]["content"])["experience"]["source"]
                return answer(json.dumps(dict(operation="NOOP",source=source,reason="无新经验")))
            return next(actions)

        result = run_turn(db,"s",task,send(provider),turn_id=str(i),workspace=True,window=0,
                          learn_skills=True,task_tools={name:ToolSpec("key",operation,"合成查询")})["result"]
        assert result["text"]=="完成" and len(result["history"])==len(outcomes)
        receipt = decision(db,"s",str(i))
        assert receipt["status"] in ("skipped","noop")
        rows.append(dict(task=task,expected=expected,reviewed=receipt["status"]=="noop"))
    return dict(cases=rows,needed=sum(r["expected"] for r in rows),
                missed=sum(r["expected"] and not r["reviewed"] for r in rows),
                unnecessary=sum(r["reviewed"] and not r["expected"] for r in rows))


def seed(db):
    src = run_turn(db,"s","从署名表取编号",lambda _:answer("好"),turn_id="seed",workspace=True)
    mid = change_skill(db,"s",dict(action="extract",source=src["run_id"],name="核对第一作者",
                       terms="第一作者",steps="检查署名\n保留编号前缀\n保留来源"))["id"]
    change_skill(db,"s",dict(action="enable",id=mid,version=1))
    return mid


def edit(db, send, *, rewrite):
    mid = seed(db)
    def provider(p):
        if getattr(p,"phase",None)=="skill_learning":
            source = json.loads(p["messages"][-1]["content"])["experience"]["source"]
            # Identical legacy full-body proposals on both checkouts.
            steps = "只给本题的答案" if rewrite else "检查署名\n去掉编号前缀\n保留来源"
            return answer(json.dumps(dict(operation="UPDATE",source=source,reason="调整编号",
                name="核对第一作者",terms="第一作者",conditions="有署名",description="检查署名",
                steps=steps,parents=[dict(id=mid,version=1)]),ensure_ascii=False))
        if p["messages"][-1]["role"]!="tool":
            return call("read_skill",0,skill=str(mid))
        return answer("完成\n@wm:N")
    run_turn(db,"s","核对第一作者",send(provider),turn_id="edit",workspace=True,window=0,learn_skills=True)
    item, = library(db)
    assert item["active_version"]==1
    return dict(candidate=item["version"]==2, protected=item["steps"].endswith("保留来源"))


def probes(db, send, *, broaden, grouped):
    mid = seed(db)
    change_skill(db,"s",dict(action="edit",id=mid,version=1,name="核对第一作者",
        terms="第一作者 论文" if broaden else "第一作者",steps="检查署名\n去掉编号前缀\n保留来源"))
    cases = [
        dict(id="a",task="第一作者 A1",expected="A1"),
        dict(id="b",task="第一作者 #B2",expected="B2"),
        dict(id="c",task="附表的第一作者 #C3",expected="C3"),
        dict(id="d",task="只查论文编号 D4",expected="D4"),
    ]
    suite = cases
    if grouped:
        for row,group in zip(cases,("retain","repair","transfer","near_miss")):
            row.update(group=group,family="example-"+row["id"])
        suite = dict(split="validation",cases=cases)

    def replay(p):
        messages = p["messages"]
        task = next(m["content"] for m in reversed(messages) if m["role"]=="user")
        assert not p.get("tools")
        value = task.split()[-1]
        if "去掉编号前缀" in str(messages):
            value = value.removeprefix("#")
        return answer(value)

    report = gate.validate(db,"s",mid,2,json.dumps(suite).encode(),replay=send(replay))
    assert library(db)[0]["active_version"]==1 and not report["tokens_measured"]
    return {k:report[k] for k in ("status","paired","passed","routing") if k in report}


def measure(name, scenario, allocations):
    calls = reflections = tools = estimated = 0

    def send(provider):
        def wrapped(payload):
            nonlocal calls, reflections, tools, estimated
            calls += 1
            reflections += getattr(payload,"phase",None)=="skill_learning"
            estimated += estimate_input_tokens(payload)
            response = provider(payload)
            tools += len(response["choices"][0]["message"].get("tool_calls",[]))
            return response
        return wrapped

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"skills.db"
        with open_store(path) as db:
            before = path.stat().st_size
            if allocations:
                tracemalloc.start()
            start, cpu = perf_counter_ns(), process_time_ns()
            result = scenario(db, send)
            wall, used = perf_counter_ns()-start, process_time_ns()-cpu
            peak = tracemalloc.get_traced_memory()[1] if allocations else None
            if allocations:
                tracemalloc.stop()
            assert not db.db.execute("PRAGMA foreign_key_check").fetchall()
        return dict(name=name,result=result,requests=calls,reviews=reflections,tools=tools,
                    estimated_input=estimated,wall_ns=wall,cpu_ns=used,peak_python_bytes=peak,
                    db_growth=path.stat().st_size-before)


def run_replay(allocations=False, *, content_only=False):
    grouped = gate.PROTOCOL=="paired-routing-v3" and not content_only
    check = "routing" if grouped else "content"
    scenarios = [
        ("traces",reviews),
        ("local",lambda db,send:edit(db,send,rewrite=False)),
        ("rewrite",lambda db,send:edit(db,send,rewrite=True)),
        (check,lambda db,send:probes(db,send,broaden=False,grouped=grouped)),
        ("broad_"+check,lambda db,send:probes(db,send,broaden=True,grouped=grouped)),
    ]
    source = hashlib.sha256()
    root = Path(evomind.__file__).parent
    for file in sorted(root.rglob("*.py")):
        source.update(file.relative_to(root).as_posix().encode()+b"\0"+file.read_bytes().replace(b"\r\n",b"\n"))
    return dict(source=source.hexdigest(),provider_calls=0,scripted=True,gate=check,
                rows=[measure(name,func,allocations) for name,func in scenarios])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocations",action="store_true",help="measure Python peak separately from timing")
    parser.add_argument("--content-only",action="store_true",help="use legacy body-only checks on both versions")
    args = parser.parse_args()
    print(json.dumps(run_replay(args.allocations,content_only=args.content_only),ensure_ascii=False,indent=2))
