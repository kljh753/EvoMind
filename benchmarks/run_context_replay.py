"""Offline context replay. Run the same file against each checkout.

Each scenario checks the actual model input or a verified tool result, never a
scripted reply as evidence of model quality. Preparation is outside the measured
turn. Use a separate --allocations pass for peak Python heap measurements.
"""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import tempfile
import tracemalloc
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import evomind
from evomind.context.checkpoint import CHECKPOINT_HEADER, save_checkpoint
from evomind.context.limits import TurnLimits
from evomind.core.chat import run_turn
from evomind.llm.deepseek_client import DeepSeekClient
from evomind.memory.center import initialize_memory
from evomind.memory.history import change_access
from evomind.multimodal.media import TurnMedia
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec
from evomind.tools.workspace import Workspace


def answer(text="收到", *, structured=False):
    content = text if structured else text + "\n@wm:N"
    return {"choices":[{"finish_reason":"stop", "message":{"role":"assistant", "content":content}}]}


def call(name, path, n):
    tool = {"id":f"c{n}", "type":"function", "function":{"name":name,"arguments":json.dumps({"path":path})}}
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[tool]}}]}


def offline(*args, **kwargs):
    raise AssertionError("No network transport is allowed")


def scenarios():
    for web, sizes in ((False, (180, 200, 220)), (True, (385, 400, 430))):
        yield "short", web, 0
        for size in sizes:
            yield "correction", web, size
    for size in (2500, 3000, 3200, 3500, 3948, 3949, 5000):
        yield "files", True, size
    for case in ("checkpoint", "outcome", "unrelated", "revoked", "roll"):
        yield case, True, 0


def recovery_scenarios():
    for size in (2200, 7000):
        yield "snapshot", True, size
    for case in ("same", "changed", "deleted", "other_root", "revoked_receipt", "incremental",
                 "origin", "reasons", "public_pages"):
        yield case, True, 0


def recovery_case(store, folder, case, size, ask, seed, observed):
    """Pre-stage the same history. Measure only the next turn and score evidence on the wire."""
    query, options = "继续", {}

    def action(name, n, **args):
        item = {"id":f"c{n}", "type":"function", "function":{"name":name,"arguments":json.dumps(args)}}
        return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[item]}}]}

    def conversation(key, text, *actions):
        replies = iter([*actions, answer()])
        row = ask(key,text,lambda _:next(replies),**options)
        assert row["result"]["stop_reason"] == "final_answer"
        change_access(store,"s","grant")
        return row

    def pages(p):
        return [json.loads(m["content"]) for m in p["messages"] if m["role"]=="tool"]

    if case == "public_pages":
        urls = [f"https://example.org/{n}" for n in range(5)]
        def fetch(url):
            return dict(url=url, title="Fixture", text=url.ljust(4300,"x"), truncated=False)
        options.update(public_only=True, max_tool_calls=8,
                       task_tools={"read_web":ToolSpec("url",fetch,"离线页面",permission="public_web")})
        def public(p):
            data = pages(p)
            if len(data) < len(urls):
                return action("read_web",len(data),url=urls[len(data)])
            names = {tool["function"]["name"] for tool in p["tools"]}
            observed.append([row["url"] for row in data]==urls and "text" in data[-1] and
                            all("text" in row or (row.get("artifact") and "read_artifact" in names) for row in data))
            return answer()
        return "核对五个页面", options, public

    if case == "origin":
        conversation("start","否决自动重试，因为重复扣款。")
        for i in range(8):
            conversation(f"next{i}","继续")
        check = lambda text:"重复扣款" in text
    elif case == "reasons":
        pin, refusal, failure = "禁止改动线上配置。","否决重试，因为扣款不幂等。","方案 A 失败，退出码 17。"
        ids = [seed(i,q,failure if i==2 else "早期资料"*25) for i,q in enumerate(
               [pin,refusal,"检查步骤"]+[f"记录 {i}" for i in range(30)])]
        change_access(store,"s","grant")
        options["compaction"] = "fixed"
        def build(p):
            if getattr(p,"phase",None)=="summary":
                rows = [dict(kind=k,source=ids[i],quote=q,text=q)
                        for i,(k,q) in enumerate(zip(("constraint","decision","attempt"),(pin,refusal,failure)))]
                return answer(json.dumps({"items":rows}),structured=True)
            return answer()
        ask("build","小结",build,**options)
        for n in range(3):
            for j in range(14):
                seed(f"step{n}-{j}",f"记录批次 {n} 第 {j} 页。")
            change_access(store,"s","grant")
            if n<2:
                ask(f"rotate{n}","复核",lambda _:answer(),**options)
        query = "核对历史决定和失败原因"
        check = lambda text: all(s in text for s in (pin,refusal,failure))
    else:
        root = folder/"files"
        root.mkdir()
        path = root/"doc.txt"
        path.write_bytes(b"OLD_SAMPLE".ljust(size or 256,b"x"))
        tools = Workspace(root).registry()
        options["task_tools"] = tools
        if case == "incremental":
            tools["run_tests"] = ToolSpec("path", lambda path:dict(exit_code=1,stderr="PRIVATE_LOG",path=path),
                                          "离线执行",permission="workspace_exec",artifact_scope=tools["read_file"].artifact_scope)
            conversation("check","检查 Q99。",call("run_tests","test.py",0))
            conversation("create","继续",action("create_file",0,path="new.txt",content="sample"))
            check = lambda text: "exit=1" in text and "create_file" in text and "PRIVATE_LOG" not in text
        else:
            conversation("read","检查 doc.txt。",call("read_file","doc.txt",0))
            if case == "deleted":
                path.rename(root/"moved.txt")
            elif case == "other_root":
                new = folder/"other"
                new.mkdir()
                options["task_tools"] = Workspace(new).registry()
            elif case == "revoked_receipt":
                change_access(store,"s","revoke")
            elif case != "same":
                path.write_bytes(b"NEW_SAMPLE".ljust(size or 256,b"x"))
            event = next(e["id"] for e in store.turn_events("s","read") if e["kind"]=="tool_result")
            def read(p):
                results = pages(p)
                if not results:
                    # Ask for the original when the model can see a handle, otherwise reread the file.
                    if case in ("revoked_receipt","other_root"):
                        return action("read_artifact",0,artifact=f"r-{event}")
                    if case == "snapshot":
                        for m in p["messages"]:
                            if m["role"]=="user" and m["content"].startswith("历史回执") and "\n" in m["content"]:
                                for step in json.loads(m["content"].split("\n",1)[1])["steps"]:
                                    if step[0]=="read_file" and len(step)>2:
                                        return action("read_artifact",0,artifact=step[2])
                    return call("read_file","doc.txt",0)
                result = results[0]
                if case == "snapshot":
                    ok = "OLD_SAMPLE" in result.get("text","") and "NEW_SAMPLE" not in str(result)
                elif case in ("revoked_receipt","other_root"):
                    ok = result.get("error")=="artifact_unavailable" and "OLD_SAMPLE" not in str(p["messages"])
                else:
                    state = "unavailable" if case=="deleted" else case
                    ok = result.get("snapshot_state")==state and (
                        bool(result.get("error")) if case=="deleted"
                        else ("NEW_SAMPLE" if case=="changed" else "OLD_SAMPLE") in result["text"])
                observed.append(ok)
                return answer()
            return query,options,read

    def inspect(p):
        assert "response_format" not in p
        observed.append(check(str(p["messages"])))
        return answer()
    return query,options,inspect


def run_case(store, folder, case, web, size, allocations, *, recovery=False):
    initialize_memory(store)
    client = DeepSeekClient(store, "offline", "1", 100, post=offline, max_output=512)

    def ask(key, question, provider, **options):
        if web:
            options.update(window=8, history_bytes=8192, budget=4096, keep_latest_excerpt=True,
                           media=TurnMedia(store, folder, "s", key, [], False))
        return run_turn(store, "s", question, provider, turn_id=key, workspace=True,
                        limits=TurnLimits(), prepare_request=lambda p:client.prepare(p, stream=web), **options)

    def seed(key, text, reply="收到"):
        res = run_turn(store, "s", text, lambda _: answer(reply), turn_id=str(key), workspace=True, window=0)
        assert res["result"]["stop_reason"] == "final_answer"
        return res["run_id"]

    query, options = "继续", {}
    if case == "short":
        seed("start", "只核对 Q99。")
    elif case == "correction":
        seed("start", "先核对 A11。")
        seed("change", "更正，只核对 Q99。", "答"*size)
        for i in range(6 if web else 1):
            seed(i, f"核对第{i}页。", "答"*size)
    elif case == "files":
        root = folder/"files"
        root.mkdir()
        for i in range(8):
            (root/f"f{i}.txt").write_bytes(f"file-{i}".ljust(size, "x").encode())
        query = "依次读取 8 个文本文件，检查每个文件的首行。"
        options.update(task_tools=Workspace(root).registry(), max_tool_calls=8)
    elif case == "outcome":
        tools = {"run_tests": ToolSpec("path", lambda path:{"exit_code":1}, "模拟退出",permission="workspace_exec")}
        replies = iter([call("run_tests", "x.py", 0), answer("测试通过")])
        ask("start", "核对测试", lambda _:next(replies), task_tools=tools)
    elif case in ("checkpoint", "unrelated", "revoked"):
        first = seed("start", "只检查冷备份 B17。")
        for i in range(9):
            seed(i, f"步骤 {i}")
        change_access(store, "s", "grant")
        save_checkpoint(store, "s", goal="核对", source=first, constraints=["冷备份 B17"], next_step="检查登记")
        if case == "unrelated":
            query = "介绍降雨的成因"
        if case == "revoked":
            change_access(store, "s", "revoke")
    elif case == "roll":
        first = seed("start", "禁止覆盖 A11。", "早期资料"*25)
        for i in range(32):
            seed(i, f"检查 {i}", "早期资料"*25)
        change_access(store, "s", "grant")
        def initial(p):
            if getattr(p, "phase", None) == "summary":
                obj = {"items":[{"source":first,"kind":"constraint","quote":"禁止覆盖 A11。","text":"不可覆盖"}]}
                return answer(json.dumps(obj), structured=True)
            return answer()
        created = ask("build", "检查摘要", initial, compaction="fixed")
        assert created["result"]["context"]["compaction"]["source_count"] == 32
        seed("new", "更正，核对 Q99。")
        for i in range(9):
            seed(f"later{i}", f"下一批次 {i}")
        change_access(store, "s", "grant")
        query, options = "复核", {"compaction":"fixed"}

    observed = []
    def provider(p):
        if "response_format" in p:
            raise AssertionError("Unexpected additional model request")
        messages = p["messages"]
        if case == "files":
            receipts = [m for m in messages if m["role"] == "tool"]
            n = len(receipts)
            assert [m["tool_call_id"] for m in receipts] == [f"c{i}" for i in range(n)]
            if n:
                result = json.loads(receipts[-1]["content"])
                observed.append(f"file-{n-1}" in result.get("text", result.get("preview", "")))
            return call("read_file", f"f{n}.txt", n) if n < 8 else answer()
        text = "\n".join(m["content"] for m in messages)
        checks = {
            "short":"Q99" in text, "correction":text.rfind("Q99") > text.rfind("A11"),
            "outcome":"exit=1" in text, "checkpoint":"B17" in text and CHECKPOINT_HEADER in text,
            "unrelated":"B17" not in text, "revoked":"B17" not in text,
            "roll":"禁止覆盖 A11。" in text and "核对 Q99。" in text,
        }
        observed.append(checks[case])
        return answer()

    if recovery:
        query, options, provider = recovery_case(store,folder,case,size,ask,seed,observed)

    def bytes_used():
        return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())

    before = bytes_used()
    if allocations:
        tracemalloc.start()
    wall, cpu = perf_counter_ns(), process_time_ns()
    result = ask("measure", query, provider, **options)["result"]
    elapsed, used = perf_counter_ns()-wall, process_time_ns()-cpu
    peak = None
    if allocations:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    ctx = result["context"]
    requests = ctx["turn_budget"]["requests"]
    assert all(r["phase"]=="answer" and r["estimated_input"]<=32768 for r in requests)
    return dict(case=case, entry="web" if web else "cli", size=size, reason=result["stop_reason"],
                passed=result["stop_reason"]=="final_answer" and len(observed)==(8 if case=="files" else 1)
                       and all(observed), requests=len(requests), tools=len(result["history"]),
                estimated_input=sum(r["estimated_input"] for r in requests),
                last_estimate=ctx["input_budget"][-1]["estimated_input_tokens"],
                status=ctx.get("compaction",{}).get("status"), bytes_added=bytes_used()-before,
                wall_ns=elapsed, cpu_ns=used, peak_bytes=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--recovery", action="store_true", help="Replay evidence recovery and access boundaries")
    args = parser.parse_args()
    os.environ["EVOMIND_EMBEDDING_DIR"] = ""
    rows = []
    for case in recovery_scenarios() if args.recovery else scenarios():
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with open_store(folder/"test.db") as store:
                rows.append(run_case(store, folder, *case, args.allocations, recovery=args.recovery))
    source = Path(evomind.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    print(json.dumps(dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                          source_digest=digest.hexdigest(), passed=sum(row["passed"] for row in rows),
                          total=len(rows), rows=rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
