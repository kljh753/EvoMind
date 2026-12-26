"""Reproducible V1 walkthrough. Synthetic model decisions, actual temporary SQLite and tools."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evomind.context.checkpoint import save_checkpoint
from evomind.context.epochs import load_projection
from evomind.core.chat import run_turn
from evomind.memory.center import change_memory, set_mode
from evomind.memory.citations import answer_memories, rate_memory
from evomind.memory.history import change_access
from evomind.skills.gate import validate
from evomind.skills.library import change_skill, library
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.tools.catalog import QueryIndex, query_registry
from evomind.tools.wasi import WasiPython
from evomind.tools.workspace import Workspace


def answer(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def tool(name, key=None, **args):
    f = {"name":name,"arguments":json.dumps(args,ensure_ascii=False)}
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"type":"function","id":key or name,"function":f}]}}]}


def replay(*responses):
    replies = iter(responses)
    return lambda _:next(replies)


def memory(root):
    with open_store(root/"memory.db") as store:
        set_mode(store,"review","combined")
        version = store.remember("s","配色","浅蓝","preference")
        t = run_turn(store,"s","配色",replay(answer(f"建议浅蓝。\n[[memory:{version},9999]]")),
                     turn_id="a",workspace=True)
        refs = answer_memories(store,"s",t)
        assert [(r["id"],r["cited"]) for r in refs]==[(version,True)]
        rate_memory(store,"s",t["run_id"],version,"helpful")
        change_memory(store,"s",dict(topic="配色",action="correct",version=version,value="浅绿"))
        assert not answer_memories(store,"s",t)
        return {"answer":t["result"]["text"],"cited":version,"visible_after_correction":False}


def continuity(root):
    db = root/"tasks.db"
    with open_store(db) as store:
        set_mode(store,"review","simple")
        project = manage(store,"a",{"action":"create","name":"演示项目"})["id"]
        for name in ("a","b"):
            store.note(name,"准备")
            manage(store,name,{"action":"move","id":project})
        first = run_turn(store,"a","只读归档 B17。"+"早期材料"*140,replay(answer("收到。")),turn_id="a")["run_id"]
        run_turn(store,"a","记录进展",replay(answer("已核对来源。")),turn_id="b",window=0)
        change_access(store,"a","grant")
        state = save_checkpoint(store,"a",source=first,goal="核对归档",constraints=["只读归档 B17"],
                                progress="已找到目录",next_step="核对文件数")
        def provider(payload):
            if getattr(payload,"phase",None)=="summary":
                return answer(json.dumps({"items":[dict(kind="constraint",source=first,quote="只读归档 B17",
                                                      text="归档 B17 只能读取")]}))
            wire = json.dumps(payload,ensure_ascii=False)
            assert "只读归档 B17" in wire and "归档 B17 只能读取" not in wire
            return answer("约束保留。")
        t = run_turn(store,"a","需要注意什么？",provider,turn_id="c",workspace=True,
                     history_bytes=300,compaction="fixed",input_token_limit=6200)
        assert t["result"]["context"]["compaction"]["status"]=="committed"
    with open_store(db) as store:
        epoch = load_projection(store,"a")["epoch"]
        t = run_turn(store,"b","继续任务",replay(tool("read_context",source=str(first)),answer("下一步核对文件数。")),
                     turn_id="resume",workspace=True,budget=8192)
        result = t["result"]
        assert result["context"]["task_checkpoint"]["status"]=="used"
        assert "只读归档 B17" in result["history"][0]["reply"]["result"]["items"][0]["text"]
        change_access(store,"a","revoke")
        denied = run_turn(store,"b","继续任务",None,turn_id="revoked",workspace=True)
        assert denied["result"]["stop_reason"]=="task_checkpoint_unavailable"
        return {"version":state["version"],"epoch":epoch,"resumed_in":"b","after_revoke":denied["result"]["stop_reason"]}


def repair(root,archive):
    folder = root/"exercise"
    folder.mkdir()
    (folder/"calc.py").write_text("def plus(a,b): return a-b\n",encoding="utf8")
    (folder/"test_sum.py").write_text("import unittest,calc\nclass Sum(unittest.TestCase):\n"
        "    def test_plus(self): self.assertEqual(calc.plus(7,3),10)\n",encoding="utf8")
    registry = Workspace(folder,runner=WasiPython(archive,30) if archive else None).registry()
    def provider(p):
        receipts = [json.loads(m["content"]) for m in p["messages"] if m["role"]=="tool"]
        n = len(receipts)
        if archive:
            if n==0:
                return tool("run_tests","before",path="test_sum.py")
            assert receipts[0]["exit_code"]==1 and "FAIL" in receipts[0]["stderr"]
            n -= 1
        if n==0:
            return tool("read_file","read",path="calc.py")
        if n==1:
            return tool("edit_file",path="calc.py",sha256=receipts[-1]["sha256"],old="a-b",new="a+b")
        if n==2:
            return tool("run_tests","after",path="test_sum.py") if archive else tool("read_file","after",path="calc.py")
        if archive:
            assert receipts[-1]["exit_code"]==0 and "OK" in receipts[-1]["stderr"]
        else:
            assert "a+b" in receipts[-1]["text"]
        return answer("已修复并通过隔离单测。" if archive else "已编辑并回读，未运行 Python。")
    with open_store(root/"work.db") as store:
        t = run_turn(store,"s","修复加法",provider,task_tools=registry,max_tool_calls=6,turn_id="fix")
        assert t["status"]=="completed" and "a+b" in (folder/"calc.py").read_text()
        return {**t["result"]["context"]["workspace"],"answer":t["result"]["text"],
                "exit_codes":[step["reply"]["result"]["exit_code"] for step in t["result"]["history"]
                              if step["call"]["request"]["name"]=="run_tests"]}


def skills(root):
    with open_store(root/"skills.db") as store:
        def reflect(p):
            data = json.loads(p["messages"][-1]["content"])
            parent = data["methods"]
            proposal = dict(source=data["experience"]["source"],reason="保留绑定步骤",name="按项目查作者",
                operation="UPDATE" if parent else "CREATE",terms="第一作者 作者查询",description="核实项目作者",
                conditions="有项目编号",steps="根据项目编号查论文，再按论文编号查作者。"+("检查每次回执。" if parent else ""),
                parents=[{"id":r["id"],"version":r["version"]} for r in parent])
            return answer(json.dumps(proposal,ensure_ascii=False))
        def demo(turn,project,paper,name,mid=None):
            tools = query_registry(QueryIndex({project:paper},{paper:name}))
            steps = [tool("get_project",project_id=project),tool("get_paper",paper_id=paper),answer(name)]
            if mid:
                steps.insert(0,tool("read_skill",skill=str(mid)))
            queue = iter(steps)
            provider = lambda p:reflect(p) if getattr(p,"phase",None)=="skill_learning" else next(queue)
            return run_turn(store,"s",project+" 的第一作者",provider,turn_id=turn,window=0,task_tools=tools,
                            learn_skills=True,workspace=True,max_tool_calls=4)
        demo("seed","T1","P1","江")
        first, = library(store)
        mid = first["id"]
        change_skill(store,"s",dict(action="enable",id=mid,version=1))
        result = demo("transfer","T2","P2","韩",mid)
        assert result["result"]["context"]["used_skill"]==dict(id=mid,version=1)
        row, = library(store)
        assert row["version"]==2 and row["active_version"]==1
        cases, replies = [], []
        for project,paper,author in (("T3","P3","陆"),("T4","P4","程")):
            cases.append(dict(id=project,task=project+" 的第一作者",expected=author,projects={project:paper},
                              authors={paper:author},required_tools=["get_project","get_paper"]))
            for text in ("未知",author):
                replies.extend((tool("get_project",project_id=project),tool("get_paper",paper_id=paper),answer(text)))
        check = validate(store,"s",mid,2,json.dumps(cases).encode(),replay=replay(*replies))
        assert check["status"]=="replay_passed"
        assert library(store)[0]["active_version"]==1
        return {"active":1,"pending":2,"gate":check["status"],"verified":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wasi-python",type=Path,help="optionally run real isolated unittest checks")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="evomind-demo-") as directory:
        root = Path(directory)
        result = dict(provider="scripted",live_model_calls=0,memory=memory(root),continuity=continuity(root),
                      workspace=repair(root,args.wasi_python),skills=skills(root))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
