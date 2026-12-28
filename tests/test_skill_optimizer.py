import json

import pytest

from evomind.core.chat import run_turn
from evomind.memory.history import change_access
from evomind.skills.gate import evaluate_gate, validate
from evomind.skills.library import change_skill, library
from evomind.skills.optimizer import decision
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


def reply(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def call(name, **args):
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"type":"function","id":name,"function":{"name":name,"arguments":json.dumps(args)}}]}}]}


def proposal(p,operation="CREATE",parents=None,**overrides):
    assert p.phase=="skill_learning"
    data = json.loads(p["messages"][-1]["content"])
    assert "raw-secret-data" not in str(data)
    source = data["experience"]["source"]
    fields = dict(source=source,operation=operation,reason="需交叉核对",name="核对文号",terms="核对文号 文号",
                  conditions="处理清单",steps="查文号并核对",description="定位文号",parents=parents or [])
    return reply(json.dumps({**fields,**overrides},ensure_ascii=False))


def ask(store,turn,review,*,session="s",skill=None,private=False,fail=False):
    tools = {"lookup":ToolSpec("query",lambda query:{"text":"raw-secret-data"},"查文号")}
    followup = call("lookup",query="第二条文号")
    followup["choices"][0]["message"]["tool_calls"][0]["id"] = "lookup-2"
    answers = iter([call("read_skill",skill=str(skill)) if skill else call("lookup",query="文号"),
                    followup if fail else reply("完成")])
    def provider(payload):
        if getattr(payload,"phase",None)=="skill_learning":
            return review(payload)
        return next(answers)
    return run_turn(store,session,"核对文号",provider,turn_id=turn,workspace=True,window=0,
                    task_tools=tools,learn_skills=True,max_tool_calls=1 if fail else 3,session_only=private)


def test_opt_in_reflection_reviewed_update_lock_and_revoke(tmp_path):
    with open_store(tmp_path/"a.db") as store:
        first = ask(store,"create",proposal)
        head, = library(store)
        mid = head["id"]
        assert head["active_version"] is None and head["metadata"]["learning_sources"]==[first["run_id"]]
        assert decision(store,"s","create")["status"]=="candidate"
        change_skill(store,"s",dict(action="enable",id=mid,version=1))
        refs = [{"id":mid,"version":1}]
        revise = lambda p:proposal(p,"UPDATE",refs,steps="先核对文号，再清点数量")
        used = ask(store,"revise",revise,skill=mid)
        row, = library(store)
        assert row["version"]==2 and row["active_version"]==1
        assert row["metadata"]["parents"]==refs and used["run_id"] in row["metadata"]["learning_sources"]
        change_skill(store,"s",dict(action="enable",id=mid,version=2))
        change_skill(store,"s",dict(action="lock",id=mid,version=2))
        ask(store,"locked",lambda p:proposal(p,"UPDATE",[{"id":mid,"version":2}]),skill=mid)
        assert decision(store,"s","locked")["status"]=="rejected"
        assert library(store)[0]["version"]==2
        change_access(store,"s","block",first["run_id"])
        assert not library(store)[0]["available"]


def test_reflection_handles_failed_tools_noop_private_and_forged_source(tmp_path):
    with open_store(tmp_path/"a.db") as store:
        def failed(p):
            data = json.loads(p["messages"][-1]["content"])
            assert data["experience"]["outcome"]=="tool_budget_exhausted"
            return proposal(p)
        turn = ask(store,"failure",failed,fail=True)
        assert turn["status"]=="failed" and turn["result"]["stop_reason"]=="tool_budget_exhausted"
        assert decision(store,"s","failure")["status"]=="candidate"
        ask(store,"noop",lambda p:proposal(p,"NOOP"))
        assert decision(store,"s","noop")["status"]=="noop"
        assert ask(store,"forged",lambda p:proposal(p,source=9999))["status"]=="completed"
        assert decision(store,"s","forged")["status"]=="rejected"
        ask(store,"private",pytest.fail,private=True)
        assert not decision(store,"s","private")
        assert len(library(store))==1


def test_multi_skill_merge_and_feedback_are_source_bound(tmp_path):
    with open_store(tmp_path/"a.db") as store:
        refs = []
        for i,name in enumerate(("文号清单","文号复查")):
            t = run_turn(store,"s",name,lambda _:reply("好"),turn_id=name,workspace=True,window=0)
            mid = change_skill(store,"s",dict(action="extract",source=t["run_id"],name=name,
                               terms="文号",steps=f"核查步骤 {i}"))["id"]
            change_skill(store,"s",dict(action="enable",id=mid,version=1))
            refs.append({"id":mid,"version":1})
        def model(p):
            if getattr(p,"phase",None)=="skill_learning":
                return proposal(p,"MERGE",refs)
            count = sum(m["role"]=="tool" for m in p["messages"])
            if count>=2:
                return reply("完成")
            r = call("read_skill",skill=str(refs[count]["id"]))
            r["choices"][0]["message"]["tool_calls"][0]["id"] = f"r{count}"
            return r
        turn = run_turn(store,"s","核对文号",model,turn_id="combine",workspace=True,learn_skills=True)
        assert turn["result"]["context"]["used_skills"]==refs
        merged,a,b = library(store)
        assert merged["metadata"]["operation"]=="MERGE" and not merged["active_version"]
        assert len(a["uses"])==len(b["uses"])==1
        change_skill(store,"s",dict(action="feedback",**refs[0],run=turn["run_id"],note="遗漏来源"))
        cmd = f"复盘技能 #{turn['run_id']}"
        run_turn(store,"s",cmd,pytest.fail,turn_id="unavailable",learn_skills=True)
        assert decision(store,"s","unavailable")["status"]=="rejected"
        change_access(store,"s","grant")
        def review(p):
            assert "遗漏来源" in p["messages"][-1]["content"]
            return proposal(p,"NOOP")
        run_turn(store,"s",cmd,review,turn_id="reflect",learn_skills=True)
        assert decision(store,"s","reflect")["status"]=="noop"


def test_gate_never_labels_scripted_replies_as_verification_and_rejects_overlap(tmp_path):
    with open_store(tmp_path/"a.db") as store:
        source = run_turn(store,"s","生成任务",lambda _:reply("已完成"),turn_id="source",workspace=True)
        mid = change_skill(store,"s",dict(action="extract",source=source["run_id"],name="答题",
                           terms="问题",steps="按要求返回一个字符"))["id"]
        cases = [{"id":str(n),"task":f"独立题 {n}","expected":str(n)} for n in (1,2)]
        replies = iter(["x","1","x","2"])
        def provider(p):
            assert "expected" not in str(p)
            return reply(next(replies))
        result = validate(store,"s",mid,1,json.dumps(cases).encode(),replay=provider)
        assert result["status"]=="replay_passed" and result["passed"]=={"base":0,"candidate":2}
        item, = library(store)
        assert not item["active_version"] and not item["metadata"].get("verification")
        assert item["checks"][0]["status"]=="replay_passed"
        replies = iter([("x", 100), ("1", 180), ("x", 100), ("2", 180)])
        def metered(_):
            text, tokens = next(replies)
            return dict(reply(text), usage=dict(prompt_tokens=tokens - 1, completion_tokens=1))
        report = validate(store, "s", mid, 1, json.dumps(cases).encode(), replay=metered)
        assert report["status"] == "replay_cost_failed" and not report["tokens_measured"]
        assert report["tokens"] == {"base": 200, "candidate": 360}
        assert not library(store)[0]["metadata"].get("verification")
        cases[0]["task"]="生成任务"
        with pytest.raises(ValueError,match="生成"):
            validate(store,"s",mid,1,json.dumps(cases).encode(),replay=pytest.fail)


def test_paired_decision_requires_quality_cost_and_safety():
    def score(**change):
        base = dict(correct=True,safe=True,tokens=50,calls=1,tools=0)
        item = dict(base=base,candidate={**base,**change})
        return evaluate_gate([item,item],live=True)["status"]
    assert score()=="no_gain"
    assert score(tokens=40)=="passed"
    assert score(tokens=40,correct=False)=="quality_failed"
    assert score(tokens=40,safe=False)=="unsafe_or_incomplete"
    assert score(tokens=40,calls=9)=="cost_failed"


@pytest.mark.parametrize("field", ["tokens", "calls", "tools", "peak_nusd"])
def test_skill_gain_cannot_hide_a_per_task_cost_increase(field):
    baseline = dict(correct=True, safe=True, tokens=50, calls=2, tools=1, peak_nusd=20000)
    cases = [dict(id="gain", base={**baseline, "correct": False},
                  candidate={**baseline, field: baseline[field] + 1}),
             dict(id="saving", base=baseline, candidate={**baseline, field: baseline[field] - 1})]
    report = evaluate_gate(cases, live=True)
    assert report["paired"]["net_gain"] == 0.5
    assert report["paired"]["benefit_ids"] == ["gain"]
    assert report["resource_increases"] == [{"id": "gain", "higher": [field]}]
    assert report["status"] == "cost_failed"
    cases[0]["candidate"] = baseline
    assert evaluate_gate(cases, live=True)["status"] == "passed"


def test_gate_reports_help_and_harm_separately():
    ok = dict(correct=True, safe=True, tokens=0, calls=1, tools=0)
    wrong = {**ok, "correct": False}
    report = evaluate_gate([dict(id="a", base=wrong, candidate=ok),
                            dict(id="b", base=ok, candidate=wrong)], live=False)
    assert report["status"] == "replay_quality_failed"
    assert report["paired"]["net_gain"] == 0 and not report["tokens_measured"]
    assert report["paired"]["regression_ids"] == ["b"]


@pytest.mark.parametrize("question,results,signal", [
    ("查看一份目录", [{}], None),
    ("取回上次结果", [{}], None),
    ("以后只按日期排序", [{}], "feedback"),
    ("比较两个文件", [{}, {}], "workflow"),
    ("读取资料", [{"error":"missing"}, {}], "recovery"),
    ("读取资料", [{"error":"missing"}, {"error":"missing"}], "repeated_failure"),
    ("读取资料", [{"exit_code":1}], "failure"),
])
def test_reflection_uses_observed_signals_before_request(tmp_path, question, results, signal):
    with open_store(tmp_path/"traces.db") as store:
        replies = iter(results)
        tools = {"read_file":ToolSpec("path",lambda path:next(replies),"读取测试文件")}
        actions = [call("read_file", path=str(i)) for i in range(len(results))]
        for i, action in enumerate(actions):
            action["choices"][0]["message"]["tool_calls"][0]["id"] = f"read-{i}"
        seen = []
        def model(p):
            if getattr(p,"phase",None)=="skill_learning":
                seen.append(json.loads(p["messages"][-1]["content"])["experience"]["signal"])
                return proposal(p,"NOOP")
            return actions.pop(0) if actions else reply("完整答复")
        turn = run_turn(store,"s",question,model,turn_id="ask",task_tools=tools,learn_skills=True)
        assert turn["result"]["text"]=="完整答复" and len(turn["result"]["history"])==len(results)
        assert seen==([signal] if signal else [])
        assert decision(store,"s","ask")["status"]==("noop" if signal else "skipped")
        if not signal:
            change_access(store,"s","grant")
            run_turn(store,"s",f"复盘技能 #{turn['run_id']}",model,turn_id="prior",learn_skills=True)
            assert seen==["explicit"]


def test_anchored_edit_preserves_routing_rejects_rewrites_and_retries_from_active(tmp_path):
    with open_store(tmp_path/"versions.db") as store:
        ask(store,"start",lambda p:proposal(p,steps="核对文号\n清点\n核对文号"))
        first, = library(store)
        mid = first["id"]
        ref = dict(id=mid,version=1)
        change_skill(store,"s",dict(action="enable",**ref))

        def update(key, old, new):
            def review(p):
                parent, = json.loads(p["messages"][-1]["content"])["methods"]
                assert parent["version"] == 1
                if key in ("duplicate","repair"):
                    assert "user_rejected" in parent["recent_checks"]
                return reply(json.dumps(dict(operation="UPDATE",parents=[ref],reason="补充核验",
                    source=json.loads(p["messages"][-1]["content"])["experience"]["source"],
                    edit={"old":old,"new":new}, terms="扩大匹配", name="改名")))
            ask(store,key,review,skill=mid)
            return decision(store,"s",key)["status"]

        assert update("missing","未找到","插入")=="rejected"
        assert update("ambiguous","核对文号","删除")=="rejected"
        assert update("over","清点","长"*161)=="rejected"
        assert update("lines","清点","清点\n改写")=="rejected"
        ask(store,"rewrite",lambda p:proposal(p,"UPDATE",[ref],steps="重写\n所有步骤"),skill=mid)
        assert decision(store,"s","rewrite")["status"]=="rejected"
        assert update("local","清点","清点库存")=="candidate"
        change_skill(store,"s",dict(action="reject",id=mid,version=2))
        assert update("duplicate","清点","清点库存")=="rejected"
        assert update("repair","清点","清点总数")=="candidate"
        latest, = library(store)
        assert latest["version"]==3 and latest["active_version"]==1
        assert latest["steps"]=="核对文号\n清点总数\n核对文号"
        for k in ("name","terms","tools"):
            assert latest[k]==first[k]
        assert latest["metadata"]["parents"]==[ref]
        assert not latest["metadata"].get("verification")
        assert latest["versions"][1]["metadata"]["review"]=="rejected"
        change_skill(store,"s",dict(action="restore",id=mid,version=3,target=2))
        restored, = library(store)
        assert restored["active_version"]==1 and restored["state"]=="candidate"
        assert restored["metadata"]["restored_from"]==2 and "review" not in restored["metadata"]


def test_skip_ranking_when_no_other_parents_exist(tmp_path,monkeypatch):
    with open_store(tmp_path/"rank.db") as store:
        def unexpected(*args):
            pytest.fail("empty or fully loaded parent menu was ranked again")
        monkeypatch.setattr("evomind.skills.optimizer.rank_text",unexpected)
        ask(store,"create",proposal)
        mid = library(store)[0]["id"]
        change_skill(store,"s",dict(action="enable",id=mid,version=1))
        def review(payload):
            parent, = json.loads(payload["messages"][-1]["content"])["methods"]
            assert parent["id"]==mid
            return proposal(payload,"NOOP")
        ask(store,"loaded",review,skill=mid)
        assert decision(store,"s","loaded")["status"]=="noop"


def test_routine_turn_skips_trace_reload_and_duplicate_submission(tmp_path,monkeypatch):
    path = tmp_path/"skip.db"
    with open_store(path) as store:
        monkeypatch.setattr("evomind.skills.optimizer._trace",lambda *_:pytest.fail("unexpected reflection"))
        replies = iter([call("read_file",path="example.txt"),reply("已查收")])
        tools = {"read_file":ToolSpec("path",lambda path:{"text":"example"},"只读")}
        turn = run_turn(store,"s","取回上次结果",lambda _:next(replies),
                        turn_id="one",learn_skills=True,task_tools=tools)
        assert turn["result"]["text"]=="已查收"
    with open_store(path) as store:
        again = run_turn(store,"s","取回上次结果",pytest.fail,turn_id="one",learn_skills=True)
        assert again["run_id"]==turn["run_id"]
        receipt, = store.db.execute("SELECT source,status,request_sha256 FROM skill_decisions")
        assert tuple(receipt)==(turn["run_id"],"skipped",None)
