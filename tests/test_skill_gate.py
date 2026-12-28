"""Synthetic paired probes. No provider, production database or real skill is used."""

import json

import pytest

from evomind.__main__ import main
from evomind.core.chat import run_turn
from evomind.memory.history import change_access
from evomind.skills.gate import validate
from evomind.skills.library import change_skill, library
from evomind.skills.optimizer import decision
from evomind.storage.store import open_store


def answer(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def read(mid):
    call = {"id":"load","type":"function","function":{"name":"read_skill","arguments":json.dumps({"skill":str(mid)})}}
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[call]}}]}


def skill(db, name, terms, steps):
    task = "创建样本" + name
    src = run_turn(db,"s",task,lambda _:answer("完成"),turn_id=task,workspace=True,window=0)
    mid = change_skill(db,"s",dict(action="extract",source=src["run_id"],name=name,terms=terms,steps=steps))["id"]
    change_skill(db,"s",dict(action="enable",id=mid,version=1))
    return mid


def seed(db, *, broaden=False):
    mid = skill(db,"核对第一作者","第一作者","核对署名\n旧步骤")
    terms = "第一作者 论文" if broaden else "第一作者"
    change_skill(db,"s",dict(action="edit",id=mid,version=1,name="核对第一作者",terms=terms,
                            steps="核对署名\n旧步骤" if broaden else "核对署名\n新步骤"))
    return mid


def suite(split="validation", prefix=""):
    cases = [dict(id=prefix+group, group=group, family=prefix+"case-"+group, task=prefix+task, expected="verified")
             for group,task in (("retain","甲第一作者"),("repair","乙第一作者"),
                               ("transfer","丙第一作者"),("near_miss","只查论文编号"))]
    return dict(split=split,cases=cases)


def raw(data):
    return json.dumps(data,ensure_ascii=False).encode()


def replay(p):
    messages = p["messages"]
    assert all(token not in str(p) for token in ("verified","case-repair","near_miss","旁路私有资料"))
    assert not p.get("tools")
    if "只查论文编号" in messages[-1]["content"]:
        assert "旧步骤" not in str(p) and "新步骤" not in str(p)
    return answer("old" if "乙第一作者" in str(p) and "旧步骤" in str(p) else "verified")


def test_grouped_gate_checks_delivery_without_extra_calls_or_promotion(tmp_path):
    path = tmp_path/"probe.db"
    with open_store(path) as db:
        mid = seed(db)
        report = validate(db,"s",mid,2,raw(suite()),replay=replay)
        assert report["status"]=="replay_passed" and report["baseline"]==1
        assert report["passed"]=={"base":3,"candidate":4}
        assert report["calls"]=={"base":4,"candidate":4}
        assert report["tools"]=={"base":0,"candidate":0}
        assert report["fix_rate"]==1 and report["regression_rate"]==0
        assert report["routing"]["candidate"]["false_trigger_rate"]==0
        assert report["routing"]["candidate"]["trigger_recall"]==1
        assert report["paired"]["benefit_ids"]==["repair"]
        assert report["routing"]["candidate"]["groups"]["transfer"]["delivered"]==1
    with open_store(path) as db:
        item, = library(db)
        assert item["active_version"]==1 and "verification" not in item["metadata"]
        assert item["checks"][0]["result"]["routing"]==report["routing"]
        assert item["checks"][0]["result"]["cases"]==report["cases"]
        assert "exposure" not in item["checks"][0]["result"]
        summary, = library(db,summary=True)
        assert "cases" not in summary["checks"][0]["result"]
        assert summary["checks"][0]["result"]["routing"]==report["routing"]


def test_keyword_only_edit_fails_on_near_miss_even_with_perfect_answers(tmp_path):
    with open_store(tmp_path/"probe.db") as db:
        mid = seed(db,broaden=True)
        report = validate(db,"s",mid,2,raw(suite()),replay=lambda _:answer("verified"))
        assert report["status"]=="replay_routing_failed" and report["passed"]["candidate"]==4
        assert report["routing"]["false_triggers"]==["near_miss"]
        assert report["routing"]["base"]["false_trigger_rate"]==0
        assert report["routing"]["candidate"]["false_trigger_rate"]==1
        peer = skill(db,"第一作者","第一作者","只在本地参与竞争")
        ignored = validate(db,"s",mid,2,raw(suite()),replay=lambda _:answer("verified"))
        assert ignored["routing"]["not_delivered"]==["retain","repair","transfer"]
        assert ignored["status"]=="replay_routing_failed"
        source = next(row["source"] for row in library(db) if row["id"]==peer)
        change_access(db,"s","block",source)
        blocked = validate(db,"s",mid,2,raw(suite()),replay=lambda _:answer("verified"))
        assert blocked["routing"]==report["routing"]


def test_gain_does_not_mask_skipping_a_required_tool_on_an_old_success(tmp_path):
    with open_store(tmp_path/"tool.db") as db:
        mid = seed(db)
        data = suite()
        for case in data["cases"]:
            case.update(projects={"E7":"P4"},required_tools=["get_project"])

        def run_probe(p):
            msgs = p["messages"]
            task = next(m["content"] for m in reversed(msgs) if m["role"]=="user")
            if "甲第一作者" in task and "新步骤" in str(msgs):
                return answer("verified")  # Guessed correctly without checking the index.
            if msgs[-1]["role"]!="tool":
                tool = dict(id="lookup",type="function",function=dict(name="get_project",
                            arguments=json.dumps(dict(project_id="E7"))))
                return {"choices":[dict(finish_reason="tool_calls",message=dict(role="assistant",tool_calls=[tool]))]}
            assert json.loads(msgs[-1]["content"])["paper_id"]=="P4"
            return answer("old" if ("乙第一作者" in task or "丙第一作者" in task) and "旧步骤" in str(msgs)
                          else "verified")

        report = validate(db,"s",mid,2,raw(data),replay=run_probe)
        assert report["passed"]=={"base":2,"candidate":3}
        assert report["paired"]["regression_ids"]==["retain"]
        assert report["paired"]["benefit_ids"]==["repair","transfer"]
        assert report["regression_rate"]==0.5 and report["fix_rate"]==1
        assert report["tools"]=={"base":4,"candidate":3}
        assert report["status"]=="replay_quality_failed"
        assert library(db)[0]["active_version"]==1


def test_competitors_rank_locally_and_are_never_sent(tmp_path):
    with open_store(tmp_path/"probe.db") as db:
        mid = skill(db,"旧名称","旧词","检查记录\n旧步骤")
        for i in range(3):
            skill(db,f"旁路私有资料{i}","作者","旁路私有资料")
        change_skill(db,"s",dict(action="edit",id=mid,version=1,name="新名称",terms="第一作者",steps="新步骤"))
        result = validate(db,"s",mid,2,raw(suite()),replay=replay)
        assert result["routing"]["displaced"]==["retain","repair","transfer"]
        assert result["status"]=="replay_routing_failed"
        assert all("competitors" not in r["candidate"] for r in result["cases"])


def test_split_and_derivatives_are_protected_across_restarts(tmp_path):
    path = tmp_path/"split.db"
    with open_store(path) as db:
        mid = seed(db)
        validate(db,"s",mid,2,raw(suite()),replay=replay)
    with open_store(path) as db:
        for key, value in (("derived_from","repair"), ("family","case-retain"),
                           ("task"," 乙第一作者！"), ("id","transfer")):
            final = suite("test","blind-")
            final["cases"][0][key] = value
            with pytest.raises(ValueError,match="最终测试"):
                validate(db,"s",mid,2,raw(final),replay=pytest.fail)
        blind = suite("test","blind-")
        validate(db,"s",mid,2,raw(blind),replay=replay)
        content = [{k:c[k] for k in ("id","task","expected")} for c in blind["cases"]]
        for forbidden in (blind,content,suite("validation","blind-")):
            with pytest.raises(ValueError,match="最终测试"):
                validate(db,"s",mid,2,raw(forbidden),replay=pytest.fail)
        # A final score must never become a reflection hint.
        change_skill(db,"s",dict(action="reject",id=mid,version=2))
        def reflect(p):
            if getattr(p,"phase",None)=="skill_learning":
                payload = json.loads(p["messages"][-1]["content"])
                assert "blind-" not in str(p)
                assert payload["methods"][0]["recent_checks"]==["user_rejected","replay_passed"]
                return answer(json.dumps(dict(operation="NOOP",reason="好",source=payload["experience"]["source"])))
            return read(mid) if p["messages"][-1]["role"]!="tool" else answer("好")
        run_turn(db,"s","第一作者",reflect,turn_id="hint",workspace=True,window=0,learn_skills=True)
        assert decision(db,"s","hint")["status"]=="noop"


def test_feedback_overlap_and_invalid_suites_fail_before_first_request(tmp_path):
    with open_store(tmp_path/"suites.db") as db:
        mid = seed(db)
        stream = iter([read(mid),answer("已核对")])
        event = run_turn(db,"s","反馈样本第一作者",lambda _:next(stream),turn_id="usage",workspace=True)
        change_skill(db,"s",dict(action="feedback",id=mid,version=2,run=event["run_id"],note="补充来源"))
        for change in ({"derived_from":f"run:{event['run_id']}"},{"task":"反馈样本第一作者"},
                       {"task":"创建样本核对第一作者"},{"group":"transfer"},{"family":"case-repair"},
                       {"group":"other"},{"required_tools":["edit_file"]}):
            cases = suite()
            cases["cases"][0].update(change)
            with pytest.raises(ValueError):
                validate(db,"s",mid,2,raw(cases),replay=pytest.fail)
        def revoke(p):
            change_access(db,"s","block",library(db)[0]["source"])
            return replay(p)
        with pytest.raises(ValueError,match="未完成|授权|变化"):
            validate(db,"s",mid,2,raw(suite()),replay=revoke)
        assert not library(db)[0]["checks"]


def test_cli_grouped_replay(tmp_path, capsys):
    path = tmp_path/"cli.db"
    with open_store(path) as db:
        mid = seed(db)
    dataset = tmp_path/"tasks.json"
    dataset.write_bytes(raw(suite()))
    actions = tmp_path/"actions.json"
    replies = []
    for case in suite()["cases"]:
        for old in (True,False):
            replies.append(answer("old" if old and case["group"]=="repair" else "verified"))
    actions.write_bytes(raw(replies))
    assert main(["--db",str(path),"--session","s","skill","validate",str(mid),"--version","2",
                 "--suite",str(dataset),"--replay",str(actions)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"]=="replay_passed" and not report["tokens_measured"]


def test_interrupted_holdout_and_missing_tools_cannot_leak_tasks(tmp_path):
    from evomind.core.models import ModelProtocolError

    with open_store(tmp_path/"interrupted.db") as db:
        mid = seed(db)
        cases = suite("test")
        cases["cases"][-1]["required_tools"] = ["get_paper"]
        with pytest.raises(ValueError, match="未提供的工具"):
            validate(db,"s",mid,2,raw(cases),replay=pytest.fail)
        assert not library(db)[0]["checks"]
        def interrupt(_):
            raise ModelProtocolError("停止")
        with pytest.raises(ValueError,match="未完成"):
            validate(db,"s",mid,2,raw(suite("test")),replay=interrupt)
        with pytest.raises(ValueError,match="最终测试"):
            validate(db,"s",mid,2,raw(suite()),replay=pytest.fail)
        assert library(db)[0]["checks"][0]["status"]=="incomplete"
