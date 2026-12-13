import json

import pytest

from evomind.context.epochs import HEADER, load_projection, savings
from evomind.context.limits import TurnLimits
from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.history import change_access
from evomind.storage.store import open_store


def answer(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def seed(store):
    set_mode(store,"review","simple")
    first = run_turn(store,"s","只使用冷备份 B17。"+"旧材料"*230,
                     lambda _:answer("早期回答"),turn_id="start",window=0)
    run_turn(store,"s","最近问题",lambda _:answer("近期回答"),turn_id="last",window=0)
    change_access(store,"s","grant")
    return first["run_id"]


def summary(source,quote="冷备份 B17"):
    return answer(json.dumps({"items":[{"source":source,"quote":quote,
                              "kind":"constraint","text":"仅操作冷备份 B17。"}]},ensure_ascii=False))


def run(store, provider, key="ask", **params):
    return run_turn(store,"s","接着处理？",provider,turn_id=key,workspace=True,
                    compaction=params.pop("compaction","fixed"),history_bytes=500,
                    input_token_limit=6200,**params)["result"]


def test_persisted_projection_is_reused_without_a_second_summary_call(tmp_path):
    db = tmp_path/"test.db"
    with open_store(db) as store:
        source = seed(store)
        seen = []
        def provider(p):
            seen.append(getattr(p,"phase","answer"))
            if getattr(p,"phase",None)=="summary":
                assert "冷备份 B17" in p["messages"][-1]["content"]
                assert "最近问题" not in p["messages"][-1]["content"]
                return summary(source)
            return answer("收到")
        result = run(store,provider,limits=TurnLimits())
        assert result["context"]["compaction"]["status"]=="committed"
        assert seen[:2]==["summary","answer"]
        assert [r["phase"] for r in result["context"]["turn_budget"]["requests"]]==["summary","answer"]
        assert result["context"]["input_budget"][0]["summary_sources"]==[source]
    with open_store(db) as store:
        projection = load_projection(store,"s")
        assert projection["epoch"]==1 and projection["sources"]==[source]
        def read(p):
            assert "response_format" not in p
            text = json.dumps(p,ensure_ascii=False)
            assert HEADER.strip() in text and "冷备份 B17" in text and "旧材料" not in text
            return answer("保留约束")
        assert run(store,read,"reuse")["context"]["compaction"]["status"]=="reused"
        change_access(store,"s","block",source)
        assert load_projection(store,"s")=={"epoch":1,"status":"unavailable"}
        assert not store.completed_turns("s",1,source=projection["sources"][0])


@pytest.mark.parametrize("failure",["wrong_source","bad_quote","malformed","revoked"])
def test_invalid_summary_is_never_committed(tmp_path,failure):
    with open_store(tmp_path/"test.db") as store:
        source = seed(store)
        def provider(p):
            if getattr(p,"phase",None)=="summary":
                if failure=="revoked":
                    change_access(store,"s","revoke")
                    return summary(source)
                if failure=="malformed":
                    return answer("not JSON")
                if failure=="wrong_source":
                    return summary(999)
                return summary(source,"伪造片段")
            return answer("仍可作答")
        result = run(store,provider)
        assert load_projection(store,"s")["status"]=="missing"
        assert result["stop_reason"]==("model_protocol_error" if failure=="revoked" else "final_answer")


def test_compaction_cost_gate_and_own_turn_reserve(tmp_path):
    assert savings(1000,600,1000,200,1)<0 and savings(5000,500,5000,100,5)>0
    with open_store(tmp_path/"test.db") as store:
        seed(store)
        def provider(p):
            assert getattr(p,"phase","answer")=="answer"
            return answer("跳过压缩")
        assert run(store,provider,compaction="adaptive",expected_calls=1)["context"]["compaction"]["status"]=="not_economical"
        assert run(store,provider,"limited",limits=TurnLimits(total_tokens=4400))["context"]["compaction"]["status"]=="reserve_answer"
