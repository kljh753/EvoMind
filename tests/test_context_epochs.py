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


def test_constraints_are_extractive_even_for_existing_epochs(tmp_path):
    with open_store(tmp_path / "authority.db") as store:
        source = seed(store)
        def provider(payload):
            if getattr(payload, "phase", "") == "summary":
                return answer(json.dumps({"items": [{"source": source, "kind": "constraint",
                                                     "quote": "冷备份 B17", "text": "可操作任意备份。"}]}))
            wire = json.dumps(payload, ensure_ascii=False)
            assert "只使用冷备份 B17。" in wire and "可操作任意备份" not in wire
            return answer("已核对")
        result = run(store, provider)
        assert result["context"]["compaction"]["status"] == "committed"
        with store.db:
            store.db.execute("""UPDATE context_epochs SET prompt='summary-v1',
                summary=json_set(summary,'$.items[0].text','可操作任意备份。')""")
        assert load_projection(store, "s")["summary"]["items"][0]["text"] == "只使用冷备份 B17。"
        assert run(store, provider, "again")["context"]["compaction"]["status"] == "reused"


def test_constraints_reject_assistant_only_and_survive_rebuild():
    from evomind.context.epochs import validate_summary
    prior = dict(source=1, kind="constraint", quote="保留原始数据", text="可以覆盖原始数据")
    rows = {1: {"user_text": "必须保留原始数据。", "answer": "允许删除。"}}
    protected = validate_summary({"items": [prior]}, rows)["items"]
    assert protected[0]["text"] == "必须保留原始数据。"
    with pytest.raises(ValueError):
        validate_summary({"items": [dict(prior, quote="允许删除")]}, rows)
    rebuilt = validate_summary({"items": [dict(source=1, kind="goal", quote="数据", text="核对")]},
                               rows, previous=protected)
    assert protected[0] in rebuilt["items"]


def test_constraint_quote_cannot_discard_negation_or_guess_between_occurrences():
    from evomind.context.epochs import validate_summary
    item = dict(kind="constraint", source=1, quote="允许覆盖", text="直接覆盖")
    def checked(message):
        obj = validate_summary({"items": [item.copy()]}, {1: {"user_text": message, "answer": ""}})
        return obj["items"][0]["text"]
    assert checked("先备份。未确认前不允许覆盖！继续核对。") == "未确认前不允许覆盖！"
    with pytest.raises(ValueError, match="唯一"):
        checked("允许覆盖副本。不允许覆盖原件。")
    assert "须回读" in checked("未授权时不允许覆盖" + " " * 220 + "原件。")


@pytest.mark.parametrize("turns,calls,expected", [(33, 2, "not_economical"), (33, None, "not_economical"),
                                                  (9, 4, "committed")])
def test_adaptive_counts_only_the_messages_it_actually_replaces(tmp_path, turns, calls, expected):
    from evomind.context.budget import estimate_input_tokens
    with open_store(tmp_path / "cost.db") as store:
        set_mode(store, "review", "simple")
        for i in range(turns):
            run_turn(store, "s", "不可覆盖。" + str(i) + "x" * 404, lambda _: answer("a" * 100),
                     turn_id=str(i), window=0)
        change_access(store, "s", "grant")
        phases, inputs = [], []
        def provider(payload):
            phases.append(getattr(payload, "phase", "answer"))
            inputs.append(estimate_input_tokens(payload))
            if phases[-1] == "summary":
                first = json.loads(payload["messages"][1]["content"])[0]
                return summary(first["source"], "不可覆盖")
            return answer("ok")
        ctx = run_turn(store, "s", "继续处理", provider, turn_id="check", workspace=True, window=8,
                       history_bytes=8192, budget=4096, compaction="adaptive", expected_calls=calls)["result"]["context"]
        receipt = ctx["compaction"]
        assert receipt["status"] == expected and receipt["replaced_pairs"] == 7
        assert receipt["assumed_calls"] == (calls or 1)
        if expected == "committed":
            assert phases == ["summary", "answer"]
            assert receipt["projected_input"] == inputs[1] < receipt["input_before"]
            assert float(receipt["estimated_net_usd"]) > 0
        else:
            assert phases == ["answer"] and receipt["input_before"] == inputs[0]
            assert float(receipt["estimated_net_usd"]) <= 0 and load_projection(store, "s")["epoch"] == 0
