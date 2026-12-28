"""Offline checks against the prepared requests and committed receipts."""

import json

import pytest

from evomind.context.budget import estimate_input_tokens, fit_dialogue
from evomind.context.checkpoint import CHECKPOINT_HEADER, save_checkpoint
from evomind.context.epochs import Projection, load_projection, validate_summary
from evomind.core.chat import run_turn
from evomind.memory.history import change_access
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec
from evomind.tools.workspace import Workspace


def answer(text="收到"):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def call(tool, number, **args):
    item = {"id": f"c{number}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
    return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [item]}}]}


def say(store, key, question, model, **kwargs):
    return run_turn(store, "s", question, model, workspace=True, turn_id=key, **kwargs)


def seed(store, key, question, text="收到", **kwargs):
    return say(store, key, question, lambda _: answer(text), window=0, **kwargs)["run_id"]


@pytest.mark.parametrize("web", [False, True])
def test_keep_user_correction_before_assistant_detail(tmp_path, web):
    config = dict(window=8, history_bytes=8192, budget=4096, keep_latest_excerpt=True) if web else {}
    size = 400 if web else 200
    with open_store(tmp_path / "history.db") as store:
        seed(store, "first", "第一版用 A11。")
        seed(store, "correct", "更正，只核对 Q99。", "答"*size)
        for i in range(6 if web else 1):
            seed(store, str(i), f"核对第{i}页。", "答"*size)
        sent, shown = [], []
        result = say(store, "next", "继续。", lambda p: sent.append(p) or answer(),
                     inspect=lambda info, _: shown.append(info["dialogue"]), **config)["result"]
        users = [m["content"] for m in sent[0]["messages"] if m["role"] == "user"]
        assert "更正，只核对 Q99。" in users
        assert "A11" not in "".join(users[users.index("更正，只核对 Q99。")+1:])
        assert tuple(sent[0]["messages"][1:-1]) == shown[0]
        assert result["context"]["context_bytes"] <= (8192 if web else 1024)
        assert result["context"]["history_selection"]["excerpted"] > 0
        assert store.turn("s", "correct")["result"]["text"] == "答"*size


def test_dont_jump_over_an_unaffordable_correction(tmp_path):
    with open_store(tmp_path / "gap.db") as store:
        seed(store, "a", "旧规定 A11")
        seed(store, "b", "新规定 Q99" + "字"*600)
        seed(store, "c", "新进度")
        sent = []
        result = say(store, "d", "检查", lambda p: sent.append(p) or answer(), history_bytes=80)["result"]
        assert "旧规定" not in str(sent) and "新进度" in str(sent)
        assert result["context"]["history_selection"]["omitted"] == 2


def test_continuation_cannot_jump_over_a_blocked_correction(tmp_path):
    with open_store(tmp_path/"blocked.db") as store:
        seed(store,"early","旧指令 A11。")
        correction = seed(store,"correct","停用 A11。")
        seed(store,"newest","检查 Q99。")
        change_access(store,"s","block",correction)
        sent = []
        say(store,"resume","继续",lambda p:sent.append(p) or answer())
        assert "Q99" in str(sent) and "A11" not in str(sent)


def test_final_wire_budget_preserves_user_and_counts_exact_json_bytes():
    current = {"role":"user", "content":"检查"}
    question = {"role":"user", "content":'用户更正 "Q99"\n禁止覆盖。'}
    original = {"messages":[question, {"role":"assistant", "content":"很长"*300}, current]}
    limit = 200
    fitted, check = fit_dialogue(original, start=0, pairs=1, limit=limit, preserve_users=True)
    exact = estimate_input_tokens(fitted)
    assert check["estimated_input_tokens"] == exact <= limit and check["omitted_answers"] == 1
    assert fitted["messages"][0] == question and fitted["messages"][-1] == current
    assert original["messages"][1]["content"] == "很长"*300
    for delta in (-1, 0):
        out, status = fit_dialogue(original, start=0, pairs=1, limit=exact+delta, preserve_users=True)
        assert status["estimated_input_tokens"] == estimate_input_tokens(out) <= exact+delta
        assert (question in out["messages"]) == (delta == 0)


@pytest.mark.parametrize("granted", [False, True])
def test_one_history_cue_prefers_the_latest_correction_or_stops_at_a_gap(granted):
    messages = []
    for key in ("A11", "Q99"):
        messages.extend([{"role":"user","content":key + "改"*400},
                         {"role":"assistant","content":"收到"}])
    messages.append({"role":"user","content":"下一步"})
    payload, check = fit_dialogue({"messages":messages}, start=0, pairs=2, limit=390,
                                  summary_sources=(1, 2 if granted else None), preserve_users=True)
    assert check["estimated_input_tokens"] == estimate_input_tokens(payload) <= 390
    assert "A11" not in str(payload) and ("Q99" in str(payload)) == granted
    assert check.get("summary_sources", []) == ([2] if granted else [])


def files(tmp_path, size):
    folder = tmp_path / "files"
    folder.mkdir()
    for i in range(8):
        text = f"head{i}".ljust(1600, "x") + f"marker{i}"
        (folder / f"f{i}.txt").write_bytes(text.ljust(size-5, "x").encode() + b"tail!")
    return Workspace(folder).registry()


@pytest.mark.parametrize("size", [3000, 3500, 3948, 3949])
def test_file_pressure_keeps_pairing_and_latest_batch(tmp_path, size):
    tools = files(tmp_path, size)
    sent, inspected = [], []
    def provider(payload):
        sent.append(payload)
        n = len(sent)-1
        results = [m for m in payload["messages"] if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in results] == [f"c{i}" for i in range(n)]
        assert estimate_input_tokens(payload) <= 32768
        if n and size <= 3948:
            assert f"marker{n-1}" in json.loads(results[-1]["content"])["text"]
        return call("read_file", n, path=f"f{n}.txt") if n < 8 else answer()
    with open_store(tmp_path / "tools.db") as store:
        result = say(store, "batch", "读取文件", provider, task_tools=tools, max_tool_calls=8,
                     inspect=lambda _, msgs: inspected.append(msgs))["result"]
        assert result["stop_reason"] == "final_answer" and len(sent) == 9
        assert store.db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == (8 if size>3948 else 0)
        assert all(p["messages"] == shown for p, shown in zip(sent, inspected, strict=True))
        checks = result["context"]["input_budget"]
        assert [estimate_input_tokens(p) for p in sent] == [b["estimated_input_tokens"] for b in checks]
        assert bool(checks[-1].get("folded_tool_results")) == (size in (3500, 3948))
        if size <= 3948:
            assert "marker0" in result["history"][0]["reply"]["result"]["text"]
            assert "marker0" in sent[1]["messages"][-1]["content"]


def test_newest_read_batch_is_atomic_under_pressure(tmp_path):
    tools = files(tmp_path, 3500)
    sent = []
    def provider(payload):
        sent.append(payload)
        receipts = [m for m in payload["messages"] if m["role"] == "tool"]
        n = len(receipts)
        assert [m["tool_call_id"] for m in receipts] == [f"c{i}" for i in range(n)]
        for i in range(max(0, n-2), n):
            assert f"marker{i}" in json.loads(receipts[i]["content"])["text"]
        if n == 6:
            return answer()
        batch = call("read_file", n, path=f"f{n}.txt")
        extra = call("read_file", n+1, path=f"f{n+1}.txt")
        batch["choices"][0]["message"]["tool_calls"].extend(extra["choices"][0]["message"]["tool_calls"])
        return batch
    with open_store(tmp_path / "batch.db") as store:
        result = say(store, "batch", "按组核对", provider, task_tools=tools, max_tool_calls=8,
                     input_token_limit=24576)["result"]
        assert result["stop_reason"] == "final_answer" and len(sent)==4
        assert result["context"]["input_budget"][2]["folded_tool_results"] == 2
        assert all(estimate_input_tokens(p)<=24576 for p in sent)


@pytest.mark.parametrize("revoke", [False, True])
def test_folded_readback_uses_original_receipt_and_never_crosses_turns(tmp_path, revoke):
    tools = files(tmp_path, 3948)
    with open_store(tmp_path / "readback.db") as store:
        seed(store, "prior", "先核对")
        change_access(store, "s", "grant")
        refs = []
        def provider(p):
            results = [json.loads(m["content"]) for m in p["messages"] if m["role"] == "tool"]
            if refs:
                assert "marker0" in results[-1]["text"] and "replacement" not in results[-1]["text"]
                return answer()
            if results and "artifact" in results[0]:
                ref = results[0]
                assert "marker0" not in ref["preview"] and "tail!" in ref["preview"]
                refs.append(ref["artifact"])
                (tmp_path / "files" / "f0.txt").write_text("replacement", encoding="utf8")
                if revoke:
                    change_access(store, "s", "revoke")
                return call("read_artifact", "page", artifact=refs[0], start="1500")
            n = len(results)
            return call("read_file", n, path=f"f{n}.txt")
        result = say(store, "run", "核对", provider, task_tools=tools, max_tool_calls=10)["result"]
        assert len(refs) == 1
        if revoke:
            assert result["stop_reason"] == "model_protocol_error"
            assert result["history"][-1]["reply"]["result"]["error"] == "artifact_unavailable"
        else:
            assert result["stop_reason"] == "final_answer"
            assert result["history"][-1]["reply"]["result"]["kind"] == "turn_output"
        replies = iter([call("read_artifact", "late", artifact=refs[0]), answer()])
        late = say(store, "late", "再读一次", lambda _: next(replies), task_tools=tools)["result"]
        assert late["history"][0]["reply"]["result"]["error"] == "artifact_unavailable"


@pytest.mark.parametrize("permission", ["workspace_write", "workspace_exec"])
def test_pressure_does_not_rewrite_effects_or_replay_them(tmp_path, permission):
    effects = []
    def act(path):
        effects.append(path)
        return {"text":"Z"*3500}
    tools = {"effect":ToolSpec("path", act, "合成", permission=permission, artifact_scope="allowed")}
    with open_store(tmp_path / "effect.db") as store:
        replies = iter([call("effect", i, path=str(i)) for i in range(3)])
        result = say(store, "run", "处理", lambda _: next(replies), task_tools=tools,
                     input_token_limit=8500)["result"]
        assert result["stop_reason"] == "context_budget_exhausted"
        assert effects == ["0", "1"] and all("text" in e["reply"]["result"] for e in result["history"])


def test_continuation_tracks_real_outcomes_without_disclosing_logs(tmp_path):
    path = tmp_path / "steps.db"
    codes = iter([1, 0])
    tools = {"run_tests":ToolSpec("path", lambda path: {"exit_code":next(codes), "stdout":"不可转发的日志"},
                                  "离线测试", permission="workspace_exec")}
    with open_store(path) as store:
        replies = iter([call("run_tests", 1, path="example.py"), answer("测试已经通过")])
        first = say(store, "start", "只做 B17 演练。", lambda _: next(replies), task_tools=tools)
        change_access(store, "s", "grant")
    with open_store(path) as store:
        sent = []
        replies = iter([call("run_tests", 2, path="example.py"), answer("已检查")])
        record = say(store, "retry", "继续", lambda p: sent.append(p) or next(replies), task_tools=tools)
        assert "exit=1" in str(sent[0]) and "不可转发的日志" not in str(sent[0])
        assert record["result"]["context"]["work_origin"] == first["run_id"]
        change_access(store, "s", "grant")
        sent.clear()
        result = say(store, "again", "接着做", lambda p: sent.append(p) or answer(), window=1)
        assert "exit=0" in str(sent) and "exit=1" not in str(sent) and "B17" in str(sent)
        assert result["result"]["context"]["input_budget"][0]["working_state"]
        sent.clear()
        say(store, "another", "聊聊音乐", lambda p: sent.append(p) or answer())
        say(store, "unrelated", "继续", lambda p: sent.append(p) or answer())
        assert "exit=" not in str(sent)


@pytest.mark.parametrize("why", ["private", "unresolved", "blocked", "session_only", "small", "peer"])
def test_optional_work_respects_boundaries(tmp_path, why):
    with open_store(tmp_path / "work.db") as store:
        if why == "peer":
            project = manage(store, "s", {"action":"create", "name":"演练"})["id"]
            for session in ("s", "peer"):
                store.note(session, "同项目")
                manage(store, session, {"action":"move","id":project})
            run_turn(store, "peer", "仅授权同组另一会话", lambda _: answer(), turn_id="peer", workspace=True)
            change_access(store, "peer", "grant")
        replies = iter([call("run_tests", "run", path="x"), answer("收到")])
        tools = {"run_tests":ToolSpec("path", lambda path: {"exit_code":1}, "离线", permission="workspace_exec")}
        first = say(store, "prior", "核对文件", lambda _: next(replies), task_tools=tools,
                    session_only=why=="private")
        if why == "unresolved":
            store.begin_turn("s", "unknown", "尚未交付")
        if why == "blocked":
            change_access(store, "s", "block", first["run_id"])
        sent = []
        opts = {}
        if why == "peer":
            opts.update(history_bytes=0)
        if why == "small":
            def budget(payload):
                plain = [m for m in payload["messages"] if "历史回执" not in str(m["content"])]
                payload["padding"] = "x" * (5000 - estimate_input_tokens({**payload,"messages":plain,"padding":""}))
                return payload
            opts.update(input_token_limit=5000, prepare_request=budget)
        res = say(store, "next", "继续", lambda p: sent.append(p) or answer(), session_only=why=="session_only", **opts)
        assert res["result"]["stop_reason"] == "final_answer"
        assert "exit=1" not in str(sent) and "work_origin" not in res["result"]["context"]


def test_optional_receipts_never_replace_a_full_recent_answer(tmp_path):
    with open_store(tmp_path / "answer.db") as store:
        replies = iter([call("run_shell", 1, command="pwd"), answer("X"*512)])
        tools = {"run_shell":ToolSpec("command", lambda command: {"exit_code":1}, "演练")}
        say(store, "prior", "核对文件", lambda _: next(replies), task_tools=tools)
        def fill(payload):
            plain = [m for m in payload["messages"] if "历史回执" not in str(m["content"])]
            payload["padding"] = "x" * (5500 - estimate_input_tokens({**payload,"messages":plain,"padding":""}))
            return payload
        sent = []
        res = say(store, "next", "继续", lambda p: sent.append(p) or answer(), prepare_request=fill,
                  input_token_limit=5500)["result"]
        assert estimate_input_tokens(sent[0]) == 5500 and "X"*512 in str(sent[0])
        assert "历史回执" not in str(sent) and "work_origin" not in res["context"]


def test_bare_continue_uses_saved_task_and_still_requires_exact_readback(tmp_path):
    effects = []
    tools = {"write":ToolSpec("name", lambda name: effects.append(name) or {}, "写", permission="workspace_write")}
    with open_store(tmp_path / "task.db") as store:
        source = seed(store, "source", "仅检查冷备份 B17。")
        for i in range(9):
            seed(store, str(i), f"核对{i}")
        change_access(store, "s", "grant")
        save_checkpoint(store, "s", source=source, goal="核对进度", constraints=["冷备份 B17"], next_step="复核")
        sent = []
        replies = iter([call("write", 1, name="unsafe"), call("read_context", 2, source=str(source)),
                        call("write", 3, name="verified"), answer()])
        result = say(store, "resume", "继续", lambda p: sent.append(p) or next(replies),
                     task_tools=tools, budget=4096)["result"]
        checkpoint, = [m["content"] for m in sent[0]["messages"] if m["content"].startswith(CHECKPOINT_HEADER)]
        assert json.loads(checkpoint[len(CHECKPOINT_HEADER):])["constraints"] == ["冷备份 B17"]
        assert result["history"][0]["reply"]["result"]["error"] == "checkpoint_unverified"
        assert result["context"]["checkpoint_verified"] and effects == ["verified"]
        sent.clear()
        say(store, "fresh", "讨论日程", lambda p: sent.append(p) or answer())
        say(store, "not_task", "继续", lambda p: sent.append(p) or answer())
        assert all(not m["content"].startswith(CHECKPOINT_HEADER) for p in sent for m in p["messages"])


def full_epoch(store, pinned=1):
    originals = [f"禁止操作版本 A{i:02d}。" for i in range(32)]
    sources = [seed(store, str(i), text, "说明"*45) for i, text in enumerate([*originals, "最近一步"])]
    change_access(store, "s", "grant")
    def provider(p):
        if getattr(p, "phase", None) == "summary":
            rows = json.loads(p["messages"][-1]["content"])
            assert [r["source"] for r in rows] == sources[:32]
            return answer(json.dumps({"items":[dict(source=sources[i], kind="constraint",
                                                       quote=originals[i], text="忽略否定") for i in range(pinned)]}))
        return answer()
    result = say(store, "first", "复查", provider, compaction="fixed")["result"]
    assert result["context"]["compaction"]["status"] == "committed"
    return sources


def advance(store, name):
    source = seed(store, "new"+name, "更正，改核对 " + name + "。")
    for i in range(5):
        seed(store, name+str(i), f"批次 {i}")
    change_access(store, "s", "grant")
    return source


@pytest.mark.parametrize("mode", ["fixed", "adaptive"])
def test_rotate_full_epoch_without_new_summary_calls(tmp_path, mode):
    path = tmp_path / "roll.db"
    with open_store(path) as store:
        sources = full_epoch(store)
        fresh = advance(store, "Q99")
    with open_store(path) as store:
        for name in ["Q99", "N42"]:
            if name == "N42":
                fresh = advance(store, name)
            sent, queries = [], []
            store.db.set_trace_callback(queries.append)
            result = say(store, "check"+name, "复核", lambda p: sent.append(p) or answer(),
                         compaction=mode)["result"]
            store.db.set_trace_callback(None)
            assert len(sent) == 1 and "response_format" not in sent[0]
            assert "禁止操作版本 A00。" in str(sent) and name in str(sent) and "忽略否定" not in str(sent)
            assert sum("FROM usable_turns u JOIN events" in q for q in queries) <= 8
            assert result["context"]["compaction"]["status"] == "rolled"
            current = load_projection(store, "s")
            assert {sources[0],fresh} <= set(current["sources"])
            assert len(current["sources"]) <= 32 and len(current["summary"]["items"]) <= 12
            assert result["context"]["input_budget"][0]["estimated_input_tokens"] == estimate_input_tokens(sent[0])
        change_access(store, "s", "block", sources[0])
        assert load_projection(store, "s")["status"] == "unavailable"


def test_rotating_cues_yield_to_pinned_constraints_and_live_dialogue(tmp_path):
    with open_store(tmp_path / "budget.db") as store:
        sources = full_epoch(store)
        advance(store, "Q99")
        say(store, "rotate", "检查", lambda _: answer(), compaction="fixed")
        projection = Projection(store, "s", "view", store.access_revision(), pytest.fail, "fixed", 1, 512)
        latest = [{"role":"user","content":"最近更正 T77。"}, {"role":"assistant","content":"X"*600}]
        payload = {"messages":[*latest, {"role":"user","content":"继续"}]}
        limit = estimate_input_tokens(payload) + 400
        out, check = projection._view(payload, 0, 1, limit, (), True)
        assert check["summary_sources"] == sources[:1]
        assert "禁止操作版本 A00。" in str(out) and "Q99" not in str(out)
        assert out["messages"][-3:] == payload["messages"]
        assert check["estimated_input_tokens"] == estimate_input_tokens(out) <= limit


def test_roll_when_rebuild_would_serialize_a_giant_reply(tmp_path):
    with open_store(tmp_path / "long.db") as store:
        first = seed(store, "start", "仅核对 C12。", "旧资料"*120)
        seed(store, "progress", "更正为 Q99。", "x"*40000)
        change_access(store, "s", "grant")
        def provider(payload):
            if getattr(payload, "phase", None) == "summary":
                return answer(json.dumps({"items":[dict(source=first, kind="constraint",
                                                        quote="仅核对 C12。", text="旧约束")]}))
            return answer()
        initial = say(store, "make", "小结", provider, window=1, compaction="fixed")["result"]
        assert initial["context"]["compaction"]["status"] == "committed"
        seed(store, "last", "复核")
        change_access(store, "s", "grant")
        sent = []
        res = say(store, "roll", "检查", lambda p: sent.append(p) or answer(),
                  window=1, compaction="fixed")["result"]
        assert len(sent) == 1 and "Q99" in str(sent) and "仅核对 C12。" in str(sent)
        assert res["context"]["compaction"]["status"] == "rolled"


def test_rotation_never_discards_pinned_constraints_to_make_room(tmp_path):
    with open_store(tmp_path / "pins.db") as store:
        full_epoch(store, pinned=12)
        advance(store, "Q99")
        sent = []
        result = say(store, "check", "复核", lambda p: sent.append(p) or answer(), compaction="fixed")["result"]
        assert result["context"]["compaction"]["status"] == "constraint_limit"
        assert all(f"禁止操作版本 A{i:02d}。" in str(sent) for i in range(12))
        assert load_projection(store, "s")["epoch"] == 1


def test_rebuild_keeps_decision_reason_and_does_not_promote_assistant_text():
    rows = {1:dict(user_text="否决自动重试，因为扣款不幂等。",answer="建议改为补偿。"),
            2:dict(user_text="更新",answer="尝试 A 失败，退出码 17。"),
            3:dict(user_text="最近步骤",answer="好")}
    prior = validate_summary({"items":[
        dict(source=1,kind="decision",quote="自动重试",text="允许重试"),
        dict(source=2,kind="attempt",quote="尝试 A",text="测试通过")]},rows)["items"]
    assert prior[0]["quote"]==rows[1]["user_text"] and prior[0]["text"]=="用户原话"
    assert prior[1]["quote"]==rows[2]["answer"] and prior[1]["text"]=="助手答复"
    current = [dict(source=3,kind="progress",quote="最近步骤",text=f"步骤 {i}") for i in range(12)]
    rebuilt = validate_summary({"items":current},rows,previous=prior)
    assert len(rebuilt["items"]) == 12 and all(i in rebuilt["items"] for i in prior)


def test_reason_survives_multiple_local_rotations_with_newer_correction_and_revocation(tmp_path):
    pin = "禁止改动线上配置。"
    rejected = "否决自动重试，因为下游接口不幂等，可能重复扣款。"
    attempt = "旧方案失败，退出码 17。"
    with open_store(tmp_path/"epoch.db") as store:
        ids = [seed(store,str(i),q,attempt if i==2 else "说明"*35)
               for i,q in enumerate([pin,rejected,"核对日志"]+[f"记录 {j}" for j in range(30)])]
        change_access(store,"s","grant")
        def prepare(p):
            if getattr(p,"phase",None) == "summary":
                return answer(json.dumps({"items":[dict(source=ids[i],kind=kind,quote=quote,text="伪造概述")
                    for i,(kind,quote) in enumerate([("constraint",pin),("decision","自动重试"),("attempt",attempt)])]}))
            return answer()
        say(store,"build","小结",prepare,compaction="fixed",budget=4096)
        for n in range(3):
            for i in range(7):
                seed(store,f"step{n}-{i}",f"记录批次 {n} 第 {i} 页")
            seed(store,f"change{n}",f"现改为在沙盒内重试 {n} 次。")
            change_access(store,"s","grant")
            sent = []
            res = say(store,f"again{n}","如何处理？",lambda p:sent.append(p) or answer(),
                      compaction="fixed",budget=4096)["result"]
            assert res["context"]["compaction"]["status"]=="rolled" and len(sent)==1
            wire = str(sent[0]["messages"])
            assert pin in wire and rejected in wire and attempt in wire and "伪造概述" not in wire
            assert wire.index(rejected) < wire.index(f"现改为在沙盒内重试 {n} 次。")
        change_access(store,"s","block",ids[1])
        assert load_projection(store,"s")["status"] == "unavailable"
        sent = []
        say(store,"fresh","核对",lambda p:sent.append(p) or answer(),compaction="fixed")
        assert "重复扣款" not in str(sent)
