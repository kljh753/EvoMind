"""Exercise real SQLite, tool dispatch and prepared requests without a model or network."""

import hashlib
import json

import pytest

from evomind.context.budget import estimate_input_tokens
from evomind.context.checkpoint import CHECKPOINT_HEADER, save_checkpoint
from evomind.core.chat import run_turn
from evomind.memory.evidence import resolve_evidence
from evomind.memory.history import change_access
from evomind.storage.artifacts import directory
from evomind.storage.projects import manage
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec
from evomind.tools.workspace import Workspace


def dialogue(store, key, question, tools, *actions, session="s", **options):
    sent = []

    def provider(payload):
        index = len(sent)
        sent.append(payload)
        if index == len(actions):
            return {"choices":[{"finish_reason":"stop", "message":{"role":"assistant","content":"收到\n@wm:N"}}]}
        action = actions[index]
        name, args = action(payload) if callable(action) else action
        call = {"id":f"c{index}", "type":"function", "function":{"name":name, "arguments":json.dumps(args)}}
        return {"choices":[{"finish_reason":"tool_calls", "message":{"role":"assistant", "tool_calls":[call]}}]}

    params = dict(history_bytes=8192, budget=4096, max_tool_calls=max(3,len(actions)))
    record = run_turn(store,session,question,provider,workspace=True,turn_id=key,task_tools=tools,**(params|options))
    result = record["result"]
    assert result["stop_reason"] == "final_answer" and len(sent) == len(actions)+1
    for payload, check in zip(sent,result["context"]["input_budget"],strict=True):
        assert check["estimated_input_tokens"] == estimate_input_tokens(payload) <= check["input_token_limit"]
    return record, sent


def work(payload):
    return next(json.loads(m["content"].split("\n",1)[1]) for m in payload["messages"]
                if m["role"] == "user" and m["content"].startswith("历史回执"))


def receipt(payload, tool):
    step, = [s for s in work(payload)["steps"] if s[0] == tool]
    return "read_artifact", {"artifact":step[2]}


def output(payload):
    return json.loads(payload["messages"][-1]["content"])


def source_turn(store, folder, *, private=False):
    tools = Workspace(folder).registry()
    turn, _ = dialogue(store,"first","只核对 B17。",tools,("read_file",{"path":"sample.txt"}),session_only=private)
    event, = [r for r in store.turn_events("s","first") if r["kind"]=="tool_result"]
    return turn["run_id"], event["id"]


@pytest.mark.parametrize("padding", [32, 6000])
@pytest.mark.parametrize("state", ["same", "changed", "unavailable"])
def test_issued_receipts_recover_original_and_check_live_digest(tmp_path, padding, state):
    folder = tmp_path/"files"
    folder.mkdir()
    file = folder/"sample.txt"
    old = "ORIGINAL\npassword=MASK_THIS\n" + "x"*padding
    file.write_bytes(old.encode())
    with open_store(tmp_path/"local.db") as db:
        src, event = source_turn(db,folder)
        change_access(db,"s","grant")
    if state == "changed":
        file.write_bytes(old.replace("ORIGINAL","MODIFIED").encode())  # same size
    if state == "unavailable":
        file.rename(folder/"renamed.txt")
    with open_store(tmp_path/"local.db") as db:
        actions = [lambda p:receipt(p,"read_file"), ("read_file",{"path":"sample.txt"})]
        if state == "changed":
            actions.append(("edit_file",dict(path="sample.txt", old="MODIFIED", new="stale",
                                             sha256=hashlib.sha256(old.encode()).hexdigest())))
        result, sent = dialogue(db,"resume","继续",Workspace(folder).registry(),*actions)
        assert "ORIGINAL" not in str(sent[0]) and "MASK_THIS" not in str(sent)
        assert work(sent[0])["steps"] == [["read_file","ok",f"r-{event}","sample.txt:1"]]
        page = output(sent[1])
        assert page["source"] == src and "ORIGINAL" in page["text"] and "MODIFIED" not in page["text"]
        assert output(sent[2])["snapshot_state"] == state
        if state == "changed":
            assert output(sent[3])["error"] == "stale_file" and "MODIFIED" in file.read_text()
        assert result["result"]["context"]["work_steps"] == [src]
        assert db.db.execute("SELECT count(*) FROM artifacts WHERE turn_id='first'").fetchone()[0] == int(padding>4096)


@pytest.mark.parametrize("case", ["no_grant","old_grant","other_root","replaced_root","private",
                                  "session_only","unrelated","blocked","legacy","forged","shadowed"])
def test_unissued_event_numbers_never_confer_access(tmp_path, case):
    folder = tmp_path/"files"
    folder.mkdir()
    (folder/"sample.txt").write_text("LOCAL_DATA",encoding="utf8")
    with open_store(tmp_path/"db") as db:
        if case == "old_grant":
            dialogue(db,"seed","之前的问题",{})
            change_access(db,"s","grant")
        src, event = source_turn(db,folder,private=case=="private")
        if case not in ("no_grant","old_grant"):
            change_access(db,"s","grant")
        if case == "blocked":
            change_access(db,"s","block",src)
        if case == "legacy":
            with db.db:
                db.db.execute("UPDATE events SET trace=json_remove(trace,'$.context.work_scope') WHERE id=?", (src,))
        if case == "other_root":
            folder = tmp_path/"other"
            folder.mkdir()
        tools = Workspace(folder).registry()
        if case == "replaced_root":
            folder.rename(tmp_path/"moved")
            folder.mkdir()
        if case == "shadowed":
            tools["read_context"] = ToolSpec("source",pytest.fail,"占位")
        question = "新任务" if case == "unrelated" else "继续"
        key = f"r-{event+1 if case=='forged' else event}"
        _, sent = dialogue(db,"next",question,tools,("read_artifact",{"artifact":key}),
                           session_only=case=="session_only")
        assert "LOCAL_DATA" not in str(sent) and key not in str(sent[0])
        assert output(sent[1])["error"] == "artifact_unavailable"
        if case != "forged":
            assert "sample.txt" not in str(sent[0])


def test_readback_rechecks_access_and_exact_event_identity(tmp_path):
    folder = tmp_path/"files"
    folder.mkdir()
    (folder/"sample.txt").write_text("LOCAL_DATA",encoding="utf8")
    with open_store(tmp_path/"db") as db:
        src, event = source_turn(db,folder)
        change_access(db,"s","grant")
        workspace = Workspace(folder)
        ref = dict(kind="tool",run_id=src,tool="read_file",event_id=event)
        resolve = lambda r:resolve_evidence(db,"s",r,artifact_scope=workspace.grant)
        assert resolve(ref)["value"]["text"] == "LOCAL_DATA"
        for change in [dict(event_id=event+1),dict(turn_id="other"),dict(tool="run_tests"),
                       dict(run_id=src+1),dict(event_id=-1),dict(event_id=True)]:
            assert resolve({**ref,**change}) is None
        sent = []
        def revoke(p):
            sent.append(p)
            name, args = receipt(p,"read_file")
            change_access(db,"s","revoke")
            call = {"id":"r", "type":"function","function":{"name":name,"arguments":json.dumps(args)}}
            return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[call]}}]}
        out = run_turn(db,"s","继续",revoke,turn_id="late",workspace=True,task_tools=workspace.registry())["result"]
        assert len(sent)==1 and out["stop_reason"]=="model_protocol_error"
        assert out["history"][0]["reply"]["result"]["error"] == "artifact_unavailable"
        assert resolve(ref) is None


def test_paged_event_reads_verified_snapshot_and_denies_corruption(tmp_path, monkeypatch):
    folder = tmp_path/"files"
    folder.mkdir()
    (folder/"sample.txt").write_bytes(b"x"*5200 + b"END")
    with open_store(tmp_path/"db") as db:
        _, event = source_turn(db,folder)
        change_access(db,"s","grant")
        identifier = db.db.execute("SELECT id FROM artifacts").fetchone()[0]
        file = directory(db)/identifier
        size = file.stat().st_size
        raw = file.read_bytes()
        original = type(file).open
        reads = []
        def track(path, mode="r", *args, **kwargs):
            stream = original(path,mode,*args,**kwargs)
            if path == file and mode=="rb":
                read = stream.read
                def measure(limit):
                    reads.append(limit)
                    return read(limit)
                stream.read = measure
            return stream
        monkeypatch.setattr(type(file),"open",track)
        def damage(p):
            assert "END" in output(p)["text"]
            file.write_bytes(raw.replace(b"END",b"BAD"))
            return receipt(p,"read_file")
        actions = [("read_artifact",dict(artifact=f"r-{event}",start="5000")),damage]
        _, sent = dialogue(db,"page","继续",Workspace(folder).registry(),*actions)
        assert output(sent[-1])["error"] == "artifact_unavailable"
        assert reads == [size+1, size+1]


def test_failed_execution_and_edit_survive_read_churn_without_replay(tmp_path):
    class Runner:
        count = 0

        def run(self, files, path, tests):
            self.count += 1
            return dict(path=path,exit_code=int(self.count==1),stderr="FAILED_AT_17",timed_out=False,
                        snapshot_sha256=hashlib.sha256(b"".join(files.values())).hexdigest())

    folder = tmp_path/"files"
    folder.mkdir()
    for i in range(10):
        (folder/f"t{i}.py").write_bytes(b"pass")
    runner = Runner()
    tools = Workspace(folder, runner=runner).registry()
    test = ("run_tests",{"path":"t0.py"})
    with open_store(tmp_path/"db") as db:
        first,_ = dialogue(db,"check","仅核对 Q99",tools,test)
        change_access(db,"s","grant")
        actions = [("create_file",dict(path="new.txt",content="created"))]
        actions.extend(("read_file",dict(path=f"t{i}.py")) for i in range(10))
        second,_ = dialogue(db,"edit","继续",tools,*actions)
        change_access(db,"s","grant")
    with open_store(tmp_path/"db") as db:
        _,sent = dialogue(db,"again","继续",tools,lambda p:receipt(p,"run_tests"),test,window=1)
        data = work(sent[0])
        assert len(data["steps"]) <= 8 and "Q99" in data["user"]
        assert "exit=1 (后有写入)" in str(data) and "new.txt" in str(data)
        assert "FAILED_AT_17" not in str(sent[0]) and "FAILED_AT_17" in output(sent[1])["text"]
        assert output(sent[1])["source"] == first["run_id"] and data["source"] == second["run_id"]
        assert output(sent[2])["snapshot_state"] == "changed" and runner.count == 2


def test_bare_followup_protects_authorized_goal_without_tools_or_summary(tmp_path):
    with open_store(tmp_path/"db") as db:
        source,_ = dialogue(db,"first","否决重试，因为可能重复扣款。",{})
        change_access(db,"s","grant")
        _,sent = dialogue(db,"one","继续",{},window=1)
        assert str(sent[0]).count("重复扣款")==1
        for key in ("two","three"):
            res,sent = dialogue(db,key,"继续",{},window=1)
            assert "重复扣款" in str(sent[0]) and res["result"]["context"]["work_origin"]==source["run_id"]
        change_access(db,"s","revoke")
        _,sent = dialogue(db,"after","继续",{},window=1)
        assert "重复扣款" not in str(sent[0])


def test_checkpoint_peer_only_gets_selected_evidence_and_still_requires_user_quote(tmp_path):
    folder = tmp_path/"files"
    folder.mkdir()
    (folder/"sample.txt").write_bytes(b"OLD_RECEIPT")
    tools = Workspace(folder).registry()
    with open_store(tmp_path/"db") as db:
        project = manage(db,"s",{"action":"create","name":"演练"})["id"]
        for session in ("s","target"):
            db.note(session,"演练")
            manage(db,session,{"action":"move","id":project})
        src, _ = source_turn(db,folder)
        change_access(db,"s","grant")
        save_checkpoint(db,"s",goal="复核",source=src,constraints=["只核对 B17。"],next_step="创建回执")
        write = ("create_file",dict(path="done.txt",content="ok"))
        result, sent = dialogue(db,"resume",f"继续任务 #{src}",tools,lambda p:receipt(p,"read_file"),
                                write, ("read_context",dict(source=str(src))),write,session="target")
        assert output(sent[1])["session"] == "s" and "OLD_RECEIPT" in output(sent[1])["text"]
        assert output(sent[2])["error"] == "checkpoint_unverified"
        assert output(sent[4])["status"] == "created" and result["result"]["context"]["checkpoint_verified"]
        change_access(db,"s","revoke")
        assert not db.completed_turns("target",1,source=result["run_id"])


@pytest.mark.parametrize("changed", [False, True])
def test_long_checkpoint_notes_page_is_versioned_and_cannot_verify_instructions(tmp_path,changed):
    with open_store(tmp_path/"db") as db:
        source = dialogue(db,"a","仅核对。",{})[0]["run_id"]
        change_access(db,"s","grant")
        state = dict(source=source,goal="检查",constraints=["仅核对。"],next_step="记录",state="blocked",
                     progress="NOTES"+"x"*8500,blockers="待复核")
        save_checkpoint(db,"s",**state)
        def page(p):
            content, = [m["content"] for m in p["messages"] if m["content"].startswith(CHECKPOINT_HEADER)]
            obj = json.loads(content[len(CHECKPOINT_HEADER):])
            assert obj["state"] == "blocked" and obj["constraints"] == ["仅核对。"]
            assert "x"*200 not in content and obj["blockers"]=="待复核"
            if changed:
                save_checkpoint(db,"s",**state,base_version=1)
            return "read_context", {"source":obj["read_context"]}
        tools = {"write":ToolSpec("path",pytest.fail,"写",permission="workspace_write")}
        rec, sent = dialogue(db,"b","继续任务",tools,page,("write",dict(path="a")),input_token_limit=7200)
        if changed:
            assert output(sent[1])["error"] == "source_unavailable"
        else:
            notes = output(sent[1])
            assert "NOTES" in notes["text"] and notes["next"].endswith("@1200") and notes["items"]==[]
        assert output(sent[2])["error"] == "checkpoint_unverified"
        assert rec["result"]["context"]["input_budget"][0]["brief_checkpoint"]


@pytest.mark.parametrize("boundary", ["selected","old_grant","superseded","unrelated"])
def test_peer_resume_checks_grant_boundary_task_and_version_before_loading_progress(tmp_path,boundary):
    folder = tmp_path/"files"
    folder.mkdir()
    (folder/"now.txt").write_bytes(b"RECENT_STATUS")
    tools = Workspace(folder).registry()
    with open_store(tmp_path/"db") as db:
        project = manage(db,"s",{"action":"create","name":"演练"})["id"]
        for session in ("s","target"):
            db.note(session,"演练")
            manage(db,session,{"action":"move","id":project})
        source = dialogue(db,"start","核对 B17。",{})[0]["run_id"]
        change_access(db,"s","grant")
        state = dict(source=source,goal="核对",constraints=["B17"],next_step="确认",progress="x"*12000)
        save_checkpoint(db,"s",**state)
        request = "核对另一件事" if boundary=="unrelated" else "继续任务"
        recent,_ = dialogue(db,"later",request,tools,("read_file",{"path":"now.txt"}))
        if boundary!="old_grant":
            change_access(db,"s","grant")
        if boundary=="superseded":
            save_checkpoint(db,"s",**state,base_version=1)
        actions = [lambda p:receipt(p,"read_file")] if boundary=="selected" else []
        result,sent = dialogue(db,"resume",f"继续任务 #{source}",tools,*actions,session="target",
                               input_token_limit=10500)
        assert result["result"]["context"]["input_budget"][0]["brief_checkpoint"]
        if actions:
            assert output(sent[1])["source"] == recent["run_id"] and "RECENT_STATUS" in output(sent[1])["text"]
        else:
            assert "now.txt" not in str(sent) and "RECENT_STATUS" not in str(sent)


def test_budget_can_drop_only_the_index_and_disable_its_handles(tmp_path):
    folder = tmp_path/"files"
    folder.mkdir()
    (folder/"sample.txt").write_bytes(b"OLD_RECEIPT")
    with open_store(tmp_path/"db") as db:
        _, event = source_turn(db,folder)
        change_access(db,"s","grant")
        def fill(p):
            if not any(m["role"]=="tool" for m in p["messages"]):
                plain = [m for m in p["messages"] if "历史回执" not in str(m["content"])]
                p["padding"] = "x"*(11900-estimate_input_tokens({**p,"padding":"","messages":plain}))
            return p
        rec, sent = dialogue(db,"next","继续",Workspace(folder).registry(),
                             ("read_artifact",dict(artifact=f"r-{event}")),prepare_request=fill,input_token_limit=12000)
        assert rec["result"]["context"]["input_budget"][0]["brief_work"]
        assert "read_file=ok" in str(sent[0]) and "sample.txt" not in str(sent[0])
        assert output(sent[1])["error"]=="artifact_unavailable"


def test_public_web_fold_retains_url_and_uses_only_current_turn_snapshot(tmp_path):
    called = []
    def fetch(url):
        called.append(url)
        return dict(url=url,title="Title",text="x"*1700+"WEB_MARKER"+"z"*2400,truncated=True)
    tools = {"read_web":ToolSpec("url",fetch,"公开资料",permission="public_web")}
    urls = [f"https://example.org/{i}" for i in range(3)]
    handles = []
    def recover(p):
        first = json.loads(next(m["content"] for m in p["messages"] if m["role"]=="tool"))
        assert first["url"]==urls[0] and first["truncated"] and "WEB_MARKER" not in first["preview"]
        assert "read_artifact" in {t["function"]["name"] for t in p["tools"]}
        handles.append(first["artifact"])
        return "read_artifact", dict(artifact=first["artifact"],start="1500")
    with open_store(tmp_path/"db") as db:
        dialogue(db,"old","PRIVATE_TEXT",{})
        actions = [("read_web",{"url":u}) for u in urls]
        _,sent = dialogue(db,"web","阅读",tools,*actions,recover,public_only=True,input_token_limit=10240)
        assert {t["function"]["name"] for t in sent[0]["tools"]}=={"read_web"}
        assert "PRIVATE_TEXT" not in str(sent) and output(sent[-1])["session"] is None
        assert "WEB_MARKER" in output(sent[-1])["text"] and called==urls
        assert db.db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]==0
        _,later = dialogue(db,"later","再读",tools,("read_artifact",dict(artifact=handles[0])),public_only=True)
        assert output(later[-1])["error"]=="unknown_tool" and called==urls
