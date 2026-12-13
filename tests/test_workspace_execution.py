import json
import os
from pathlib import Path

import pytest

from evomind.core.chat import run_turn
from evomind.storage.store import open_store
from evomind.tools.executor import execute_tool
from evomind.tools.files import LocalFiles
from evomind.tools.wasi import WasiPython
from evomind.tools.workspace import Workspace


def call(name, sequence, **arguments):
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"id":str(sequence),"type":"function","function":{"name":name,"arguments":json.dumps(arguments)}}]}}]}


def answer():
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"完成"}}]}


def invoke(tools, name, **args):
    return execute_tool(name,args,registry=tools)


def test_grants_creation_content_search_precise_edit_and_stale_hash(tmp_path):
    root = tmp_path/"task"
    root.mkdir()
    assert "create_file" not in LocalFiles(root).registry()
    tools = Workspace(root).registry()
    assert not {"run_python","run_tests"} & tools.keys()
    first = invoke(tools,"create_file",path="demo.py",content="x = 1\r\nprint(x)\r\n")
    assert first["status"]=="created"
    assert invoke(tools,"create_file",path="demo.py",content="print(2)")["error"]=="already_exists"
    found = invoke(tools,"search_content",query="PRINT")
    assert found["items"]==[{"path":"demo.py","line":2,"text":"print(x)"}]
    edit = dict(path="demo.py",sha256=first["sha256"],old="x",new="z")
    assert invoke(tools,"edit_file",**edit)["error"]=="not_unique"
    edit.update(old="x = 1\n",new="x = 2\n")
    assert invoke(tools,"edit_file",**edit)["status"]=="edited"
    assert (root/"demo.py").read_bytes()==b"x = 2\r\nprint(x)\r\n"
    assert invoke(tools,"edit_file",**edit)["error"]=="stale_file"
    assert "x = 2" in invoke(tools,"run_shell",command="cat demo.py")["stdout"]
    assert invoke(tools,"run_shell",command="wc -l demo.py")["stdout"]=="2"
    assert invoke(tools,"run_shell",command="cat demo.py | other")["error"]=="command_denied"


@pytest.mark.parametrize("path",["../outside.py","/absolute.py",".env","file.db","C:other.txt","aux.txt","private/a.txt"])
def test_write_rejects_ungranted_paths(tmp_path,path):
    root = tmp_path/"task"
    root.mkdir()
    assert "error" in invoke(Workspace(root).registry(),"create_file",path=path,content="example")
    assert not list(root.iterdir())


def test_write_does_not_replace_hard_links(tmp_path):
    root = tmp_path/"task"
    root.mkdir()
    file = tmp_path/"original.py"
    file.write_text("one")
    try:
        os.link(file,root/"two.py")
    except PermissionError:
        pytest.skip("the host does not permit creating a test hard link")
    tools = Workspace(root).registry()
    assert "error" in invoke(tools,"read_file",path="two.py")
    assert list(root.iterdir())==[root/"two.py"] and file.read_text()=="one"


def test_write_rejects_secrets_and_wrong_runtime(tmp_path):
    root = tmp_path/"task"
    root.mkdir()
    tools = Workspace(root).registry()
    assert "error" in invoke(tools,"create_file",path="blank.py",content="password='synthetic'")
    assert not list(root.iterdir())
    with pytest.raises(ValueError):
        Workspace(root,database=root/"private.db")
    file = tmp_path/"invalid.zip"
    file.write_bytes(b"not a runtime")
    with pytest.raises(ValueError,match="校验"):
        WasiPython(file)


def test_mutations_are_single_step_and_allow_reread_after_change(tmp_path):
    root = tmp_path/"task"
    root.mkdir()
    file = root/"example.py"
    file.write_text("one")
    tools = Workspace(root).registry()
    with open_store(tmp_path/"a.db") as store:
        batch = call("create_file",1,path="new.txt",content="one")
        batch["choices"][0]["message"]["tool_calls"].append(
            call("read_file",2,path="example.py")["choices"][0]["message"]["tool_calls"][0])
        failed = run_turn(store,"s","请求",lambda p:batch,turn_id="batch",task_tools=tools)
        assert failed["result"]["stop_reason"]=="model_protocol_error" and not (root/"new.txt").exists()
        def local(p):
            steps = [json.loads(m["content"]) for m in p["messages"] if m["role"]=="tool"]
            if len(steps)==1:
                return call("edit_file",2,path="example.py",old="one",new="two",sha256=steps[0]["sha256"])
            if len(steps)<3:
                return call("read_file",1+len(steps),path="example.py")
            assert steps[2]["text"]=="two"
            return answer()
        turn = run_turn(store,"s","修改",local,turn_id="fix",task_tools=tools)
        assert turn["result"]["context"]["workspace"]=={"changed":["example.py"],"unittest":"not_run"}


def test_directory_grant_is_bound_to_identity_and_never_to_sidecars(tmp_path):
    root = tmp_path/"work"
    root.mkdir()
    tools = Workspace(root).registry()
    root.rename(tmp_path/"old")
    root.mkdir()
    (root/"note.txt").write_text("new owner")
    assert invoke(tools,"read_file",path="note.txt")["error"]=="path_denied"
    assert invoke(tools,"create_file",path="a.txt",content="abc")["error"]=="path_denied"
    for suffix in (".skills",".media",".artifacts"):
        side = tmp_path/("a.db"+suffix)
        side.mkdir()
        with pytest.raises(ValueError):
            Workspace(side,database=tmp_path/"a.db")


@pytest.fixture
def runner():
    archive = os.getenv("EVOMIND_WASI_PYTHON")
    if not archive:
        pytest.skip("supply the pinned CPython WASI archive for isolated execution checks")
    return WasiPython(Path(archive),30)


def test_wasi_real_program_has_only_a_read_only_filtered_snapshot(tmp_path,runner,monkeypatch):
    root = tmp_path/"work"
    root.mkdir()
    monkeypatch.setenv("EVOMIND_NEVER_GUEST","test-sentinel")
    (tmp_path/"outside.txt").write_text("not in snapshot")
    (root/".env").write_text("not in snapshot")
    (root/"note.txt").write_text("allowed")
    (root/"run.py").write_text("""import os
assert 'EVOMIND_NEVER_GUEST' not in os.environ
assert open('note.txt').read()=='allowed'
assert not os.path.exists('../outside.txt') and not os.path.exists('.env')
try:
    open('no.txt','w').write('not permitted')
except OSError:
    print('read-only')
else:
    raise AssertionError('writable')
try:
    import socket
    socket.socket()
except (OSError, ImportError, AttributeError):
    print('no network')
else:
    raise AssertionError('socket opened')
""",encoding="utf8")
    result = invoke(Workspace(root,runner=runner).registry(),"run_python",path="run.py")
    assert result.get("exit_code")==0, result
    assert "read-only" in result["stdout"] and "no network" in result["stdout"]
    assert not (root/"no.txt").exists()


def test_wasi_bug_fix_checks_pre_and_post_state(tmp_path,runner):
    (tmp_path/"calc.py").write_text("def plus(a,b): return a-b\n")
    (tmp_path/"test_calc.py").write_text("import unittest,calc\nclass Arithmetic(unittest.TestCase):\n"
        "    def test_plus(self): self.assertEqual(calc.plus(2,3),5)\n")
    tools = Workspace(tmp_path,runner=runner).registry()
    before = invoke(tools,"run_tests",path="test_calc.py")
    assert before.get("exit_code")==1 and "FAIL" in before["stderr"], before
    digest = invoke(tools,"read_file",path="calc.py")["sha256"]
    assert invoke(tools,"edit_file",path="calc.py",sha256=digest,old="a-b",new="a+b")["status"]=="edited"
    after = invoke(tools,"run_tests",path="test_calc.py")
    assert after.get("exit_code")==0 and "OK" in after["stderr"], after
    assert all(0<r["fuel_used"]<=8_000_000_000 for r in (before,after))
    assert before["snapshot_sha256"]!=after["snapshot_sha256"]


def test_wasi_time_fuel_and_output_bounds(runner):
    capped = runner.run({"a.py":b"print('x'*50000)"},"a.py")
    assert capped.get("exit_code")==0 and capped["truncated"] and len(capped["stdout"])<=12288, capped
    stopped = runner.run({"a.py":b"while True: pass"},"a.py")
    assert stopped["error"] in ("sandbox_timeout","sandbox_fuel") and stopped["exit_code"] is None
    runner.seconds = 2
    assert runner.run({"a.py":b"import time; time.sleep(20)"},"a.py")["timed_out"]
