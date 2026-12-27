import json
from threading import Event
from uuid import uuid4

import pytest

from evomind.core.chat import run_turn
from evomind.skills.library import change_skill, library
from evomind.storage.store import open_store
from evomind.tools import public_web
from evomind.tools.executor import ToolFailure, execute_tool
from evomind.tools.files import LocalFiles, redact_arguments
from evomind.tools.spec import ToolSpec


def answer(text):
    return {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":text}}]}


def tool(name, args):
    return {"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[
        {"type":"function","id":uuid4().hex,"function":{"name":name,
            "arguments":args if isinstance(args,str) else json.dumps(args)}}
    ]}}]}


def test_error_timeout_and_result_size():
    unblock = Event()

    def fail(query):
        raise RuntimeError("private credential text")

    registry = {
        "fail":ToolSpec("query",fail,""),
        "slow":ToolSpec("query",lambda query:{"waited":unblock.wait(2)},"",timeout=.01),
        "long":ToolSpec("query",lambda query:{"data":"x"*100},"",max_result_bytes=20),
    }
    try:
        errors = [execute_tool(name,{"query":"test"},registry=registry)
                  for name in ("fail","slow","long","missing")]
        assert [error["error"] for error in errors] == ["tool_failed","tool_timeout","result_too_large","unknown_tool"]
        assert "credential" not in str(errors)
        assert execute_tool("long",{"query":5},registry=registry)["error"]=="invalid_arguments"
    finally:
        unblock.set()


def test_files_scope_and_secret_masking(tmp_path):
    root=tmp_path/"granted"
    root.mkdir()
    (root/"README.md").write_text("示范\napi_key='synthetic-private-token'\n",encoding="utf8")
    (root/".env").write_text("private",encoding="utf8")
    outside=tmp_path/"outside.py"
    outside.write_text("private",encoding="utf8")
    (root/"private").mkdir()
    tools=LocalFiles(root).registry()
    assert [row["path"] for row in execute_tool("list_files",{"path":"."},registry=tools)["items"]]==["README.md"]
    for path in ("../outside.py","C:/outside.py",".env","README.md:secret","private/a.md"):
        assert execute_tool("read_file",{"path":path},registry=tools).get("error")
    assert "synthetic-private-token" not in execute_tool("read_file",{"path":"README.md"},registry=tools)["text"]
    try:
        (root/"alias.py").symlink_to(outside)
    except OSError:
        return
    assert execute_tool("read_file",{"path":"alias.py"},registry=tools)["error"]=="path_denied"


def test_text_reads_preserve_the_size_limit_and_reject_concurrent_growth(tmp_path, monkeypatch):
    files = LocalFiles(tmp_path)
    path = tmp_path / "sample.txt"
    for size in (0, 512 * 1024):
        path.write_bytes(b"x" * size)
        assert files.raw_text(path.name)[0] == "x" * size
    path.write_bytes(b"x" * (512 * 1024 + 1))
    with pytest.raises(ToolFailure) as too_large:
        files.raw_text(path.name)
    assert too_large.value.code == "file_too_large"

    path.write_bytes(b"hello")
    locate = files.locate
    calls = []
    def grow(relative):
        calls.append(relative)
        if len(calls) == 2:
            with path.open("ab") as stream:
                stream.write(b"!")
        return locate(relative)
    monkeypatch.setattr(files, "locate", grow)
    with pytest.raises(ToolFailure) as changed:
        files.raw_text(path.name)
    assert changed.value.code == "path_denied"


def test_trace_redacts_invalid_nested_arguments_and_credentials():
    arguments={"query":{"secret":"nested-secret"},"authorization":"hidden", "path":"main.py"}
    assert redact_arguments(arguments)=={
        "query":"[invalid argument type]", "authorization":"[redacted]", "path":"main.py",
    }


@pytest.mark.parametrize("url",["http://example.com","https://user:pass@example.com","https://localhost",
                                "https://example.com:444","https://example.com/?token=x",
                                "https://127.0.0.1","https://example.com/?api_key=x"])
def test_public_url_policy(url):
    def resolve(*_):
        return [(0,0,0,"",("127.0.0.1",443))]

    with pytest.raises(ToolFailure,match="公网"):
        public_web.public_target(url,resolve)


def test_redirect_policy_rechecks_target(monkeypatch):
    class Redirect:
        status=302
        def getheader(self,key):
            return "https://127.0.0.1/admin" if key=="Location" else None

    class Connection:
        def request(self,*a,**kw): pass
        def getresponse(self): return Redirect()
        def close(self): pass

    import socket
    original=public_web.public_target

    def resolve(host,*_):
        ip="127.0.0.1" if host.startswith("127.") else "93.184.216.34"
        return [(socket.AF_INET,socket.SOCK_STREAM,0,"",(ip,443))]

    monkeypatch.setattr(public_web,"public_target",lambda url:original(url,resolve))
    monkeypatch.setattr(public_web,"PinnedHTTPS",lambda *_:Connection())
    with pytest.raises(ToolFailure,match="公网"):
        public_web.read_web("https://example.com/")


def test_crossref_doi_uses_exact_record(monkeypatch):
    def fetch(url, **_):
        assert url=="https://api.crossref.org/works/10.1038/nature14539"
        return url, {}, json.dumps({"message":{"title":["Deep learning"],"DOI":"10.1038/nature14539"}}).encode()

    monkeypatch.setattr(public_web,"fetch",fetch)
    result=public_web.search_public("https://doi.org/10.1038/nature14539","crossref")
    assert result["items"][0]["url"]=="https://doi.org/10.1038/nature14539"


def test_public_model_request_excludes_saved_private_context(tmp_path):
    with open_store(tmp_path/"test.db") as store:
        run_turn(store,"s","内部短语 xyz-private",lambda _:answer("仅供本机"),turn_id=str(uuid4()),workspace=True)
        store.remember("s","内部目标","private-value","plan")
        outbound=[]
        def provider(payload):
            outbound.append(payload)
            return answer("好的。")
        run_turn(store,"s","查询公开文档",provider,turn_id=str(uuid4()),workspace=True,window=8,
                 public_only=True,task_tools=public_web.registry())
        wire=json.dumps(outbound[0],ensure_ascii=False)
        assert "xyz-private" not in wire and "private-value" not in wire
        assert {tool["function"]["name"] for tool in outbound[0]["tools"]}=={"search_web","read_web"}


def test_project_skill_from_two_real_reads_and_reuse(tmp_path):
    root=tmp_path/"granted"
    root.mkdir()
    for name,text in {"README.md":"Demo overview","NOTES.md":"General descriptions", "main.py":"from parser import parse",
                      "parser.py":"def parse(): return 'holdout'"}.items():
        (root/name).write_text(text,encoding="utf8")
    tools=LocalFiles(root).registry()

    def run(store,session,text,*replies,scopes=tools,**options):
        captured=[]
        playback=iter(replies)
        def complete(payload):
            captured.append(payload)
            return next(playback)
        result=run_turn(store,session,text,complete if replies else None,turn_id=str(uuid4()),
                        workspace=True,task_tools=scopes,max_tool_calls=6,**options)
        return result,captured

    file_calls=[tool("list_files",{"path":"."}),tool("read_file",{"path":"README.md"})]
    db=tmp_path/"library.db"
    with open_store(db) as store:
        docs_only,_=run(store,"demo","先看看项目文档",*file_calls,
                        tool("read_file",{"path":"NOTES.md"}),answer("已查看说明。"))
        with pytest.raises(ValueError,match="没有可自动提取"):
            change_skill(store,"demo",{"action":"extract","source":docs_only["run_id"]})
        source,payloads=run(store,"demo","请帮我分析项目源码",tool("read_file","{invalid"),
                            *file_calls,tool("read_file",{"path":"main.py"}),answer("已核对入口。"))
        trace=source["result"]
        assert [row["status"] for row in trace["trace"]]==["error","ok","ok","ok"]
        assert trace["history"][0]["reply"]["result"]["error"]=="invalid_arguments"
        assert "from parser import parse" in payloads[-1]["messages"][-1]["content"]
        proposal,captured=run(store,"demo","把刚才的方法保存为技能")
        assert not captured and proposal["result"]["context"]["skill_candidate"]["created"]
        skill,=library(store)
        assert skill["state"]=="candidate" and skill["source"]==source["run_id"]
        assert "main.py" not in skill["steps"]
        assert "轨迹已核对" in skill["metadata"]["validation"]
        args={"id":skill["id"],"version":1}
        change_skill(store,"demo",{**args,"action":"enable"})

    with open_store(db) as store:
        new,payloads=run(store,"new","想做一次源码分析",tool("read_skill",{"skill":str(skill["id"])}),
                         *file_calls,tool("read_file",{"path":"parser.py"}),answer("已核对 parser.py。"))
        assert "holdout" in payloads[-1]["messages"][-1]["content"]
        assert new["result"]["context"]["used_skill"]==args
        assert new["result"]["context"]["skill_matches"][0]["id"]==skill["id"]
        assert skill["steps"] not in json.dumps(payloads[0],ensure_ascii=False)
        assert skill["steps"] in json.loads(payloads[1]["messages"][-1]["content"])["steps"]
        _,ungranted=run(store,"other","源码分析",answer("请授权目录。"),scopes={})
        assert {"read_file","read_skill"}.isdisjoint(t["function"]["name"] for t in ungranted[0].get("tools", ()))
        change_skill(store,"new",{**args,"action":"feedback","run":new["run_id"],"note":"核对失败分支。"})
        change_skill(store,"new",{**args,"action":"edit","name":skill["name"],"terms":skill["terms"],
                     "steps":skill["steps"]+"\n核对失败分支。","notes":"区分成功与失败路径",
                     "feedback_run":new["run_id"],"feedback_note":"核对失败分支。"})
        change_skill(store,"new",{"id":skill["id"],"version":2,"action":"enable"})
        updated,_=run(store,"third","源码分析",tool("read_skill",{"skill":str(skill["id"])}),answer("已加载修订。"))
        assert updated["result"]["context"]["used_skill"]["version"]==2
        assert library(store)[0]["versions"][0]["feedback_note"]=="核对失败分支。"
