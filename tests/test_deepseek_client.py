import json
import subprocess
import sys

import pytest

from evomind.llm.deepseek_client import DeepSeekClient, budget_status, budget_summary
from evomind.memory.center import extraction_usage
from evomind.core.models import ModelBudgetError, ModelTransportError
from evomind.storage.store import open_store


def test_online_web_and_client_require_an_explicit_shared_budget(tmp_path, monkeypatch, capsys):
    import evomind.__main__ as cli
    from evomind.web import server
    path = tmp_path / "a.db"
    argv = ["--db", str(path), "web", "--deepseek"]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    started = []
    monkeypatch.setattr(server, "serve", lambda *args: started.append(True))
    with open_store(path) as store, pytest.raises(ValueError, match="预算"):
        DeepSeekClient(store, "fake")
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert "--budget-usd" in capsys.readouterr().err and not started
    assert cli.main([*argv, "--budget-usd", "0.02", "--max-requests", "4"]) == 0
    with open_store(path) as store:
        assert budget_summary(store)["remaining_requests"] == 4
    assert started == [True]


@pytest.mark.parametrize("outcome", ["timeout", "no_usage", "over", "settled"])
def test_budget_survives_restart_and_uncertain_receipts(tmp_path, outcome):
    path = tmp_path / "ledger.db"
    posts = []
    def post(key, body):
        posts.append(body)
        if outcome == "timeout":
            raise TimeoutError("private transport data")
        if outcome == "no_usage":
            return {}
        return {"usage": {"prompt_tokens": 6, "completion_tokens": 600 if outcome == "over" else 3}}

    with open_store(path) as store:
        store.begin_turn("a", "t", "hello")
        client = DeepSeekClient(store, "test", "0.03", 1, post=post)
        def request():
            return client.complete({"messages": []}, session="a", turn_id="t")
        if outcome == "settled":
            request()
        else:
            with pytest.raises((ModelBudgetError, ModelTransportError)):
                request()
    with open_store(path) as store:
        store.begin_turn("b", "u", "new session")
        client = DeepSeekClient(store, "test", "0.03", 1, post=post)
        with pytest.raises(ModelBudgetError):
            client.complete({"messages": []}, session="b", turn_id="u")
        with pytest.raises(ValueError, match="同一"):
            DeepSeekClient(store, "test", "0.09", 10, post=post)
        assert len(posts) == len(budget_status(store)["requests"]) == 1
        record, = budget_status(store)["requests"]
        summary = budget_summary(store)
        assert summary["remaining_requests"] == 0 and "requests" not in summary
        assert summary["accounted_usd"] == budget_status(store)["accounted_usd"]
        assert record["status"] == {"timeout": "reserved", "no_usage": "reserved",
                                    "over": "over_reservation", "settled": "settled"}[outcome]
        assert record["reserved_nusd"] > 0


def test_dollar_preflight_blocks_before_network(tmp_path):
    with open_store(tmp_path / "db") as store:
        store.begin_turn("s", "t", "input")
        client = DeepSeekClient(store, "test", "0.000000001", 12, post=pytest.fail)
        with pytest.raises(ModelBudgetError, match="发送前"):
            client.complete({"messages": []}, session="s", turn_id="t")
        assert not budget_status(store)["requests"]


def test_web_usage_is_recorded_separately_from_limited_calls(tmp_path):
    def post(key, body):
        return {"usage": {"prompt_tokens": 8, "completion_tokens": 3}}
    with open_store(tmp_path / "mixed.db") as store:
        store.begin_turn("s", "turn", "你好")
        limited = DeepSeekClient(store, "test", "0.01", 1, post=post)
        interactive = DeepSeekClient(store, "test", post=post)
        for _ in range(13):
            interactive.complete({"messages": []}, session="s", turn_id="turn")
        assert budget_summary(store)["remaining_requests"] == 1
        limited.complete({"messages": []}, session="s", turn_id="turn")
        with pytest.raises(ModelBudgetError):
            limited.complete({"messages": []}, session="s", turn_id="turn")
        records = budget_status(store)["requests"]
        assert [r["phase"] for r in records] == ["web_answer"] * 13 + ["answer"]
        assert all(r["status"] == "settled" and r["estimated_nusd"] > 0 for r in records)


def test_memory_center_usage_counts_only_extraction_receipts(tmp_path):
    def synthetic_reply(key, body):
        return {"usage": {"prompt_tokens": 9, "completion_tokens": 5}}
    with open_store(tmp_path / "usage.db") as store:
        store.begin_turn("a", "one", "示例")
        client = DeepSeekClient(store, "test", "0.01", 3, post=synthetic_reply)
        client.complete({"messages": []}, session="a", turn_id="one")
        client.complete({"messages": [], "response_format": {"type": "json_object"}}, session="a", turn_id="one")
        ledger = budget_status(store)["requests"]
        assert extraction_usage(store) == dict(requests=1, input_tokens=9, output_tokens=5,
                                               estimated_nusd=ledger[1]["estimated_nusd"], unresolved=0)


# 子进程只替换 HTTPS 返回；CLI、供应商请求体、实际工具、预算和 SQLite 均走生产路径。
OFFLINE_PROVIDER = """
import json, os
from evomind.llm import deepseek_client
from evomind.__main__ import main
os.environ['DEEPSEEK_API_KEY'] = 'synthetic-test-key'
def post(key, body):
    request = json.loads(body)
    messages = request['messages']
    last = messages[-1]
    reason = 'stop'
    content = '已收到。'
    message = {'role':'assistant'}
    if 'response_format' in request:
        assert 'tools' not in request and len(messages) == 2
        text = last['content']
        quote = text.split('。')[0] + '。'
        value = quote.split('是')[1][:-1]
        content = json.dumps({'candidates':[{'type':'plan','topic':'研究方向','value':value,'quote':quote}]})
    elif last['role'] == 'tool':
        data = json.loads(last['content'])
        if 'paper_id' in data:
            tool = ('get_paper', {'paper_id': data['paper_id']})
            reason = 'tool_calls'
        else:
            content = data['first_author']
    elif '第一作者' in last['content']:
        tool = ('get_project', {'project_id':'E17'})
        reason = 'tool_calls'
    elif last['content'] == '接着读什么？':
        facts = next(m['content'] for m in messages if '已确认的历史记录' in m['content'])
        assert '第一作者' not in str(messages)
        content = json.loads(facts.split('\\n',1)[1])['value']
    if reason == 'tool_calls':
        message['tool_calls'] = [{'id': tool[0], 'type':'function', 'function':{
            'name':tool[0], 'arguments':json.dumps(tool[1])}}]
    else:
        if 'response_format' not in request:
            content += '\\n@wm:Y' if last['role'] == 'tool' or '研究方向是' in last['content'] else '\\n@wm:N'
        message['content'] = content
    return {'choices':[{'finish_reason':reason,'message':message}],'model':request['model'],
            'usage':{'prompt_tokens':100, 'completion_tokens':20}}
deepseek_client.post_chat = post
raise SystemExit(main())
"""


def test_paper_assistant_cli_two_sessions_through_budgeted_transport(tmp_path):
    path = tmp_path / "journey.db"
    def cli(session, *args):
        cmd = [sys.executable, "-X", "utf8", "-c", OFFLINE_PROVIDER, "--db", str(path), "--session", session, *args]
        return subprocess.run(cmd, capture_output=True, encoding="utf8", check=True).stdout.strip()

    live_options = ["chat", "--profile", "legacy", "--deepseek", "--budget-usd", "0.03", "--max-requests", "12"]
    assert cli("A", *live_options, "我的研究方向是图检索。请查 E17 的第一作者。") == "林悦"
    assert "已记住" in cli("A", "chat", "确认记住")
    assert cli("B", *live_options, "接着读什么？") == "图检索"
    cli("B", *live_options, "我的研究方向是证据检索。")
    assert "图检索" in cli("B", "chat", "查看待确认记忆")
    assert "已记住" in cli("B", "chat", "确认记住")
    assert cli("C", *live_options, "接着读什么？") == "证据检索"
    with open_store(path) as store:
        usage = budget_status(store)
        assert [r["phase"] for r in usage["requests"]] == [
            "answer", "answer", "answer", "extraction", "answer", "answer", "extraction", "answer"]
        assert usage["accounted_usd"] == "0.000432"
        original, changed = store.versions("研究方向")
        source = store.turn("A", json.loads(original["trace"])["source_turn"])
        assert [x["call"]["request"]["name"] for x in source["result"]["history"]] == ["get_project", "get_paper"]
        assert store.turn("B", json.loads(changed["trace"])["source_turn"])["user_text"] == "我的研究方向是证据检索。"
