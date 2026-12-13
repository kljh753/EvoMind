import json
from unittest.mock import Mock

import pytest

from evomind.llm.chat_adapter import ChatAdapter, ChatToolRequest, parse_chat_response
from evomind.core.models import ToolResult
from evomind.core.runtime import dispatch_local, run
from evomind.tools.catalog import query_registry


def response(reason, content=None, calls=None):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"finish_reason": reason, "message": message}]}


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_parses_provider_request():
    reply = response("tool_calls", "正在查论文。", [call("m2", "get_paper", '{"paper_id":"P19"}')])
    assert parse_chat_response(reply) == ChatToolRequest("get_paper", {"paper_id": "P19"}, "m2", "正在查论文。")


def test_retry_returns_verified_author_under_original_provider_id():
    task = "项目 E17 关联论文的第一作者是谁？"
    registry = query_registry()
    first_paper_attempt = True

    def dispatch(local_call):
        nonlocal first_paper_attempt
        result = dispatch_local(local_call, registry=registry)
        if local_call.request.name == "get_paper" and first_paper_attempt:
            first_paper_attempt = False
            return ToolResult("stale-id", {"first_author": "旧作者"})
        return result

    def complete(payload):
        messages = payload["messages"]
        assert messages[0] == {"role": "user", "content": task}
        if len(messages) == 1:
            assert payload["parallel_tool_calls"] is False
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in payload["tools"]}
            assert schemas["get_project"]["required"] == ["project_id"]
            assert schemas["get_paper"]["properties"]["paper_id"] == {"type": "string"}
            return response("tool_calls", calls=[call("m1", "get_project", '{"project_id":"E17"}')])
        last = messages[-1]
        assert last["role"] == "tool"
        data = json.loads(last["content"])
        if len(messages) == 3:
            assert messages[1]["tool_calls"][0]["id"] == last["tool_call_id"] == "m1"
            return response("tool_calls", "查询作者。", [call("m2", "get_paper", json.dumps(data))])
        assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool"]
        assert messages[3]["content"] == "查询作者。"
        assert messages[3]["tool_calls"][0]["id"] == last["tool_call_id"] == "m2"
        assert data == {"first_author": "林悦"}
        return response("stop", f"第一作者是{data['first_author']}。")

    provider = Mock(side_effect=complete)
    result = run(task, ChatAdapter(provider, registry=registry), dispatch=dispatch, registry=registry)
    assert result.text == "第一作者是林悦。"
    assert result.stop_reason == "final_answer"
    project, failed, retried = result.trace
    assert failed.received_id == "stale-id" and retried.retry_of == failed.call.call_id
    assert retried.call.call_id != failed.call.call_id
    assert provider.call_count == 3
    wire = json.dumps([inv.args[0] for inv in provider.call_args_list], ensure_ascii=False)
    for quarantined in ("旧作者", "stale-id", project.call.call_id, failed.call.call_id, retried.call.call_id):
        assert quarantined not in wire


def test_direct_final_answer_never_dispatches():
    dispatch = Mock()
    result = run("你好", ChatAdapter(lambda payload: response("stop", "你好！")), dispatch=dispatch)
    assert (result.text, result.stop_reason, result.trace) == ("你好！", "final_answer", [])
    dispatch.assert_not_called()


@pytest.mark.parametrize("reply", [
    {"choices": []},
    response("tool_calls", calls=[call("m1", "get_project", "broken")]),
    response("tool_calls", calls=[call("m1", "get_project", "[]")]),
    response("tool_calls", calls=[call("m1", "get_project", "{}"), call("m2", "get_paper", "{}")]),
])
def test_incomplete_or_unsupported_reply_stops_before_dispatch(reply):
    dispatch = Mock()
    result = run("查询", ChatAdapter(lambda payload: reply), dispatch=dispatch)
    assert result.stop_reason == "model_protocol_error"
    assert result.text
    dispatch.assert_not_called()


@pytest.mark.parametrize("reply,reason", [
    (response("length", "半句答复"), "partial_answer"),
    (response("length", ""), "model_output_limit"),
    (response("length", "准备调用", calls=[call("m1", "get_project", "{")]), "model_output_limit"),
])
def test_length_stops_without_dispatch_or_retry(reply, reason):
    provider = Mock(return_value=reply)
    dispatch = Mock()
    result = run("查询", ChatAdapter(provider), dispatch=dispatch)
    assert result.stop_reason == reason
    if reason == "partial_answer":
        assert result.text == "半句答复"
    provider.assert_called_once()
    dispatch.assert_not_called()


def test_read_batch_roundtrip_keeps_one_assistant_message_and_all_ids():
    registry = query_registry()
    pair = [call("p", "get_project", '{"project_id":"E17"}'), call("a", "get_paper", '{"paper_id":"P19"}')]
    def provider(payload):
        if payload["messages"][-1]["role"] == "user":
            return response("tool_calls", calls=pair)
        msgs = payload["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool"]
        assert [c["id"] for c in msgs[1]["tool_calls"]] == [m["tool_call_id"] for m in msgs[2:]] == ["p", "a"]
        return response("stop", "完成")
    adapter = ChatAdapter(provider, registry=registry, batch_tools=registry, dispatch_limit=2)
    result = run("离线批读取", adapter, registry=registry, max_tool_calls=2)
    assert result.stop_reason == "final_answer" and len(result.trace) == 2


@pytest.mark.parametrize("limit,second,name", [(1,"b","get_paper"),(2,"a","get_paper"),(2,"b","other")])
def test_read_batch_rejects_whole_group_before_dispatch(limit, second, name):
    registry = query_registry()
    provider = lambda _: response("tool_calls", calls=[call("a","get_project","{}"),call(second,name,"{}")])
    adapter = ChatAdapter(provider, registry=registry, batch_tools=registry, dispatch_limit=limit)
    result = run("离线批读取", adapter, registry=registry, max_tool_calls=limit)
    assert result.stop_reason == "model_protocol_error" and result.trace == []
