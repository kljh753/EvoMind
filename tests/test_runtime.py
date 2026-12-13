from dataclasses import replace

import pytest

from evomind.tools import catalog as tools
from evomind.core.models import FinalAnswer, ToolRequest, ToolResult, paper_author_script
from evomind.core.runtime import dispatch_local, run


def stale_paper_reply(call):
    """保留实际查询动作，用过期回执替换其返回值。"""
    reply = dispatch_local(call, registry=tools.query_registry())
    if call.request.name == "get_paper":
        return ToolResult("old_call", {"first_author": "旧结果作者"})
    return reply


def test_script_reads_current_project_result(monkeypatch):
    monkeypatch.setitem(tools._PROJECT_PAPERS, "E17", "P07")
    monkeypatch.setitem(tools._FIRST_AUTHORS, "P07", "沈宁")
    result = run("E17", paper_author_script, registry=tools.query_registry(), max_tool_calls=2)
    assert result.stop_reason == "final_answer"
    assert result.text == "第一作者是沈宁。"
    assert result.trace[1].call.request == ToolRequest("get_paper", {"paper_id": "P07"})
    assert all(attempt.received_id == attempt.call.call_id for attempt in result.trace)


def test_recovers_using_only_the_retry_reply():
    paper_calls = []

    def dispatch(call):
        if call.request.name == "get_paper":
            paper_calls.append(call)
            if len(paper_calls) == 1:
                return stale_paper_reply(call)
        return dispatch_local(call, registry=tools.query_registry())

    result = run("E17", paper_author_script, registry=tools.query_registry(), dispatch=dispatch)
    assert result.stop_reason == "final_answer"
    assert result.text == "第一作者是林悦。"
    assert len(paper_calls) == 2
    first, retry = paper_calls
    assert first.request == retry.request
    assert first.call_id != retry.call_id
    assert result.trace[1].received_id == "old_call"
    assert result.trace[2].retry_of == first.call_id
    assert [entry.call for entry in result.history] == [result.trace[0].call, retry]


def test_persistent_mismatch_stops_after_two_paper_calls():
    result = run("E17", paper_author_script, registry=tools.query_registry(), dispatch=stale_paper_reply, max_tool_calls=8)
    assert result.stop_reason == "call_id_mismatch"
    assert [a.call.request.name for a in result.trace] == ["get_project", "get_paper", "get_paper"]
    assert [e.call.request.name for e in result.history] == ["get_project"]
    assert "已查到项目 E17 关联论文 P19，但未能确认第一作者。" in result.text
    assert "重试后调用 ID 仍然错配" in result.text
    assert "旧结果作者" not in result.text


def test_budget_prevents_retry():
    result = run("E17", paper_author_script, registry=tools.query_registry(), dispatch=stale_paper_reply, max_tool_calls=2)
    assert result.stop_reason == "tool_budget_exhausted"
    assert len(result.trace) == 2
    assert len(result.history) == 1
    assert "错配" in result.text and "预算" in result.text and "P19" in result.text


@pytest.mark.parametrize(
    ("project_id", "expected_error", "calls"),
    [("E99", "project_not_found", 1), ("E17", "paper_not_found", 2)],
)
def test_matched_business_error_reaches_model_once(monkeypatch, project_id, expected_error, calls):
    monkeypatch.delitem(tools._FIRST_AUTHORS, "P19")
    result = run(project_id, paper_author_script, registry=tools.query_registry())
    error = result.history[-1].reply.result
    assert error["error"] == expected_error
    assert result.text == error["message"]
    assert len(result.trace) == calls
    assert all(a.retry_of is None for a in result.trace)


def test_unlisted_tool_is_not_replayed_on_mismatch():
    def dispatch(call):
        return replace(dispatch_local(call, registry=tools.query_registry()), call_id="old_call")

    result = run("", lambda task, history: ToolRequest("send_message", {}), dispatch=dispatch)
    assert result.stop_reason == "call_id_mismatch"
    assert len(result.trace) == 1
    assert not result.history


def test_zero_budget_allows_final_answer_but_no_dispatch():
    finished = run("", lambda task, history: FinalAnswer("完成"), max_tool_calls=0)
    assert finished.stop_reason == "final_answer"
    blocked = run("E17", paper_author_script, registry=tools.query_registry(), max_tool_calls=0)
    assert blocked.stop_reason == "tool_budget_exhausted"
    assert not blocked.trace
