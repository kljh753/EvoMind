import json

import pytest

from evomind.core.chat import GENERAL_PROMPT, run_turn
from evomind.storage.store import open_store


def final(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


@pytest.mark.parametrize("profile,with_prompt,with_paper,with_schema", [
    ("legacy", False, True, False), ("prompt-only", True, True, False),
    ("menu-only", False, False, True), ("general", True, False, True),
    ("research", True, True, True)])
def test_actual_prompt_menu_and_dispatch(tmp_path, profile, with_prompt, with_paper, with_schema):
    requests = []
    def model(payload):
        requests.append(payload)
        if len(requests) == 1:
            return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
                "type": "function", "id": "q1", "function": {"name": "get_project", "arguments": '{"project_id":"E17"}'}
            }]}}]}
        return final("完成回放")

    with open_store(tmp_path / "synthetic.db") as store:
        t = run_turn(store, "s", "检查工具边界", model, profile=profile, turn_id="p")
    messages = requests[0]["messages"]
    assert [m["content"] for m in messages if m["role"] == "system"] == ([GENERAL_PROMPT] if with_prompt else [])
    tools = {t["function"]["name"]: t["function"] for t in requests[0].get("tools", ())}
    assert set(tools) == ({"get_project", "get_paper"} if with_paper else set())
    if with_paper:
        assert ("description" in tools["get_project"]) == with_schema
    else:
        assert "tools" not in requests[0]
    result = json.loads(requests[1]["messages"][-1]["content"])
    if with_paper:
        assert result == {"paper_id": "P19"}
    else:
        assert result["error"] == "unknown_tool"
    assert t["result"]["context"]["tools"] == list(tools) and len(requests) == 2


@pytest.mark.parametrize("limit,expected", [(None, 0), (4096, 1)])
def test_independent_history_can_keep_a_complete_long_pair(tmp_path, limit, expected):
    with open_store(tmp_path / "context.db") as store:
        run_turn(store, "s", "上轮问题", lambda _: final("答" * 400), turn_id="first")
        t = run_turn(store, "s", "如何衔接", lambda _: final("继续"), turn_id="second", history_bytes=limit)
        assert t["result"]["context"]["history_pairs"] == expected
