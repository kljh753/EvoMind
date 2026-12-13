from unittest.mock import Mock

import pytest

from evomind.tools import executor
from evomind.tools.catalog import get_project
from dataclasses import replace


def test_dispatches_dependent_queries():
    project = executor.execute_tool("get_project", {"project_id": "E17"})
    assert project == {"paper_id": "P19"}
    assert executor.execute_tool("get_paper", project) == {"first_author": "林悦"}


def test_valid_request_preserves_lookup_error():
    assert executor.execute_tool("get_project", {"project_id": "E99"}) == get_project("E99")


def test_unknown_tool_lists_available_names():
    result = executor.execute_tool("find_paper", {"paper_id": "P19"})
    assert result["error"] == "unknown_tool"
    assert result["tool"] == "find_paper"
    assert "get_project" in result["message"] and "get_paper" in result["message"]


@pytest.mark.parametrize(
    ("arguments", "expected_hint"),
    [
        ({"paper_id": "P19"}, "get_paper(paper_id)"),
        ({}, "（无）"),
        ({"project_id": "E17", "extra": True}, "extra"),
        ({"project_id": 17}, "字符串"),
        (["E17"], "参数对象"),
    ],
)
def test_invalid_arguments_explained_before_execution(monkeypatch, arguments, expected_hint):
    handler = Mock(wraps=get_project)
    monkeypatch.setitem(executor._TOOLS, "get_project", replace(executor._TOOLS["get_project"], handler=handler))
    result = executor.execute_tool("get_project", arguments)
    handler.assert_not_called()
    assert result["error"] == "invalid_arguments"
    assert result["tool"] == "get_project"
    assert "project_id" in result["message"]
    assert expected_hint in result["message"]
