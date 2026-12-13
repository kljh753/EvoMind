import json
from unittest.mock import Mock

import pytest

from evomind.evaluation import deepseek_demo as demo
from evomind.core.models import ModelProtocolError


def test_demo_uses_three_limited_requests_and_records_usage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-key")
    seen = []

    def fake_post(key, body):
        request = json.loads(body)
        seen.append(request)
        assert request["thinking"] == {"type": "disabled"}
        assert request["model"] == "deepseek-flash"
        assert request["max_tokens"] == 256
        message = {"role": "assistant"}
        if len(seen) < 3:
            name, args = [("get_project", {"project_id": "E17"}), ("get_paper", {"paper_id": "P19"})][len(seen) - 1]
            message["tool_calls"] = [{
                "id": f"m{len(seen)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]
            reason = "tool_calls"
        else:
            message["content"] = "第一作者是林悦。"
            reason = "stop"
        return {
            "choices": [{"message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 20}, "model": demo.MODEL,
        }

    monkeypatch.setattr(demo, "post_chat", fake_post)
    assert demo.main() == 0
    assert len(seen) == 3
    raw = next((tmp_path / "private").glob("*.json")).read_text(encoding="utf-8")
    assert "synthetic-key" not in raw
    report = json.loads(raw)
    assert report["passed"]
    assert report["estimated_peak_usd_for_received_usage"] == str(demo.peak_cost(1500, 60))


def test_limits_checked_before_sending(monkeypatch):
    post = Mock(return_value={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    monkeypatch.setattr(demo, "post_chat", post)
    client = demo.DemoClient("synthetic-key")
    with pytest.raises(ModelProtocolError, match="费用"):
        client.complete({"messages": [{"role": "user", "content": "x" * 40000}], "tools": []})
    post.assert_not_called()
    for _ in range(3):
        client.complete({"messages": [], "tools": []})
    with pytest.raises(ModelProtocolError, match="请求上限"):
        client.complete({"messages": [], "tools": []})
    assert post.call_count == 3


def test_missing_usage_stops_demo(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-key")
    post = Mock(return_value={"usage": {}})
    monkeypatch.setattr(demo, "post_chat", post)
    assert demo.main() == 1
    post.assert_called_once()


def test_local_key_configuration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert demo.load_key() == ""
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=local-example", encoding="utf-8-sig")
    assert demo.load_key() == "local-example"
