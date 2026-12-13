import base64
import io
import json
from copy import deepcopy

import pytest

from evomind.context.budget import estimate_input_tokens
from evomind.core.chat import run_turn
from evomind.llm.deepseek_client import DeepSeekClient, budget_status
from evomind.multimodal import media
from evomind.storage.store import open_store
from evomind.tools.spec import ToolSpec


def answer(text="已完成"):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 60, "completion_tokens": 5}}


def test_budget_keeps_newest_complete_pair_and_its_actual_dependencies(tmp_path):
    path = tmp_path / "chat.db"
    with open_store(path) as store:
        version = store.remember("s", "代号", "青松", "fact")
        old_text = "代号 " + "旧资料" * 180
        old = run_turn(store, "s", old_text, lambda _: answer("旧答复"), turn_id="old")
        assert old["result"]["context"]["memory_sources"] == [{"id": version}]
        run_turn(store, "s", "近期问题", lambda _: answer("近期回答"), turn_id="recent",
                 window=0, recall_memory=False)

    sent = []
    inspected = []

    def post(_, body):
        sent.append(json.loads(body))
        return answer()

    with open_store(path) as store:
        client = DeepSeekClient(store, "synthetic", post=post)
        turn = run_turn(store, "s", "现在继续", lambda p: client.complete(p, session="s", turn_id="next"),
                        turn_id="next", recall_memory=False, history_bytes=4096, input_token_limit=1200,
                        inspect=lambda observed, _: inspected.append(observed["dialogue"]))
        assert store.turn("s", "old")["user_text"] == old_text
        assert len(budget_status(store)["requests"]) == 1

    wire, = sent
    assert [(m["role"], m["content"]) for m in wire["messages"][1:]] == [
        ("user", "近期问题"), ("assistant", "近期回答"), ("user", "现在继续")]
    assert list(inspected[0]) == wire["messages"][1:3]
    context = turn["result"]["context"]
    assert "inherited_memory_ids" not in context
    check, = context["input_budget"]
    assert (check["dropped_history_pairs"], check["retained_history_pairs"]) == (1, 1)
    assert check["estimated_input_tokens"] == estimate_input_tokens({"messages": wire["messages"]}) <= 1200


@pytest.mark.parametrize("limit, can_send", [(4350, True), (2950, False)])
def test_budget_preserves_complete_tool_batch_or_blocks_followup(tmp_path, limit, can_send):
    calls = [{"id": value, "type": "function", "function": {"name": "read", "arguments": json.dumps({"query": value})}}
             for value in ("first", "second")]
    action = {**answer(), "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "tool_calls": calls}}]}
    sent = []

    def post(_, body):
        sent.append(json.loads(body))
        return action if len(sent) == 1 else answer()

    with open_store(tmp_path / "batch.db") as store:
        version = store.remember("s", "代号", "青松", "fact")
        run_turn(store, "s", "代号 " + "x" * 1450, lambda _: answer(), turn_id="previous")
        client = DeepSeekClient(store, "synthetic", post=post)
        turn = run_turn(store, "s", "本轮问题", lambda p: client.complete(p, session="s", turn_id="batch"),
                        turn_id="batch", task_tools={"read": ToolSpec("query", lambda query: {"text": "证" * 450},
                        "读取合成证据")}, history_bytes=4096, input_token_limit=limit, recall_memory=False)
        events = store.turn_events("s", "batch")
        assert sum(event["kind"] == "model_request" for event in events) == (2 if can_send else 1)
        assert len(budget_status(store)["requests"]) == len(sent) == (2 if can_send else 1)

    assert turn["result"]["stop_reason"] == ("final_answer" if can_send else "context_budget_exhausted")
    assert len(turn["result"]["history"]) == 2
    context = turn["result"]["context"]
    assert context["inherited_memory_ids"] == [version]
    first, last = context["input_budget"]
    assert first["retained_history_pairs"] == last["dropped_history_pairs"] == 1
    assert (last["estimated_input_tokens"] <= limit) == can_send
    if can_send:
        request = sent[1]
        question, assistant, first_tool, second_tool = request["messages"][-4:]
        assert question["content"] == "本轮问题"
        assert assistant["tool_calls"] == calls
        assert [first_tool["tool_call_id"], second_tool["tool_call_id"]] == ["first", "second"]
        assert all(json.loads(tool["content"])["text"] == "证" * 450 for tool in (first_tool, second_tool))
        assert last["estimated_input_tokens"] == estimate_input_tokens({
            key: request[key] for key in ("messages", "tools", "parallel_tool_calls")})


@pytest.mark.parametrize("limit, can_send", [(3200, True), (1250, False)])
def test_media_is_counted_after_expansion_without_counting_base64(tmp_path, limit, can_send):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("av")
    png = io.BytesIO()
    image.new("RGB", (16, 16), "green").save(png, format="PNG")
    uploads = [{"name": "fixture.png", "data": base64.b64encode(png.getvalue()).decode("ascii")}]
    payloads = []
    inspections = []

    def complete(payload):
        payloads.append(payload)
        return answer()

    with open_store(tmp_path / "media.db") as store:
        attachments = media.TurnMedia(store, tmp_path / "attachments", "s", "image", uploads, True)
        turn = run_turn(store, "s", "看附件", complete, turn_id="image", media=attachments,
                        input_token_limit=limit, inspect=lambda _, messages: inspections.append(messages))
        assert len(payloads) == int(can_send)
        assert len(media.listing(store, session="s", turn_id="image")) == 1

    context = turn["result"]["context"]
    check, = context["input_budget"]
    assert (check["estimated_input_tokens"] <= limit) == can_send
    assert bool(context["media"]) == can_send
    if can_send:
        payload, = payloads
        wire_image = payload["messages"][-1]["content"][-1]
        assert wire_image["image_url"]["url"].startswith("data:image/png;base64,")
        larger = deepcopy(payload)
        larger["messages"][-1]["content"][-1]["image_url"]["url"] += "A" * 50000
        assert estimate_input_tokens(larger) == check["estimated_input_tokens"]
        assert inspections[0][-1]["content"] == "看附件"


def test_extraction_is_gated_separately_after_answer_commit(tmp_path):
    payloads = []

    def complete(payload):
        payloads.append(payload)
        return answer()

    with open_store(tmp_path / "extraction.db") as store:
        turn = run_turn(store, "s", "我的研究方向是图检索。", complete, turn_id="one",
                        memory_candidates=True, input_token_limit=1320)
        event, = [e for e in store.turn_events("s", "one") if e["kind"] == "context_budget"]

    assert turn["status"] == "completed"
    assert len(payloads) == 1 and "response_format" not in payloads[0]
    assert turn["memory_extraction"]["status"] == "failed"
    assert "发送前停止" in turn["memory_extraction"]["error"]
    assert event["payload"]["phase"] == "extraction"
    assert event["payload"]["estimated_input_tokens"] > event["payload"]["input_token_limit"]
