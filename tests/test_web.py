import json
import subprocess
import sys
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from uuid import uuid4

import pytest

from evomind.core.chat import run_turn
from evomind.core.models import ModelCancelled
from evomind.memory.center import search_hits, set_mode
from evomind.memory.history import change_access
from evomind.storage.store import open_store


@contextmanager
def web(base, *options):
    with subprocess.Popen([*base, "web", "--port", "0", *options], stdout=subprocess.PIPE,
                          encoding="utf8") as process:
        try:
            yield process.stdout.readline().strip().split()[-1].rstrip("/")
        finally:
            process.terminate()
            process.wait(timeout=10)


def post(url, path, data, *, origin=None):
    request = Request(url + path, json.dumps(data).encode(), headers={
        "Origin": origin or url, "Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def state(url, session="reading"):
    with urlopen(f"{url}/api/chat?session={session}", timeout=10) as response:
        return json.load(response)


def test_memory_center_across_web_restart(tmp_path):
    path = tmp_path / "memory.db"
    base = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path)]
    replay = tmp_path / "responses.json"
    def replies(*messages):
        replay.write_text(json.dumps([{"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": m if isinstance(m, str) else json.dumps(m, ensure_ascii=False)}}]}
            for m in messages]), encoding="utf8")
    def candidate(text, value):
        return {"candidates": [dict(type="fact", topic="长期目标", value=value, quote=text, decision="ADD")]}
    def center(url, session="a", **query):
        with urlopen(url + "/api/memory?" + urlencode(dict(session=session, **query))) as response:
            return json.load(response)
    def say(url, text, session="a"):
        return post(url, "/api/turn", dict(session=session, text=text, turn_id=str(uuid4())))
    goal = "我的长期目标是制作陶器"
    correction = "我改变了目标，接下来一年想学习木雕"
    replies("好\n@wm:Y", candidate(goal, "制作陶器"), "好\n@wm:N", "好\n@wm:M", candidate(correction, "学习木雕"))
    with web(base, "--replay", str(replay)) as url:
        assert "确认记忆" in urlopen(url + "/memory").read().decode()
        assert center(url)["mode"] == "auto" and center(url)["policy"]["strategy"] == "combined"
        with pytest.raises(HTTPError) as removed:
            post(url, "/api/memory/settings", dict(session="a", mode="off"))
        assert removed.value.code == 404
        assert "recent" not in center(url)
        say(url, goal)
        first = center(url)["memories"][0]
        assert first["value"] == "制作陶器" and not center(url)["pending"]
        say(url, "我今天临时想听爵士乐")
        assert center(url)["memories"] == [first] and not center(url)["pending"]
        say(url, correction)
        pending, = center(url)["pending"]
        assert pending["previous"] == first["value"] and pending["quote"] == correction
        assert not center(url, "b")["pending"]
        say(url, f"确认记住第{pending['id']}条")
        latest, = center(url)["memories"]
        assert latest["value"] == "学习木雕"
        history = center(url, topic="长期目标")
        record = center(url, version=latest["id"])
        assert record["quote"] == correction and record["topic"] == "长期目标"
        assert center(url, "b", version=latest["id"])["quote"] is None
        assert [r["quote"] for r in history] == [correction, goal]
        assert all(r["quote"] is None for r in center(url, "b", topic="长期目标"))
    replies("可以从木雕基础开始\n@wm:N", "本次没有读取记忆")
    with web(base, "--replay", str(replay)) as url:
        assert center(url)["mode"] == "auto"
        say(url, "按我的目标给点建议", "b")
        question, receipt = state(url, "b")["items"]
        assert question["cursor"] == receipt["cursor"]
        assert receipt["context"]["inspector"]["dialogue"] == []
        assert [m["id"] for m in receipt["context"]["memory_sources"]] == [latest["id"]]
        assert receipt["extraction"] is None and receipt["text"] == "可以从木雕基础开始"
        post(url, "/api/turn", dict(session="c", text="我的长期目标是什么", turn_id=str(uuid4()), session_only=True))
        receipt = state(url, "c")["items"][-1]
        assert receipt["extraction"] is None and receipt["context"]["memory_sources"] == []
        edit = dict(session="b", action="correct", topic="长期目标", version=latest["id"], value="学习版画")
        post(url, "/api/memory/change", edit)
        with pytest.raises(HTTPError) as exc:
            post(url, "/api/memory/change", dict(edit, action="forget"))
        assert exc.value.code == 400
        changed = center(url, "b", topic="长期目标")[0]
        assert changed["value"] == "学习版画" and changed["origin"] == "用户在记忆中心纠正"
        post(url, "/api/memory/change", dict(edit, version=changed["id"], action="forget"))
        assert not center(url)["memories"] and not center(url, topic="长期目标")
        with pytest.raises(HTTPError) as deleted:
            center(url, version=latest["id"])
        assert deleted.value.code == 404
        assert center(url)["usage"]["requests"] == 0


def test_personal_chat_web_journey_without_network_model(tmp_path):
    path = tmp_path / "web-general.db"
    base = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path)]
    def final(text):
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}
    def call(name, args):
        return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
            "type": "function", "id": str(uuid4()), "function": {"name": name, "arguments": json.dumps(args)}}]}}]}
    topics = ["下午好", "锁和信号量有什么区别？", "接着举个例子", "我最近对水彩感兴趣",
              "想在下季度学会调色", "换个话题，烘焙的水合度是什么？"]
    replay = tmp_path / "wire.json"
    replay.write_text(json.dumps([final("离线回放") for _ in topics] + [
        call("search_web", {"query":"天气"}), final("此回放无法联网查新")]), encoding="utf8")
    with web(base, "--replay", str(replay), "--history-bytes", "4096") as url:
        assert state(url)["profile"] == "general"
        for question in [*topics, "帮我查实时天气预报"]:
            key = str(uuid4())
            post(url, "/api/turn", dict(session="reading", turn_id=key, text=question))
            with open_store(path) as store:
                result = store.turn("reading", key)["result"]
                assert result["stop_reason"] == "final_answer"
                assert set(result["context"]["tools"]) == {"memory_search", "memory_profile", "memory_history", "memory_quote"}
                replies = [step["reply"]["result"] for step in result["history"]]
                if question in topics:
                    assert replies == []
                else:
                    assert replies[0]["error"] == "unknown_tool"
        assert state(url)["items"][-1]["text"] == "此回放无法联网查新"


def test_web_memory_organizer_and_model_tools(tmp_path):
    import time
    path = tmp_path / "adaptive.db"
    base = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path)]
    with open_store(path) as store:
        key = store.remember("a", "阅读方向", "园艺", "plan")
    replay = tmp_path / "replay.json"
    final = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "合成答复"}}]}
    retrieve = {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
        "type": "function", "id": "lookup", "function": {"name": "memory_profile",
                                                       "arguments": '{"scope":"recent"}'}}]}}]}
    replay.write_text(json.dumps([final, retrieve, final]), encoding="utf8")
    with web(base, "--replay", str(replay)) as url:
        for question in ["什么是珐琅？", "根据已有方向推荐练习。"]:
            post(url, "/api/turn", dict(session="b", turn_id=str(uuid4()), text=question))
        replies = [r for r in state(url, "b")["items"] if r["kind"] == "reply"]
        assert not replies[0]["calls"] and replies[0]["extraction"] is None
        assert [ref["id"] for ref in replies[1]["context"]["memory_sources"]] == [key]
        assert replies[1]["calls"][0]["tool"] == "memory_profile"
        deadline = time.monotonic() + 8
        while True:
            with urlopen(url + "/api/memory") as resp:
                policy = json.load(resp)["policy"]
            if not policy["pending"] or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        assert policy["versions"] == [key] and policy["built_at"]


def test_inspector_search_hits_match_returned_versions_after_cancel(tmp_path):
    path = tmp_path / "hits.sqlite"
    with open_store(path) as store:
        set_mode(store, "review", "adaptive")
        fact = store.remember("a", "阅读方向", "园艺", "fact")
        preference = store.remember("a", "阅读偏好", "短篇", "preference")
        calls = []

        def complete(_):
            calls.append(1)
            if len(calls) > 1:
                raise ModelCancelled("合成取消")
            return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
                "type": "function", "id": "lookup", "function": {"name": "memory_search", "arguments": '{"query":"阅读"}'}}]}}]}

        turn = run_turn(store, "a", "查找记录", complete, turn_id="hits", workspace=True)
        assert turn["result"]["stop_reason"] == "user_cancelled"
        receipt, = [e for e in store.turn_events("a", "hits") if e["kind"] == "tool_result"]
        returned = receipt["payload"]["result"]["items"]
        assert {item["id"] for item in returned} == {fact, preference}

    with web([sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path)]) as url:
        def inspect(session, include=True):
            query = urlencode({"session": session, **({"search_hits": 1} if include else {})})
            with urlopen(f"{url}/api/memory?{query}", timeout=10) as response:
                return json.load(response)

        assert "search_hits" not in inspect("a", include=False)
        assert inspect("other")["search_hits"] == []
        assert inspect("a")["search_hits"] == [
            dict(receipt_id=receipt["id"], time=receipt["time"], version=item["id"], topic=item["topic"])
            for item in returned]
        with open_store(path) as store:
            change_access(store, "a", "revoke")
        assert inspect("a")["search_hits"] == []


def test_inspector_skips_unconfirmed_tool_results(tmp_path):
    with open_store(tmp_path / "excluded.sqlite") as store:
        set_mode(store, "review", "adaptive")
        version = store.remember("a", "阅读方向", "园艺", "fact")
        store.begin_turn("a", "only-receipts", "合成回执测试")
        valid = dict(tool="memory_search", status="ok", call_id="lookup", received_id="lookup",
                     result={"items": [{"id": version}]})

        for patch in ({"tool": "memory_profile"}, {"status": "unknown"}, {"status": "error"},
                      {"received_id": "other"}, {"result": {"items": [], "omitted_for_budget": 1}},
                      {"result": {"items": {"id": version}}},
                      {"result": {"items": ["raw", {"id": str(version)}, {"id": 90000}]}}):
            store.append_turn_event("a", "only-receipts", "tool_result", valid | patch,
                                    access_revision=store.access_revision())
        store.append_turn_event("a", "only-receipts", "tool_result", valid)
        assert search_hits(store, "a") == []
        with store.write_transaction():
            store.access_event("block", "a", "only-receipts")
        store.append_turn_event("a", "only-receipts", "tool_result", valid, access_revision=store.access_revision())
        assert search_hits(store, "a") == []


def test_web_duplicate_turn_restart_and_retired_endpoints(tmp_path):
    path = tmp_path / "web.db"
    base = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(path), "--session", "reading"]
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps([{"choices": [{"finish_reason": "stop", "message":
        {"role": "assistant", "content": "一起核对索引。"}}]}]), encoding="utf8")
    with web(base, "--replay", str(replay)) as url:
        assert 'id="composer"' in urlopen(url).read().decode()
        turn = dict(session="reading", turn_id=str(uuid4()), text="一起读索引资料")
        post(url, "/api/turn", turn)
        post(url, "/api/turn", turn)
        assert [i["text"] for i in state(url)["items"]] == ["一起读索引资料", "一起核对索引。"]
    with web(base) as url:
        assert [i["text"] for i in state(url)["items"]] == ["一起读索引资料", "一起核对索引。"]
        for path in ("/tasks", "/api/tasks?session=reading"):
            with pytest.raises(HTTPError) as retired:
                urlopen(url + path, timeout=10)
            assert retired.value.code == 404
        for route in ("task", "worker", "feedback"):
            with pytest.raises(HTTPError) as retired:
                post(url, "/api/" + route, {"session": "reading"})
            assert retired.value.code == 404
        with urlopen(url + "/api/settings?session=reading", timeout=10) as response:
            assert "worker" not in json.load(response)
