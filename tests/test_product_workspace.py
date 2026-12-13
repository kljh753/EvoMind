import json
from uuid import uuid4

import pytest

from evomind.core.chat import run_turn
from evomind.context.builder import session_context
from evomind.llm.deepseek_transport import collect_stream
from evomind.memory.history import HistoryReader, change_access
from evomind.memory.center import set_mode
from evomind.core.models import ModelCancelled
from evomind.memory.policy import MemoryReader
from evomind.storage.projects import manage
from evomind.skills.library import change_skill, library, skill_tool
from evomind.storage.store import open_store
from evomind.web.generation import Generations
from evomind.web.workspace import session_change


def answer(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def say(store, session, text, callback=None, **options):
    return run_turn(
        store,
        session,
        text,
        callback or (lambda _: answer("已记录。")),
        turn_id=str(uuid4()),
        workspace=True,
        **options,
    )


def test_project_authorization_search_expansion_and_move(tmp_path):
    with open_store(tmp_path / "p.db") as store:
        set_mode(store, "review", "simple")
        projects = [
            manage(store, "admin", {"action": "create", "name": name})["id"] for name in ("一", "二")
        ]

        def member(title, project):
            return session_change(store, "admin", {"action": "create", "title": title, "project": project})[
                "session"
            ]

        a, other, target = (
            member("旧会话", projects[0]),
            member("其他项目", projects[1]),
            member("新会话", projects[0]),
        )
        ra = say(store, a, "共同词 SQLite 因为一人维护")["run_id"]
        rb = say(store, other, "共同词 SQLite 的另一理由")["run_id"]
        reader = lambda: HistoryReader(store, 4096, target)
        assert reader().search("SQLite")["items"] == []
        change_access(store, a, "grant")
        change_access(store, other, "grant")
        assert {r["session"] for r in reader().search("SQLite")["items"]} == {a}
        assert reader().neighbors(str(rb))["error"] == "source_unavailable"
        assert reader().page(other)["items"] == []
        assert reader().neighbors(str(ra))["items"]
        store.remember(other, "其他目标", "星图", "plan")
        assert not session_context(store, target, "其他目标", conversation=True).memory.facts
        set_mode(store, "review", "adaptive-exact")
        advanced = MemoryReader(store, target, 4096, exact=True)
        assert not advanced.search("其他目标")["items"] and not advanced.profile("recent")["items"]
        assert not advanced.history("其他目标")["items"]
        manage(store, other, {"action": "move", "id": projects[0]})
        assert reader().page(other)["items"] == []
        change_access(store, other, "grant")
        assert reader().page(other)["items"]
        change_access(store, a, "revoke")
        assert not reader().search("SQLite", session=a)["items"]
        manage(store, target, {"action": "dissolve", "id": projects[0]})
        assert reader().search("SQLite")["items"] == []


def test_skill_approval_versions_feedback_and_permission(tmp_path):
    with open_store(tmp_path / "s.db") as store:
        src = say(store, "a", "分析项目")["run_id"]
        change_skill(
            store,
            "a",
            dict(action="extract", source=src, name="检查步骤", terms="分析项目", steps="核对入口与结果"),
        )
        (row,) = library(store)
        args = {"id": row["id"], "version": 1}
        assert not skill_tool(store, "分析项目", {}, {})
        change_skill(store, "a", dict(**args, action="enable"))
        assert not skill_tool(store, "无关问题", {}, {})
        payloads = []

        def model(payload):
            payloads.append(payload)
            if len(payloads) == 1:
                call = {
                    "type": "function",
                    "id": "x",
                    "function": {"name": "read_skill", "arguments": json.dumps({"skill": str(row["id"])})},
                }
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {"role": "assistant", "tool_calls": [call]},
                        }
                    ]
                }
            return answer("已核对入口与结果。")

        use = say(store, "b", "分析项目", model)
        assert "核对入口与结果" in payloads[1]["messages"][-1]["content"]
        assert use["result"]["context"]["used_skill"] == {"id": row["id"], "version": 1}
        change_skill(store, "b", dict(**args, action="feedback", run=use["run_id"], note="补充失败检查"))
        revision = dict(**args, action="edit", name="检查步骤", terms="分析项目", steps="核对失败",
                        feedback_run=use["run_id"], feedback_note="补充失败检查")
        with pytest.raises(ValueError, match="找不到"):
            change_skill(store, "a", {**revision, "feedback_run": src})
        with pytest.raises(ValueError, match="反馈已更新"):
            change_skill(store, "a", {**revision, "feedback_note": "旧建议"})
        change_skill(store, "a", revision)
        change_skill(store, "b", dict(id=row["id"], version=2, action="feedback", run=use["run_id"], note="再次核对"))
        latest = library(store)[0]["versions"][0]
        assert (latest["feedback_run"], latest["feedback_note"]) == (use["run_id"], "补充失败检查")
        active = skill_tool(store, "分析项目", {}, {})["read_skill"].handler(str(row["id"]))
        assert active["version"] == 1 and active["steps"] == "核对入口与结果"
        with pytest.raises(ValueError):
            change_skill(store, "a", dict(**args, action="enable"))
        change_skill(store, "a", dict(id=row["id"], version=2, action="restore", target=1))
        (row,) = library(store)
        assert (
            row["version"] == 3
            and row["steps"] == "核对入口与结果"
            and row["uses"][0]["feedback"] == "再次核对"
        )
        change_skill(store, "a", dict(id=row["id"], version=3, action="delete"))
        assert not library(store)


def test_specific_skill_is_offered_before_newer_generic_matches(tmp_path):
    with open_store(tmp_path / "rank.db") as store:
        for i, term in enumerate(["恢复项目决定", "项目", "项目", "项目"]):
            source = say(store, "demo", f"示范 {i}")["run_id"]
            change_skill(store, "demo", dict(action="extract", source=source, name=f"方法 {i}", terms=term, steps="核对来源"))
            row = library(store)[0]
            change_skill(store, "demo", dict(action="enable", id=row["id"], version=1))
        offered = skill_tool(store, "帮我恢复项目决定", {}, {})["read_skill"]
        assert offered.choices == ("1", "4", "3")


def test_existing_v19_skill_versions_survive_upgrade(tmp_path):
    path = tmp_path / "old-skills.db"
    with open_store(path) as store:
        run = say(store, "old", "旧库示范")["run_id"]
        with store.write_transaction():
            store.db.execute("ALTER TABLE method_versions DROP COLUMN feedback_run")
            store.db.execute("ALTER TABLE method_versions DROP COLUMN feedback_note")
            store.db.execute("INSERT INTO methods VALUES (1,?,1,'enabled')", (run,))
            store.db.execute("ALTER TABLE method_versions DROP COLUMN metadata")
            store.db.execute("INSERT INTO method_versions VALUES (1,1,'核对','检查','先核对来源','[]')")
            store.db.execute("PRAGMA user_version=19")
    with open_store(path) as store:
        row = library(store)[0]
        assert row["source"] == run and row["state"] == "enabled"
        assert row["versions"][0]["feedback_run"] is None
        assert skill_tool(store, "检查", {}, {})["read_skill"].handler("1")["steps"] == "先核对来源"


def test_extract_search_then_read_authorized_session(tmp_path):
    def call(name, **args):
        request = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [request]}}]}

    with open_store(tmp_path / "extract.db") as store:
        set_mode(store, "review", "simple")
        for session in ("source", "other"):
            say(store, session, "只有一人维护" if session=="source" else "其他决定")
            change_access(store, session, "grant")
        def recover(target):
            replies = iter([call("search_history", query="一人维护"), call("read_session", session=target),
                            answer("已核对来源。")])
            return say(store, "recovery", "恢复项目决定", lambda _: next(replies))["run_id"]
        with pytest.raises(ValueError, match="后续证据"):
            change_skill(store, "recovery", dict(action="extract", source=recover("other")))
        change_skill(store, "recovery", dict(action="extract", source=recover("source")))
        row = library(store)[0]
        assert row["state"] == "candidate" and "分页读取" in row["steps"]
        assert "一人维护" not in row["steps"] and json.loads(row["tools"]) == ["search_history", "read_session"]
        change_skill(store, "recovery", dict(action="enable", id=row["id"], version=1))
        def request_pair(payload):
            messages = payload["messages"]
            if messages[-1]["role"] == "user":
                assert row["steps"] not in json.dumps(payload, ensure_ascii=False)
                response = call("read_skill", skill=str(row["id"]))
                pair = response["choices"][0]["message"]["tool_calls"]
                pair.extend(call("search_history", query="其他决定")["choices"][0]["message"]["tool_calls"])
                return response
            skill, search = messages[-2:]
            assert [skill["tool_call_id"], search["tool_call_id"]] == ["read_skill", "search_history"]
            assert json.loads(skill["content"])["steps"] == row["steps"]
            assert json.loads(search["content"])["items"][0]["session"] == "other"
            return answer("已按来源核对。")
        use = say(store, "new", "恢复项目决定", request_pair)
        assert use["result"]["stop_reason"] == "final_answer"
        assert use["result"]["context"]["used_skill"] == {"id": row["id"], "version": 1}
        change_skill(store, "recovery", dict(action="extract", source=recover("source"), name="手写方法",
                     terms="项目复核", steps="逐项摘录并核对页内证据。"))
        assert library(store)[0]["name"] == "手写方法"


def test_long_latest_exchange_with_roles_and_bounded_utf8(tmp_path):
    with open_store(tmp_path / "long.db") as store:
        say(store, "a", "项目开头" + "题" * 700, lambda _: answer("第一条" + "答" * 900 + "最后决定"))
        ctx = session_context(
            store, "a", "继续", conversation=True, history_bytes=400, keep_latest_excerpt=True
        )
        assert [r["role"] for r in ctx.dialogue] == ["user", "assistant"]
        assert ctx.dialogue[-1]["content"].endswith("最后决定")
        assert sum(len(r["content"].encode()) for r in ctx.dialogue) <= 400


def test_stream_tool_fragments_usage_and_cancellation():
    def chunk(delta, reason=None):
        return (
            "data:" + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]}) + "\n"
        ).encode()

    parts = [
        chunk({"content": "正在核对"}),
        chunk({"tool_calls": [{"index": 0, "id": "x", "function": {"name": "read", "arguments": "{"}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}, "tool_calls"),
        b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4}}',
        b"data: [DONE]",
    ]
    tokens = []
    reply = collect_stream(parts, tokens.append)
    assert tokens == ["正在核对"] and reply["usage"]["prompt_tokens"] == 9
    assert reply["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "read",
        "arguments": "{}",
    }
    jobs = Generations()
    with jobs.start("a", "turn") as job:
        assert jobs.progress("b", "turn", stop=True) == {"active": False}
        jobs.progress("a", "turn", stop=True)
        with pytest.raises(ModelCancelled, match="停止生成"):
            job.transport(lambda _: pytest.fail("已停止的回合不能花费额度"))({})


def test_generation_subscribers_receive_only_new_text_and_current_model_reply():
    jobs = Generations()
    with jobs.start("a", "turn") as job:
        feed = job.events()
        assert next(feed)["delta"] == ""
        job.token("临时说明")
        first = next(feed)
        assert first["delta"] == "临时说明"
        job.transport(lambda _: {"choices": [{"finish_reason": "tool_calls"}]})({})
        tool = next(feed)
        assert tool["delta"] == "" and tool["epoch"] != first["epoch"]
        job.token("新")
        assert next(feed)["delta"] == "新"
        job.token("答案🚀")
        assert next(feed)["delta"] == "答案🚀"
        jobs.progress("a", "turn", stop=True)
        with pytest.raises(ModelCancelled) as stopped:
            job.transport(lambda _: pytest.fail("停止后没有新请求"))({})
        assert stopped.value.partial_text == "新答案🚀"
    assert next(feed)["finished"]


def test_moved_conversation_does_not_replay_old_context_or_grant_itself(tmp_path):
    with open_store(tmp_path / "moved.db") as store:
        set_mode(store, "review", "simple")
        source = say(store, "origin", "sqlite project")
        derived = say(store, "origin", "继续")
        assert derived["result"]["context"]["depends_on_context"]
        pid = manage(store, "origin", {"action": "create", "name": "新空间"})["id"]
        manage(store, "origin", {"action": "move", "id": pid})
        query = HistoryReader(store, 4096, "origin")
        assert not query.search("sqlite")["items"]
        change_access(store, "origin", "grant")
        latest = query.page("origin")["items"]
        assert any(r["source"] == source["run_id"] and r["role"] == "user" for r in latest)
        assert not any(r["source"] == derived["run_id"] and r["role"] == "assistant" for r in latest)
        assert not any(r["user_text"] == "继续" for r in store.completed_turns("origin", 8))
