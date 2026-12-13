import json

from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.formation import eligible_for_extraction
from evomind.memory.policy import MemoryReader, consolidate, policy_state, related_versions
from evomind.storage.store import open_store


def test_exact_mode_retrieves_current_version_and_respects_off(tmp_path):
    with open_store(tmp_path / "exact.db") as store:
        set_mode(store, "review", "adaptive-exact")
        a = store.remember("a", "课程目标", "读两章", "plan")
        store.remember("b", "课程要求", "交读书笔记", "fact")
        reader = MemoryReader(store, "b", 1024, exact=True)
        assert [v["id"] for v in reader.search("课程目标")["items"]] == [a]
        newest = store.remember("a", "课程目标", "改读一章", "plan")
        assert [v["id"] for v in reader.search("课程目标")["items"]] == [newest]
        set_mode(store, "off")
        assert reader.registry()["memory_search"].handler(query="课程目标")["error"] == "memory_disabled"


def test_projection_invalidation_restart_and_revoke(tmp_path):
    path = tmp_path / "db"
    with open_store(path) as store:
        set_mode(store, "review", "adaptive")
        for i in range(3):
            store.remember("a", f"计划{i}", f"计划内容{i}", "plan")
        before = store.remember("b", "作息", "早睡", "preference")
        assert consolidate(store) and not consolidate(store)
        assert len(policy_state(store)["versions"]) == 3
        newest = store.remember("c", "作息", "午睡", "preference")
        assert policy_state(store)["pending"] and not policy_state(store)["versions"]
    with open_store(path) as store:
        reader = MemoryReader(store, "c", 900)
        tools = reader.registry()
        hits = tools["memory_profile"].handler(scope="recent")["items"]
        assert newest in [r["id"] for r in hits] and before not in [r["id"] for r in hits]
        assert consolidate(store)
        versions = tools["memory_history"].handler(topic="作息")["items"]
        assert [(r["value"], r["current"]) for r in versions] == [("午睡", True), ("早睡", False)]
        tiny = MemoryReader(store, "c", 1).registry()["memory_search"].handler(query="作息")
        assert tiny == {"items": [], "omitted_for_budget": 1}
        store.forget("作息")
        assert not tools["memory_search"].handler(query="午睡")["items"]
        assert consolidate(store) and newest not in policy_state(store)["versions"]
        set_mode(store, "off", "adaptive")
        assert tools["memory_history"].handler(topic="计划2")["error"] == "memory_disabled"
        assert not consolidate(store)


def test_extraction_filter_matches_grounding_and_revocation(tmp_path):
    assert not eligible_for_extraction("他说：“我喜欢海边。”")
    assert not eligible_for_extraction("How do tides work?")
    assert eligible_for_extraction("My preference is tea.") and eligible_for_extraction("我以后想学木工。")
    path = tmp_path / "db"
    with open_store(path) as store:
        set_mode(store, "auto", "adaptive")
        def complete(payload):
            text = "收到"
            if "response_format" in payload:
                with open_store(path) as other:
                    set_mode(other, "off")
                text = '{"candidates":[{"type":"plan","topic":"长期目标","value":"编曲","quote":"我的长期目标是编曲"}]}'
            return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}
        result = run_turn(store, "a", "我的长期目标是编曲", complete, turn_id="1",
                          memory_candidates=True, auto_memory=True, link_topics=True, adaptive=True)
        assert result["memory_extraction"]["status"] == "failed" and not store.current()
        assert not store.db.execute("SELECT 1 FROM memory_reviews").fetchone()


def test_organizer_recovers_pending_links_and_hides_stale_suggestions(tmp_path):
    path = tmp_path / "links.db"
    with open_store(path) as store:
        set_mode(store, "review", "adaptive")
        first = store.remember("spring", "复习习惯", "先做练习", "preference")
        other = store.remember("summer", "学习方式", "先做练习", "preference")
        store.remember("summer", "明日安排", "先做练习", "plan")
    with open_store(path) as store:
        assert consolidate(store)
        assert related_versions(store) == [[first, other]]
        store.remember("winter", "学习方式", "先复盘", "preference")
        assert not related_versions(store) and policy_state(store)["pending"]
    with open_store(path) as store:
        assert consolidate(store)
        assert not related_versions(store) and not policy_state(store)["pending"]
        assert len(store.versions("学习方式")) == 2


def test_quote_tool_reads_only_confirmed_excerpt_in_origin_session(tmp_path):
    with open_store(tmp_path / "q") as store:
        set_mode(store, "review", "adaptive")
        quote = "我习惯晨跑。"
        text = "旁注保密。" + quote
        candidate = dict(type="preference", topic="运动", value="晨跑", quote=quote)
        replies = iter(["收到", json.dumps({"candidates": [candidate]})])
        run_turn(store, "origin", text, lambda _: {"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": next(replies)}}]}, turn_id="form", memory_candidates=True)
        run_turn(store, "origin", "确认记住", None, turn_id="accept")
        version = store.current()[0]["id"]
        def read(session):
            return MemoryReader(store, session, 1024).registry()["memory_quote"].handler(version=str(version))
        assert read("origin")["items"] == [dict(id=version, quote=quote)]
        assert read("another")["error"] == "source_unavailable"
        store.forget("运动")
        assert read("origin")["error"] == "source_unavailable"
