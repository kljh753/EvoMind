"""Answer attribution. A model declaration is weaker than proof of causal influence."""

import json
import re

from .center import memory_mode

INSTRUCTION = (
    "\n仅当回答实际引用长期记忆时，在正文末尾另起一行写 [[memory:12,34]]，"
    "数字换成本轮已确认记忆或记忆工具提供的当前版本 id。不要列未用条目、历史回合号或示例编号。"
)
FOOTER = re.compile(r"\[\[memory:([0-9 ,，\t]{1,400})\]\]")
MEMORY_TOOLS = frozenset(("memory_search", "memory_profile", "memory_history", "memory_quote"))


def delivered(payload, facts, reader):
    """IDs in direct evidence and paired messages, after fitting the request."""
    refs = {f["id"]: {"id": f["id"], "via": "context"} for f in facts}
    if not reader:
        return list(refs.values())
    authorized = {row["id"] for row in reader.sources}
    calls = {}
    for msg in payload["messages"]:
        if msg["role"] == "assistant":
            calls.update((c["id"], c["function"]["name"]) for c in msg.get("tool_calls", ()))
        elif msg["role"] == "tool" and calls.get(msg["tool_call_id"]) in MEMORY_TOOLS:
            call = msg["tool_call_id"]
            result = json.loads(msg["content"])
            if result.get("error"):
                continue
            for item in result.get("items", []):
                version = item.get("id")
                if type(version) is int and version in authorized:
                    refs.setdefault(version, {"id": version, "via": calls[call], "provider_id": call,
                                              "current": item.get("current", True)})
    return list(refs.values())


def split_citations(text, refs):
    """Use only a dedicated final line, never ordinary #numbers, quotes or Markdown examples."""
    body, sep, last = text.rstrip().rpartition("\n")
    footer = FOOTER.fullmatch(last.strip())
    if not sep or not body.strip() or not footer:
        return text, []
    if len(re.findall(r"(?m)^ {0,3}(?:\x60{3,}|~{3,})", body)) % 2:
        return text, []
    sent = {str(r["id"]) for r in refs if r.get("current", True)}
    ids = [int(part.strip()) for part in re.split("[,，]", footer[1]) if part.strip() in sent]
    return body.rstrip(), list(dict.fromkeys(ids))


def visible_memories(context, active):
    """Join against current authorization. Do not remap old IDs to replacement versions."""
    cited = context.get("cited_memory_ids", [])
    refs = context.get("memory_delivery", [])
    items = []
    for ref in refs:
        row = active.get(ref["id"])
        if not row or not ref.get("current", True):
            continue
        items.append(dict(id=row["id"], topic=row["subject"], value=row["value"], type=row["memory_type"],
                          condition=row["condition"], via=ref["via"], cited=row["id"] in cited))
    return sorted(items, key=lambda item: not item["cited"])


def available_versions(store, session):
    if memory_mode(store, None) == "off":
        return {}
    return {row["id"]: row for row in store.current(scope=session, agent_use=True, include_conditions=True)}


def answer_memories(store, session, turn):
    if turn["status"] != "completed":
        return []
    row = store.db.execute("SELECT answer_allowed FROM usable_turns WHERE run_id=? AND session=?",
                           (turn["run_id"], session)).fetchone()
    if not row or not row[0]:
        return []
    context = turn["result"].get("context", {})
    return visible_memories(context, available_versions(store, session))


def rate_memory(store, session, source, version, rating):
    """Record a vote only for a delivered, still authorized version. Never mutate the fact."""
    if (rating not in ("helpful","review","clear") or type(source) is not int or type(version) is not int
            or not 0 < source < 2**63 or not 0 < version < 2**63):
        raise ValueError("请选择有效的记忆反馈。")
    with store.write_transaction():
        row = store.db.execute("SELECT turn_id FROM turns WHERE session=? AND run_id=?", (session,source)).fetchone()
        if not row or not any(r["id"] == version for r in answer_memories(store, session, store.turn(session,row[0]))):
            raise ValueError("本轮记忆引用已不可用。")
        store.db.execute("""INSERT INTO memory_feedback VALUES (?,?,?,?)
            ON CONFLICT(source,version) DO UPDATE SET rating=excluded.rating,time=excluded.time""",
            (source,version,rating,store._timestamp()))


def usage_by_version(store, session):
    active = available_versions(store, session)
    counts = {}
    if not active:
        return counts
    rows = store.db.execute("""SELECT e.id,json_extract(e.trace,'$.context') AS context
        FROM usable_turns t JOIN events e ON e.id=t.run_id
        WHERE t.session=? AND t.answer_allowed AND json_extract(e.trace,'$.stop_reason')='final_answer'
          AND json_array_length(e.trace,'$.context.memory_delivery')>0""", (session,))
    votes = {(r[0],r[1]):r[2] for r in store.db.execute("""SELECT f.source,f.version,f.rating
        FROM memory_feedback f JOIN events e ON f.source=e.id WHERE e.session=?""", (session,))}
    for source, context in rows:
        for item in visible_memories(json.loads(context), active):
            current = counts.setdefault(item["id"], dict(delivered=0, cited=0, helpful=0, review=0))
            current["delivered"] += 1
            current["cited"] += int(item["cited"])
            rating = votes.get((source,item["id"]))
            if rating in ("helpful","review"):
                current[rating] += 1
    return counts
