"""把本人对候选的决定与记忆版本放入同一事务。"""

import json
import re

from evomind.core.models import FinalAnswer
from evomind.core.runtime import run
from evomind.storage.values import normalized
from .notes import SOURCE_AVAILABLE, head, scope_for


def review_instruction(text):
    message = text.strip().rstrip("。！!")
    match = re.fullmatch(r"(确认记住|不用记|不要记住)(?:这条|第([0-9]{1,18})条)?", message)
    if match:
        return ("confirm" if match[1] == "确认记住" else "reject", int(match[2]) if match[2] else None, None)
    match = re.fullmatch(r"把(?:这条|第([0-9]{1,18})条)改(?:为|成)[：:]?\s*(.+)", message, re.S)
    if match and match[2].strip():
        return "correct", int(match[1]) if match[1] else None, match[2].strip()
    if message in ("查看待确认记忆", "有哪些待确认的记忆"):
        return "list", None, None
    return None


def reviews(store, session, *, source_turn=None, pending=False):
    conditions, params = ["r.session=?"], [session]
    if source_turn is not None:
        conditions.append("r.source_turn=?")
        params.append(source_turn)
    if pending:
        conditions.append("r.status='pending'")
        conditions.append("""NOT EXISTS (SELECT 1 FROM memory_access_log l
            WHERE l.session=r.session AND ((l.action='block' AND l.turn_id=r.source_turn)
            OR (l.action='revoke' AND l.time>=t.started_at)))""")
    rows = store.db.execute(f"""SELECT r.*, t.user_text, json_extract(t.memory_extraction,'$.scope') AS candidate_scope,
        json_extract(t.memory_extraction,
        '$.candidates[' || r.ordinal || ']') AS candidate, e.value AS previous_value
        FROM memory_reviews r JOIN turns t ON t.session=r.session AND t.turn_id=r.source_turn
        LEFT JOIN events e ON e.id=r.base_version AND ({SOURCE_AVAILABLE})
        WHERE {' AND '.join(conditions)} ORDER BY r.id""", params)
    return [{**row, "candidate": json.loads(row["candidate"])} for row in rows]


def describe(rows):
    lines = []
    for row in rows:
        item = row["candidate"]
        previous = f"；候选产生时的版本「{row['previous_value']}」" if row["base_version"] is not None else ""
        lines.append(f"第{row['id']}条 {item['topic']} = {item['value']}（原话「{item['quote']}」{previous}）")
    return "\n".join(lines + ["可回复「确认记住第N条」「不用记第N条」或「把第N条改为…」。"])


def _apply(store, row, action, decision_turn, replacement=None):
    item = row["candidate"]
    memory_id = None
    status = "rejected"
    answer = f"已拒绝第{row['id']}条候选。"
    if action != "reject":
        scope = row["candidate_scope"] or scope_for(store, row["session"])
        condition = normalized(item.get("condition", ""))
        current = head(store, scope, row["topic"], condition)
        latest = dict(current) if current else {}
        deadline = item.get("valid_until")
        if deadline is not None and deadline <= store._timestamp():
            status = "obsolete"
            answer = "该阶段性偏好已到期，请重新说明有效期。"
        elif (scope != scope_for(store, row["session"]) or latest.get("id") != row["base_version"]
              or (latest and not latest["enabled"])):
            status = "obsolete"
            answer = "该主题的版本在候选产生后已改变。请重新说明现在要记住的内容。"
        else:
            status = {"correct": "corrected", "confirm": "confirmed", "auto": "automatic"}[action]
            value = replacement if action == "correct" else item["value"]
            source = {"source_turn": row["source_turn"], "decision_turn": decision_turn, "review_id": row["id"],
                      "value_turn": decision_turn if action == "correct" else row["source_turn"],
                      "correction": action == "correct" or item.get("transition") == "correction"
                      or (item.get("transition") is None and item.get("decision") == "UPDATE")}
            if action == "correct":
                user_text = store.turn(row["session"], decision_turn)["user_text"]
                start = user_text.rindex(value)
                source.update(start=start, end=start + len(value))
            else:
                source.update(start=item["start"], end=item["end"])
                if item.get("reason"):
                    source["reason"] = item["reason"]
            if ((latest.get("value"), latest.get("memory_type"), json.loads(latest.get("trace") or "{}").get("valid_until"))
                    == (value, item["type"], deadline) and any(
                row["id"] == latest["id"] for row in store.current(
                    subjects=(row["topic"],), scope=row["session"], agent_use=True, include_conditions=True)
            )):
                memory_id = latest["id"]
            else:
                memory_id = store._append(row["session"], "memory", row["topic"], value, item["type"],
                                          trace=json.dumps(source, ensure_ascii=False),
                                          memory_scope=scope, condition=condition, valid_until=deadline)
            answer = f"已记住「{row['topic']} = {value}」（版本 #{memory_id}）。"
    store.db.execute("UPDATE memory_reviews SET status=?, decision_turn=?, memory_id=? WHERE id=? AND status='pending'",
                     (status, decision_turn, memory_id, row["id"]))
    return answer


def apply_automatic(store, session, turn_id, *, semantic=False):
    """新协议按独立证据处理。旧回放保持原始的单条策略。"""
    rows = reviews(store, session, source_turn=turn_id, pending=True)
    if semantic:
        for row in rows:
            item = row["candidate"]
            expected = "ADD" if row["base_version"] is None else "UPDATE"
            if item.get("decision") != expected or item["type"] == "plan":
                continue
            if expected == "UPDATE" and (not row["previous_value"] or item.get("transition") not in ("change", "correction")):
                continue
            if expected == "ADD" and item.get("transition"):
                continue
            # 不让数组顺序决定同一主题的胜者，重叠证据也不能视为独立陈述。
            def conflicts(other):
                peer = other["candidate"]
                return ((row["topic"] == other["topic"] and
                         normalized(item.get("condition", "")) == normalized(peer.get("condition", "")))
                        or max(item["start"], peer["start"]) < min(item["end"], peer["end"]))
            if not any(conflicts(other) for other in rows if other is not row):
                _apply(store, row, "auto", turn_id)
        return
    if len(rows) != 1:
        return
    row = rows[0]
    item = row["candidate"]
    text = row["user_text"].strip().removesuffix("。")
    if item.get("decision"):
        expected = "ADD" if row["base_version"] is None else "UPDATE"
        if (item["decision"] == expected and item["type"] != "plan"
                and row["user_text"].strip() == item["quote"].strip()):
            _apply(store, row, "auto", turn_id)
        return
    # 自动策略使用通用的第一人称字段。自由主题与复杂句仍可由模型提出，交给用户核对。
    fields = {"目标": "plan", "长期目标": "plan", "研究方向": "plan", "计划": "plan",
              "偏好": "preference", "阅读偏好": "preference", "写作偏好": "preference"}
    if (fields.get(item["topic"]) == item["type"] and row["base_version"] is None
            and row["user_text"].strip() == item["quote"].strip()
            and text == f"我的{item['topic']}是{item['value']}"
            and not re.search(r"[\n。！？?!；;，,：“”「」]|也许|可能|假如|如果|暂时|或许|吗$", text)):
        _apply(store, row, "auto", turn_id)


def resolve_review(store, session, turn_id, text, instruction):
    action, requested, replacement = instruction
    with store.db:
        store.db.execute("BEGIN IMMEDIATE")
        pending = reviews(store, session, pending=True)
        choices = pending if requested is None else [r for r in pending if r["id"] == requested]
        if not choices:
            answer = "本会话没有匹配的待确认记忆。"
        elif action == "list" or len(choices) != 1:
            answer = describe(choices)
        else:
            answer = _apply(store, choices[0], action, turn_id, replacement)
        result = run(text, lambda *_: FinalAnswer(answer), max_tool_calls=0)
        store.record_turn_result(session, turn_id, result)
