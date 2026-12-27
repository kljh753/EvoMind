"""单用户工作区的 Web 记忆设置、来源展示与显式修订。"""

import json

from .review import reviews
from .policy import configure, policy_state, related_versions
from .evidence import resolve_evidence
from .notes import SOURCE_AVAILABLE, markdown_views, note, preference_deadline, scope_for
from evomind.storage.values import normalized


def memory_rows(store, *, latest=False, version=None, at=None):
    return store.db.execute(f"""SELECT e.*,i.scope,i.condition,i.enabled,p.name AS project,e.id=h.version AS is_head,
        ({SOURCE_AVAILABLE}) AS source_available,
        CASE WHEN NOT ({SOURCE_AVAILABLE}) THEN 'invalidated'
             WHEN EXISTS (SELECT 1 FROM events newer WHERE newer.kind='memory'
                 AND json_extract(newer.trace,'$.previous')=e.id
                 AND (json_extract(newer.trace,'$.manual')=1 OR json_extract(newer.trace,'$.correction')=1))
                THEN 'invalidated'
             WHEN e.id!=h.version THEN 'superseded'
             WHEN json_extract(e.trace,'$.valid_until')<=? THEN 'expired'
             WHEN i.enabled=0 THEN 'disabled' ELSE 'active' END AS status
        FROM events e JOIN memory_identity i ON i.version=e.id
        JOIN (SELECT i.scope,e.subject,i.condition,MAX(e.id) AS version
              FROM events e JOIN memory_identity i ON i.version=e.id GROUP BY i.scope,e.subject,i.condition) h
        ON h.scope=i.scope AND h.subject=e.subject AND h.condition=i.condition
        LEFT JOIN projects p ON 'project:'||p.id=i.scope
        WHERE (?=0 OR e.id=h.version) AND (? IS NULL OR e.id=?) ORDER BY e.id DESC""",
        (at or store._timestamp(), int(latest), version, version))


def memory_mode(store, default):
    row = store.db.execute("SELECT mode FROM web_memory_settings WHERE id=1").fetchone()
    return row["mode"] if row else default


def _configure_memory(store, mode, strategy):
    configure(store, mode, strategy)
    store.db.execute("""INSERT INTO web_memory_settings VALUES (1,?)
        ON CONFLICT(id) DO UPDATE SET mode=excluded.mode""", (mode,))


def set_mode(store, mode, strategy=None):
    """用于历史回放、权限变更测试及离线策略对照。"""
    if mode not in ("off", "review", "auto"):
        raise ValueError("请选择有效的记忆模式。")
    with store.write_transaction():
        previous = policy_state(store)["strategy"]
        strategy = strategy or previous
        if mode != memory_mode(store, None):
            store.access_event(mode)
        if strategy != previous:
            store.access_event("strategy", detail=strategy)
        _configure_memory(store, mode, strategy)


def initialize_memory(store):
    """Web 和 CLI 共用固定策略。旧库显式关闭过的资料保留本地，需逐项恢复。"""
    with store.write_transaction():
        mode = memory_mode(store, None)
        if mode == "auto" and policy_state(store)["strategy"] == "combined":
            return
        if mode == "off":
            store.db.execute("UPDATE memory_identity SET enabled=0 WHERE enabled=1")
            store.access_event("memory_state", detail="legacy_off")
            # 暂停既有授权，既不删除原文，也不把旧授权范围扩展到新回合。
            from .history import pause_grants
            pause_grants(store)
        # 升级读取方式不会撤权。错误地记录 strategy 会使历史工具回执和任务检查点失效。
        store.access_event("auto", detail="combined")
        _configure_memory(store, "auto", "combined")


def version_history(store, topic, session):
    scope = scope_for(store, session)
    return [version_record(store, row, session, historical=True) for row in memory_rows(store)
            if row["subject"] == normalized(topic) and row["scope"] == scope and row["source_available"]]


def version_record(store, row, session, *, historical=False):
    trace = json.loads(row["trace"] or "{}")
    data = note(row, status=row["status"])
    ref = data.pop("evidence")
    allowed = row["source_available"] and (row["status"] in ("active", "disabled", "expired") or historical)
    source = resolve_evidence(store, session, ref, historical=historical) if ref and allowed else None
    if not row["source_available"] or (row["status"] in ("invalidated", "superseded") and not historical):
        data["value"] = None
    origin = "聊天原话" if ref else ("用户在记忆中心纠正" if trace.get("manual") else "显式写入")
    if trace.get("renewed_by"):
        origin = "用户在记忆中心续期"
    return dict(**data, evidence=source, project=row["project"], source=source["run_id"] if source else None,
                quote=source["text"] if source else None, turn=source["turn_id"] if source else None,
                origin=origin)


def memory_timeline(store, row, session):
    if row["scope"] != scope_for(store, session):
        return []
    identity = (row["scope"], row["subject"], row["condition"])
    now = store._timestamp()
    versions = [item for item in memory_rows(store, at=now)
                if (item["scope"], item["subject"], item["condition"]) == identity]
    entries = []
    newer_time = None
    for item in versions:
        trace = json.loads(item["trace"] or "{}")
        transition = trace.get("transition", {})
        record = version_record(store, item, session, historical=True)
        evidence = record["evidence"]
        reason = transition.get("reason")
        deadline = record["valid_until"]
        expired = deadline is not None and deadline <= now and (newer_time is None or deadline <= newer_time)
        status = "expired" if expired and item["status"] == "superseded" else item["status"]
        entries.append(dict(kind=transition.get("kind", "legacy"), version=item["id"],
                            previous=trace.get("previous"), time=item["time"], status=status,
                            valid_until=deadline,
                            value=record["value"] if evidence or not trace.get("value_turn") else None,
                            reason=reason if evidence and reason and reason in evidence["text"] else None,
                            evidence=evidence))
        if expired:
            entries.append(dict(kind="expired", version=item["id"], previous=None, time=deadline,
                                status="expired", value=None, reason=None, evidence=None))
        newer_time = item["time"]
    ids = json.dumps([item["id"] for item in versions])
    for item in store.db.execute("""SELECT t.session,t.turn_id,t.started_at,exception.value
        FROM turns t, json_each(t.memory_extraction,'$.exceptions') exception
        WHERE json_extract(exception.value,'$.version') IN (SELECT value FROM json_each(?))""", (ids,)):
        ref = json.loads(item["value"])
        evidence = resolve_evidence(store, session, {"kind": "user", "session": item["session"],
            "turn_id": item["turn_id"], "start": ref["start"], "end": ref["end"]}, historical=True)
        entries.append(dict(kind="temporary", version=None, previous=ref["version"], time=item["started_at"],
                            status=None, value=None, reason=None, evidence=evidence))
    return sorted(entries, key=lambda item: (item["time"], item["version"] or item["previous"]))


def overview(store, default, session):
    scope = scope_for(store, session)
    pending = []
    for row in reviews(store, session, pending=True):
        pending.append(dict(id=row["id"], session=session, previous=row["previous_value"], **row["candidate"]))
    memories = []
    counts = {kind: 0 for kind in ("fact", "preference", "experience", "plan", "active", "disabled",
                                  "expired", "invalidated", "pending", "superseded")}
    for row in memory_rows(store):
        status = row["status"]
        counts[status] += 1
        if status == "active":
            counts[row["memory_type"]] += 1
        if row["is_head"]:
            item = note(row, status=status)
            item.pop("evidence")
            if status == "invalidated":
                item["value"] = None
            renewable = status == "expired" and row["scope"] == scope and bool(row["enabled"])
            memories.append(dict(**item, project=row["project"], renewable=renewable))
    counts["pending"] = len(pending)
    usage = extraction_usage(store)
    history_count = store.db.execute("SELECT COUNT(*) FROM turns WHERE run_id IS NOT NULL").fetchone()[0]
    return dict(session=session, history_count=history_count, mode=memory_mode(store, default), policy=policy_state(store), related=related_versions(store),
                memories=memories, pending=pending, counts=counts, scope=scope,
                views=markdown_views(store, session), usage=usage)


def search_hits(store, session):
    """Project only version IDs actually returned by authorized memory_search receipts."""
    rows = store.db.execute(f"""SELECT r.id AS receipt_id, r.time, e.id AS version, e.subject AS topic
        FROM turn_events r JOIN json_each(r.payload,'$.result.items') item
        JOIN events e ON e.id=json_extract(r.payload,item.fullkey || '.id') AND e.kind='memory'
        JOIN memory_identity i ON i.version=e.id
        WHERE r.session=? AND i.scope=? AND r.kind='tool_result' AND r.access_revision=?
          AND json_extract(r.payload,'$.tool')='memory_search' AND json_extract(r.payload,'$.status')='ok'
          AND json_type(r.payload,'$.call_id')='text'
          AND json_extract(r.payload,'$.call_id')=json_extract(r.payload,'$.received_id')
          AND json_type(r.payload,'$.result.items')='array'
          AND json_type(r.payload,item.fullkey || '.id')='integer'
          AND {SOURCE_AVAILABLE}
          AND NOT EXISTS (SELECT 1 FROM memory_access_log l
                          WHERE l.action='block' AND l.session=r.session AND l.turn_id=r.turn_id)
        ORDER BY r.id DESC, item.key LIMIT 30""", (session, scope_for(store, session), store.access_revision()))
    return [dict(row) for row in rows]


def extraction_usage(store):
    if not store.db.execute("SELECT 1 FROM sqlite_master WHERE name='model_requests' AND type='table'").fetchone():
        return dict(requests=0, input_tokens=0, output_tokens=0, estimated_nusd=0, unresolved=0)
    return dict(store.db.execute("""SELECT COUNT(*) AS requests, COALESCE(SUM(prompt_tokens),0) AS input_tokens,
        COALESCE(SUM(completion_tokens),0) AS output_tokens, COALESCE(SUM(estimated_nusd),0) AS estimated_nusd,
        COUNT(CASE WHEN status!='settled' THEN 1 END) AS unresolved FROM model_requests WHERE phase IN ('extraction','web_extraction')""").fetchone())


def change_memory(store, session, body):
    topic, expected, action = body.get("topic"), body.get("version"), body.get("action")
    if (not isinstance(topic, str) or type(expected) is not int or not 0 < expected < 2**63
            or action not in ("correct", "forget", "disable", "restore", "renew")):
        raise ValueError("记忆操作需要主题和当前版本。")
    with store.write_transaction():
        selected = next(memory_rows(store, latest=True, version=expected), None)
        if not selected or selected["subject"] != normalized(topic):
            raise ValueError("该记忆已经改变，请刷新并核对最新版本。")
        if action == "forget":
            store.forget(topic, scope=selected["scope"], condition=selected["condition"])
            return
        trace = json.loads(selected["trace"] or "{}")
        if action == "renew":
            if selected["scope"] != scope_for(store, session):
                raise ValueError("请在偏好所属作用域内续期。")
            if selected["status"] != "expired" or not selected["enabled"]:
                raise ValueError("只能续期仍有可用来源的已到期偏好。")
            deadline = preference_deadline(selected["memory_type"], body.get("valid_until"))
            if deadline is None or deadline <= store._timestamp():
                raise ValueError("续期需要新的未来截止时间。")
            source = {key: trace[key] for key in ("source_turn", "decision_turn", "value_turn", "start", "end") if key in trace}
            source["renewed_by"] = session
            store._append(selected["session"], "memory", selected["subject"], selected["value"],
                          selected["memory_type"], trace=json.dumps(source), memory_scope=selected["scope"],
                          condition=selected["condition"], valid_until=deadline)
            return
        deadline = trace.get("valid_until")
        if deadline is not None and deadline <= store._timestamp():
            raise ValueError("偏好已到期。请为新的阶段明确保存偏好。")
        if action in ("disable", "restore"):
            if selected["status"] == "invalidated":
                raise ValueError("来源已失效，请重新确认有效证据。")
            enabled = int(action == "restore")
            if enabled != selected["enabled"]:
                store.db.execute("UPDATE memory_identity SET enabled=? WHERE version=?", (enabled, expected))
                store.db.execute("UPDATE memory_policy SET dirty=1,profile='[]' WHERE enabled=1")
                store.access_event("memory_state", session, detail=str(expected))
            return
        value = body.get("value")
        if not isinstance(value, str) or not value.strip() or len(value) > 4000:
            raise ValueError("请输入 1 到 4000 个字符的纠正内容。")
        if value.strip() != selected["value"] or selected["status"] == "invalidated":
            store._append(session, "memory", selected["subject"], value.strip(), selected["memory_type"],
                          trace=json.dumps({"manual": True, "previous": expected}),
                          memory_scope=selected["scope"], condition=selected["condition"], valid_until=deadline)
