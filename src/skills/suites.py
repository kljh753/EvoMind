"""Independent skill tasks. Keep provenance in existing receipts, never in the model prompt."""

import hashlib
import json

from evomind.context.epochs import dump
from evomind.storage.values import normalized, text_field


GROUPS = ("retain", "repair", "transfer", "near_miss")
FIELDS = {"id", "task", "expected", "projects", "authors", "required_tools"}


def _key(value):
    text = normalized(value).rstrip(" 。.!！?？")
    return hashlib.sha256(text.encode("utf8")).hexdigest()[:32]


def _learning_keys(store, method):
    # Include rejected edits, merges, restorations and feedback even before a manual edit.
    rows = store.db.execute("""
        WITH RECURSIVE lineage(id) AS (
            SELECT ? UNION
            SELECT json_extract(p.value,'$.id') FROM lineage l
            JOIN method_versions v ON v.method=l.id, json_each(v.metadata,'$.parents') p
        ), sources(id) AS (
            SELECT source FROM methods WHERE id IN lineage UNION
            SELECT feedback_run FROM method_versions WHERE method IN lineage UNION
            SELECT run FROM method_feedback WHERE method IN lineage UNION
            SELECT s.value FROM method_versions v, json_each(v.metadata,'$.learning_sources') s
                WHERE v.method IN lineage
        ) SELECT id,subject FROM events WHERE id IN sources""", (method,))
    return {_key(value) for run, task in rows for value in (task, f"run:{run}")}


def check_split(store, scope, split, keys):
    # A final task (or its declared root) cannot have been seen in either split.
    # Ordinary validation can repeat for later edits, but cannot consume final tasks.
    if store.db.execute("""
        SELECT 1 FROM method_controls c JOIN skill_checks s ON s.method=c.method
        CROSS JOIN json_each(s.result,'$.exposure') k
        WHERE c.scope=? AND (?='test' OR json_extract(s.result,'$.split')='test')
        AND k.value IN (SELECT value FROM json_each(?)) LIMIT 1""",
        (scope, split, dump(keys))).fetchone():
        raise ValueError("最终测试与已使用任务或其衍生来源重合。")


def check_tasks(store, row, raw):
    if len(raw) > 65536:
        raise ValueError("验证集不能超过 64 KiB。")
    try:
        cases = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("验证集需要 JSON 数组或分组题集。") from None
    split = "content"
    if isinstance(cases, dict):
        if set(cases) != {"split", "cases"} or cases["split"] not in ("validation", "test"):
            raise ValueError("分组验证需要 split 为 validation 或 test。")
        split, cases = cases["split"], cases["cases"]
    if not isinstance(cases, list) or not 2 <= len(cases) <= 20:
        raise ValueError("独立任务集需要 2 至 20 个不同任务。")
    fields = FIELDS if split == "content" else FIELDS | {"group", "family", "derived_from"}
    training = _learning_keys(store, row["id"])
    ids, tasks, groups, exposure = set(), set(), set(), set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - fields:
            raise ValueError("验证题字段不合法。")
        key = text_field(case, "id", 80)
        task = text_field(case, "task", 2000)
        text_field(case, "expected", 1000)
        identity = _key(task)
        keys = {identity, _key(key)}
        if split != "content":
            group = text_field(case, "group", 20)
            if group not in GROUPS:
                raise ValueError("未知验证分组。")
            groups.add(group)
            keys.add(_key(text_field(case, "family", 100)))
            if "derived_from" in case:
                keys.add(_key(text_field(case, "derived_from", 100)))
            if keys & exposure:
                raise ValueError("同源任务不能重复计入独立题量。")
        if key in ids or identity in tasks or keys & training:
            raise ValueError("验证题不能重复或与生成、反馈来源相同。")
        ids.add(key)
        tasks.add(identity)
        exposure.update(keys)
        for k in ("projects", "authors"):
            values = case.get(k, {})
            if (not isinstance(values, dict) or len(values) > 40 or
                    any(not isinstance(v, str) or len(v) > 200 for v in values.values())):
                raise ValueError("合成索引格式不正确。")
        tools = case.get("required_tools", [])
        if not isinstance(tools, list) or any(t not in ("get_project", "get_paper") for t in tools):
            raise ValueError("验证仅允许题目自带的只读索引。")
    if split != "content" and groups != set(GROUPS):
        raise ValueError("需覆盖 retain、repair、transfer 和 near_miss 四组独立任务。")
    return cases, split, sorted(exposure)
