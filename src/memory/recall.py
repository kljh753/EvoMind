"""Build a dated evidence window from current memory and separately granted history."""

import json
from collections import defaultdict
from contextlib import nullcontext

from .evidence import resolve_evidence
from .history import authorized_messages, ranked_messages
from .notes import SOURCE_AVAILABLE, note
from .policy import policy_state, search_current
from .timeline import asks_about_assistant, reading_hints


def _previous_keys(store, row, now, granted):
    """Follow at most the same six-version window as memory_history. Stop at corrections or gaps."""
    trace = json.loads(row["trace"] or "{}")
    for _ in range(5):
        previous = trace.get("previous")
        if not previous or trace.get("transition", {}).get("kind") != "changed":
            return
        prior = store.db.execute(f"""SELECT e.session,e.trace
            FROM events e JOIN memory_identity i ON e.id=i.version
            WHERE e.id=? AND i.scope=? AND e.subject=? AND i.condition=? AND i.enabled=1
              AND e.time<=? AND COALESCE(json_extract(e.trace,'$.valid_until')>?,1)
              AND {SOURCE_AVAILABLE}""", (previous, row["scope"], row["subject"], row["condition"], now, now)).fetchone()
        if not prior:
            return
        trace = json.loads(prior["trace"] or "{}")
        key = prior["session"], trace.get("value_turn"), "user"
        if key not in granted:
            return
        yield key


def recall(store, session, query, *, encoder, byte_limit=65536):
    """Read a consistent snapshot. Return both retrieval provenance and the actual reader input."""
    nested = store.db.in_transaction
    with (nullcontext() if nested else store.db):
        if not nested:
            store.db.execute("BEGIN")
        policy = policy_state(store)
        if not policy["enabled"] or policy["strategy"] != "combined":
            raise ValueError("双路检索需要启用 combined 记忆策略。")
        memories = search_current(store, query, scope=session, method="hybrid", encoder=encoder)
        now = store._timestamp()
        where, args = authorized_messages(store.db, session, until=now)
        rows = [dict(row) for row in store.db.execute(f"""SELECT * FROM history_messages WHERE {where}
            ORDER BY time DESC, source DESC, role DESC""", args)
                if row["text"].strip() and row["text"] != "\u2063"]
        hits = ranked_messages(query, rows, encoder, limit=80)
        candidates, predecessors = [], {}
        granted = {(r["session"], r["turn_id"], r["role"]) for r in rows}
        for row in memories:
            entry = note(row)
            evidence = entry["evidence"]
            if evidence and resolve_evidence(store, session, evidence) is None:
                continue
            candidates.append(dict(session=row["session"], time=row["time"], source=row["id"],
                                   turn_id=evidence["turn_id"] if evidence else None, role="memory",
                                   text=row["value"], kind=row["memory_type"]))
            for previous in _previous_keys(store, row, now, granted):
                predecessors[previous] = row["id"]
        return _pack(candidates, hits, rows, byte_limit, query=query, predecessors=predecessors)


def _pack(memories, hits, rows, byte_limit, *, query="", predecessors=None):
    """Reserve space for both speakers and the earlier side of a verified change."""
    by_session = defaultdict(list)
    positions = {}
    pairs = {}
    for row in reversed(rows):
        group = by_session[row["session"]]
        positions[row["source"], row["role"]] = len(group)
        pairs[row["session"], row["turn_id"], row["role"]] = row
        group.append(row)
    selected = {}
    remaining = byte_limit
    covered = set()
    predecessors = predecessors or {}

    def add(row, channel):
        nonlocal remaining
        if not row:
            return
        role = row["role"]
        key = row["session"], row["turn_id"], "user" if role == "memory" else role
        if key in covered and row["turn_id"] is not None:
            return
        text = row["text"]
        hints = reading_hints(text, row["time"]) if role != "assistant" else {}
        if role == "memory":
            hints.update(kind=row["kind"], version="current", group=row["source"])
        elif key in predecessors:
            hints.update(version="previous", group=predecessors[key])
        fields = [row["time"][:16], row["session"], role, text]
        if hints:
            fields.append(hints)
        line = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        cost = len(line.encode("utf-8")) + bool(selected)
        if cost > remaining:
            return
        remaining -= cost
        covered.add(key)
        ref = {k: row[k] for k in ("session", "turn_id", "role", "source")}
        ref.update(channel=channel, start=row.get("start", 0), end=row.get("end", len(text)))
        selected[row["source"], role] = (row["time"], line, ref)

    for row in memories:
        add(row, "memory")
    for key in predecessors:
        if (predecessors[key], "memory") in selected:
            add(pairs.get(key), "previous")

    # An assistant's reply can match a query while the actual fact is only in
    # the user message that prompted it. Look up that specific pair first.
    assistant_question = asks_about_assistant(query)
    priority = "assistant" if assistant_question else "user"
    primary = [hit for hit in hits if hit["role"] == priority][:16]
    direct = set()
    for hit in hits[:12] + primary + hits[12:24]:
        identity = hit["source"], hit["role"]
        if identity in direct:
            continue
        direct.add(identity)
        key = hit["session"], hit["turn_id"]
        original = pairs[(*key, hit["role"])]
        use_full = len(original["text"].encode("utf-8")) <= (3200 if assistant_question else 1600)
        add(original if use_full else hit, "history")
        if hit["role"] != priority:
            partner = pairs.get((*key, priority))
            if partner and len(partner["text"].encode("utf-8")) <= 3200:
                add(partner, "pair")
    for hit in hits[:16]:
        group = by_session[hit["session"]]
        pos = positions[hit["source"], hit["role"]]
        for index in (pos - 1, pos + 1, pos - 2, pos + 2):
            if 0 <= index < len(group):
                neighbor = group[index]
                if neighbor["role"] == priority and len(neighbor["text"].encode("utf-8")) <= 1600:
                    add(neighbor, "neighbor")
    for hit in hits[24:40]:
        if (hit["source"], hit["role"]) not in direct:
            add(hit, "history")
    ordered = sorted(selected.values(), key=lambda x: (x[0], x[2]["source"], x[2]["role"] == "assistant"))
    return {
        "context": "\n".join(item[1] for item in ordered),
        "included": [item[2] for item in ordered],
        "ranked_sessions": list(dict.fromkeys(row["session"] for row in hits)),
        "memory_hits": len(memories),
    }
