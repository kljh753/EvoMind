"""将用户确认的记忆作为有来源的数据，在指定字节预算内组装。"""

import json
import re
from contextlib import nullcontext
from dataclasses import dataclass

from .paraphrase import question_field
from evomind.storage.store import Store
from evomind.storage.values import normalized
from evomind.memory.formation import TURN_ONLY


@dataclass(frozen=True)
class MemoryContext:
    facts: tuple[dict, ...]
    evidence: str
    omitted: int
    matched_by: str = "topic"
    ambiguous_topics: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return len(self.evidence.encode("utf-8"))

    def answer(self) -> str:
        if not self.facts:
            if self.ambiguous_topics:
                return "请指定要查询的主题：" + "、".join(self.ambiguous_topics) + "。"
            if self.omitted:
                return "相关证据超出当前上下文预算，无法回答。"
            return "证据不足。"
        answer = "；".join(f"{f['topic']}：{f['value']}（来源 {f['session']} #{f['id']}）" for f in self.facts)
        return answer + (f"；另有 {self.omitted} 条相关证据超出预算。" if self.omitted else "")


def _topic_pattern(topic: str) -> str:
    # SQL 先筛选字面命中，再防止短英文主题落在另一个英文单词中。
    left = r"(?<![a-z0-9_])" if topic[0].isascii() and topic[0].isalnum() else ""
    right = r"(?![a-z0-9_])" if topic[-1].isascii() and topic[-1].isalnum() else ""
    return left + re.escape(topic) + right


# 明确的否定/排除问法需要相应证据。规则只覆盖列出的表达。
_NEGATIVE = re.compile(r"排除|拒绝|否决|不喜欢|不接受|不使用|不再使用|不用|禁用|排斥|不考虑|不是|"
                       r"\b(?:reject(?:ed)?|exclude(?:d)?|dislike(?:d)?|avoid(?:ed)?)\b")


def _qualified_topics(query: str, topics: list[str]) -> set[str]:
    """优先保留包含完整长主题的位置，再检查各分句中的否定词。"""
    spans = []
    for topic in sorted(topics, key=len, reverse=True):
        for match in re.finditer(_topic_pattern(topic), query):
            start, end = match.span()
            if not any(a <= start and end <= b for a, b, _ in spans):
                spans.append((start, end, topic))
    # 屏蔽主题内的标点和否定词，例如“排除名单”和“配色，印刷版”。
    outside = list(query)
    for start, end, _ in spans:
        outside[start:end] = " " * (end - start)
    outside = "".join(outside)
    selected = set()
    left = 0
    for boundary in re.finditer(r"[,;。!?\n]|\.(?=\s|$)|\Z", outside):
        if not _NEGATIVE.search(outside, left, boundary.start()):
            selected.update(topic for start, _, topic in spans if left <= start < boundary.start())
        left = boundary.end()
    return selected


def build_context(store: Store, session: str, query: str, *, mode: str = "memory",
                  window: int = 4, budget: int = 1024, at: str | None = None,
                  selector: str = "paraphrase", include_background: bool = False, agent_use: bool = False) -> MemoryContext:
    if budget < 0 or window < 0:
        raise ValueError("窗口与证据预算不能为负数")
    if selector not in ("literal", "qualified", "paraphrase"):
        raise ValueError(f"未知主题选择规则：{selector}")
    if selector != "literal":
        query = "\n".join(normalized(line) for line in query.splitlines())
    else:
        query = normalized(query)
    field = question_field(query) if selector == "paraphrase" else None
    question_key = query.rstrip("?。").strip()
    if mode == "window":
        # history 按写入顺序排列，同一主题保留窗口内最后一次声明。
        rows = {r["subject"]: r for r in store.history(session, window, at=at) if r["kind"] == "memory"}.values()
    elif mode == "memory":
        if field:
            rows = store.current(at, agent_use=agent_use, scope=session, subjects=(*field.topics, query, question_key))
        else:
            rows = store.current(at, agent_use=agent_use, scope=session, matching_query=query)
    else:
        raise ValueError(f"未知上下文模式：{mode}")
    matched_by = "topic"
    ambiguous = ()
    exact = [r for r in rows if r["subject"] in (query, question_key)] if field else []
    if exact:
        matches = [max(exact, key=lambda r: len(r["subject"]))]
    elif field:
        matched_by = "paraphrase"
        matches = [r for r in rows if r["subject"] in field.topics and r["memory_type"] == field.kind]
        if len(matches) > 1:
            ambiguous = tuple(sorted(r["subject"] for r in matches))
            matches = []
    else:
        matches = [r for r in rows if re.search(_topic_pattern(r["subject"]), query)]
        if selector != "literal":
            selected = _qualified_topics(query, [r["subject"] for r in matches])
            matches = [r for r in matches if r["subject"] in selected]
    matches.sort(key=lambda r: (r["subject"] == query, len(r["subject"]), r["id"]), reverse=True)
    background_ids = set()
    if include_background and not ambiguous:
        matched_ids = {r["id"] for r in matches}
        extra = [r for r in store.current(at, recent_background=True, agent_use=agent_use, scope=session) if r["id"] not in matched_ids]
        if not matches and extra:
            matched_by = "recent_background"
        background_ids = {r["id"] for r in extra}
        matches.extend(extra)
    facts, lines = [], []
    used = 0
    for row in matches:
        fact = {"id": row["id"], "session": row["session"], "time": row["time"],
                "type": row["memory_type"], "topic": row["subject"], "value": row["value"]}
        if row["trace"]:
            origin = json.loads(row["trace"])
            if "value_turn" in origin:
                fact["source_turn"] = origin["value_turn"]
            if "valid_until" in origin:
                fact["valid_until"] = origin["valid_until"]
        if row["id"] in background_ids:
            fact["selection"] = "近期目标、计划或偏好，仅作背景，相关性待判断"
        line = json.dumps(fact, ensure_ascii=False, separators=(",", ":"))
        cost = len(line.encode("utf-8")) + int(bool(lines))
        if used + cost <= budget:
            facts.append(fact)
            lines.append(line)
            used += cost
    return MemoryContext(tuple(facts), "\n".join(lines), len(matches) - len(facts), matched_by, ambiguous)


@dataclass(frozen=True)
class SessionContext:
    memory: MemoryContext
    recent: tuple[dict, ...]
    recent_evidence: str
    omitted_recent: int
    dialogue: tuple[dict, ...] = ()
    dialogue_memory_ids: tuple[tuple[int, ...], ...] = ()
    dialogue_summary_sources: tuple[int | None, ...] = ()

    @property
    def size(self) -> int:
        return (self.memory.size + len(self.recent_evidence.encode("utf-8")) +
                sum(len(m["content"].encode("utf-8")) for m in self.dialogue))


def session_context(store: Store, session: str, query: str, *, window: int = 4,
                    budget: int = 1024, at: str | None = None,
                    conversation: bool = False, history_bytes: int | None = None, recall_memory: bool = True,
                    keep_latest_excerpt: bool = False, history_summary: bool = False) -> SessionContext:
    """共享同一个 SQLite 读取快照；先选记忆，再保留本会话能完整放下的近期事件。"""
    nested = store.db.in_transaction
    with (nullcontext() if nested else store.db):
        if not nested:
            store.db.execute("BEGIN")
        memory = (build_context(store, session, query, budget=budget, at=at, include_background=conversation, agent_use=conversation)
                  if recall_memory else MemoryContext((), "", 0))
        history = store.history(session, window, at=at, exclude_turns=conversation)
        remaining = budget - memory.size
        pairs = []
        dialogue_memory_ids = []
        summary_sources = []
        if history_bytes is not None and history_bytes < 0:
            raise ValueError("对话历史字节预算不能为负")
        dialogue_remaining = remaining if history_bytes is None else history_bytes
        if conversation:
            grant = (store.db.execute("SELECT through_id FROM history_grants WHERE session=?", (session,)).fetchone()
                     if history_summary else None)
            for turn in store.completed_turns(session, window, at=at):
                question, answer = turn["user_text"], turn["answer"]
                if TURN_ONLY.match(question.lstrip()):
                    continue
                cost = len(question.encode("utf-8")) + len(answer.encode("utf-8"))
                if cost > dialogue_remaining:
                    if not keep_latest_excerpt or pairs or dialogue_remaining < 256:
                        continue
                    marker = "…〔中段省略〕…"
                    def excerpt(text, limit):
                        data = text.encode("utf-8")
                        if len(data) <= limit:
                            return text
                        side = (limit - len(marker.encode("utf-8"))) // 2
                        return data[:side].decode("utf-8","ignore") + marker + data[-side:].decode("utf-8","ignore")
                    # Preserve both roles and the end of the latest exchange within the same byte cap.
                    qbytes = len(question.encode("utf-8"))
                    abytes = len(answer.encode("utf-8"))
                    qcap = min(qbytes, max(dialogue_remaining//2, dialogue_remaining-abytes))
                    question = excerpt(question,qcap)
                    answer = excerpt(answer,dialogue_remaining-len(question.encode("utf-8")))
                    cost = len(question.encode("utf-8")) + len(answer.encode("utf-8"))
                dialogue_remaining -= cost
                pairs.append(({"role": "user", "content": question}, {"role": "assistant", "content": answer}))
                dialogue_memory_ids.append(tuple(json.loads(turn["memory_ids"])))
                if grant:
                    summary_sources.append(turn["run_id"] if turn["run_id"] <= grant["through_id"] else None)
        if history_bytes is None:
            remaining = dialogue_remaining
    recent, lines = [], []
    omitted = 0
    for row in reversed(history):
        if row["kind"] == "memory":
            continue
        entry = {"id": row["id"], "session": session, "kind": row["kind"], "text": row["subject"]}
        if row["kind"] == "run":
            entry["answer"] = row["value"]
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        cost = len(line.encode("utf-8")) + int(bool(lines))
        if cost > remaining:
            omitted += 1
            continue
        recent.append(entry)
        lines.append(line)
        remaining -= cost
    return SessionContext(memory, tuple(reversed(recent)), "\n".join(reversed(lines)), omitted,
                          tuple(message for pair in reversed(pairs) for message in pair),
                          tuple(reversed(dialogue_memory_ids)), tuple(reversed(summary_sources)))
