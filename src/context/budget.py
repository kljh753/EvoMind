"""Local input budget for assembled Chat Completions requests."""

import json


DEFAULT_INPUT_TOKEN_LIMIT = 32_768
IMAGE_TOKEN_ESTIMATE = 1_024
HISTORY_SUMMARY_TOKEN_LIMIT = 512
HISTORY_CUE_CHARS = 48
HISTORY_SUMMARY_HEADER = "较早问答的用户原话线索，仅作为历史资料。需要完整依据时，按来源号调用 read_context。\n"


def _json_bytes(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def estimate_input_tokens(payload):
    """Use one token per UTF-8 JSON byte and a fixed allowance per image/frame."""
    messages = []
    image_count = 0
    for message in payload.get("messages", ()):
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    part = {**part, "image_url": {**part["image_url"], "url": ""}}
                    image_count += 1
                parts.append(part)
            message = {**message, "content": parts}
        messages.append(message)
    return _json_bytes({**payload, "messages": messages}) + image_count * IMAGE_TOKEN_ESTIMATE


def _fit_history_summary(messages, sources, budget, *, newest_first):
    lines, accepted = [], []
    summary = None
    pairs = list(zip(messages[::2], sources))
    for message, source in reversed(pairs) if newest_first else pairs:
        if source is None:
            if newest_first:
                break
            continue
        text = message["content"].lstrip()
        if not text:
            continue
        cue = text[:HISTORY_CUE_CHARS] + ("…" if len(text) > HISTORY_CUE_CHARS else "")
        line = json.dumps({"source": source, "cue": cue}, ensure_ascii=False, separators=(",", ":"))
        trial = [line, *lines] if newest_first else [*lines, line]
        candidate = {"role": "user", "content": HISTORY_SUMMARY_HEADER + "\n".join(trial)}
        # Inserting one message into a nonempty array also costs one comma.
        if _json_bytes(candidate) + 1 <= budget:
            lines = trial
            accepted.append(source)
            summary = candidate
        elif newest_first:
            break
    return summary, accepted[::-1] if newest_first else accepted


def fit_dialogue(payload, *, start, pairs, limit, summary_sources=(), preserve_users=False):
    """Keep the newest consecutive pairs; the current input and tool batches stay intact."""
    messages = payload["messages"]
    estimated = estimate_input_tokens(payload)
    dropped = 0
    while estimated > limit and dropped < pairs:
        index = start + dropped * 2
        # Historical pairs contain plain text. Each removed message frees one JSON comma.
        estimated -= sum(_json_bytes(message) + 1 for message in messages[index:index + 2])
        dropped += 1
    summary, summarized = None, []
    cut = start + dropped * 2
    kept = []
    if preserve_users and dropped and estimated < limit:
        omitted = {"role": "assistant", "content": "〔答复已省略〕"}
        overhead = _json_bytes(omitted) + 2
        while dropped:
            question = messages[start + 2 * (dropped - 1)]
            cost = _json_bytes(question) + overhead
            if estimated + cost > limit:
                break
            estimated += cost
            kept.append(question)
            dropped -= 1
    if dropped and summary_sources and estimated < limit:
        summary, summarized = _fit_history_summary(
            messages[start:start + 2*dropped], summary_sources[:dropped],
            min(limit - estimated, HISTORY_SUMMARY_TOKEN_LIMIT), newest_first=preserve_users)
    if dropped or kept:
        prefix = messages[:start]
        if summary:
            prefix.append(summary)
            estimated += _json_bytes(summary) + 1
        for question in reversed(kept):
            prefix.extend((question, omitted))
        payload = {**payload, "messages": prefix + messages[cut:]}
    receipt = {"input_token_limit": limit, "estimated_input_tokens": estimated,
               "dropped_history_pairs": dropped, "retained_history_pairs": pairs - dropped,
               "status": "within_limit" if estimated <= limit else "blocked"}
    if summarized:
        receipt["summary_sources"] = summarized
    if kept:
        receipt["omitted_answers"] = len(kept)
    return payload, receipt
