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


def _fit_history_summary(messages, sources, budget):
    lines, accepted = [], []
    summary = None
    for message, source in zip(messages[::2], sources):
        if source is None:
            continue
        text = message["content"].lstrip()
        if not text:
            continue
        cue = text[:HISTORY_CUE_CHARS] + ("…" if len(text) > HISTORY_CUE_CHARS else "")
        line = json.dumps({"source": source, "cue": cue}, ensure_ascii=False, separators=(",", ":"))
        candidate = {"role": "user", "content": HISTORY_SUMMARY_HEADER + "\n".join([*lines, line])}
        # Inserting one message into a nonempty array also costs one comma.
        if _json_bytes(candidate) + 1 <= budget:
            lines.append(line)
            accepted.append(source)
            summary = candidate
    return summary, accepted


def fit_dialogue(payload, *, start, pairs, limit, summary_sources=()):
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
    if dropped and summary_sources and estimated < limit:
        summary, summarized = _fit_history_summary(messages[start:cut], summary_sources[:dropped],
                                                   min(limit - estimated, HISTORY_SUMMARY_TOKEN_LIMIT))
    if dropped:
        prefix = messages[:start]
        if summary:
            prefix.append(summary)
            estimated += _json_bytes(summary) + 1
        payload = {**payload, "messages": prefix + messages[cut:]}
    receipt = {"input_token_limit": limit, "estimated_input_tokens": estimated,
               "dropped_history_pairs": dropped, "retained_history_pairs": pairs - dropped,
               "status": "within_limit" if estimated <= limit else "blocked"}
    if summarized:
        receipt["summary_sources"] = summarized
    return payload, receipt
