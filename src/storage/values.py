"""SQLite 事件使用的主题规范化、时间表示及记忆类型。"""

import unicodedata
from datetime import UTC, datetime


MEMORY_TYPES = ("fact", "preference", "experience", "plan")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def cutoff(value: str | None) -> str:
    if value is None:
        return datetime.max.replace(tzinfo=UTC).isoformat(timespec="microseconds")
    when = datetime.fromisoformat(value)
    if when.tzinfo is None:
        raise ValueError("历史查询时间需要时区，例如 2026-11-30T12:00:00+08:00")
    return when.astimezone(UTC).isoformat(timespec="microseconds")


def utc_now() -> datetime:
    return datetime.now(UTC)


def text_field(data, key, limit):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{key} 需要 1 至 {limit} 个字符")
    return value.strip()
