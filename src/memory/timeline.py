"""Grounded reading hints. Never persist an inferred date or a calculated total."""

import re
from datetime import date, timedelta

_NUMBERS = {word: i for i, word in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))}
_AMOUNT = r"\d{1,6}|" + "|".join(_NUMBERS)
_RELATIVE = re.compile(
    rf"\b(?:(?P<n>{_AMOUNT}) (?P<unit>days?|weeks?|months?|years?) ago|(?:the )?day before yesterday|"
    r"today|yesterday|last week|last month|last year)\b|(?P<cn>\d{1,4})(?P<unit_cn>天|周|个月|年)前|"
    r"今天|昨天|前天|上周|上个月|上月|去年", re.I)
_CHANGE = re.compile(
    r"\bI(?:'ve| have)? (?:(?:just|recently|also|now|already|finally) )*"
    r"(?P<en>added|acquired|bought|sold|removed|returned|cancelled|canceled|unsubscribed from|"
    r"subscribed to|replaced|switched|moved|renewed|no longer have|have a total of|have|own)\b"
    r"|我(?:刚刚|最近|刚|又|已经|现在|新|已)*(?P<cn>增加了|新增了|买了|卖了|移除了|取消了|退订了|订阅了|换成了|续订了|一共有|共有)",
    re.I)
_QUANTITY = re.compile(rf"\s*(?:another )?(?P<count>{_AMOUNT})(?![a-z0-9]|[.,/:-]\d)"
                       r"|\s+(?:an?|another)\s+(?!(?:lot|few|pair|dozen|set|couple|box|collection|group)\b)", re.I)
_ACTIONS = {
    "add": ("added", "acquired", "bought", "增加了", "新增了", "买了"),
    "remove": ("sold", "removed", "returned", "卖了", "移除了"),
    "cancel": ("cancelled", "canceled", "unsubscribed from", "no longer have", "取消了", "退订了"),
    "start": ("subscribed to", "订阅了"),
    "renew": ("renewed", "续订了"),
    "replace": ("replaced", "switched", "moved", "换成了"),
    "snapshot": ("have", "own", "have a total of", "一共有", "共有"),
}
_ACTION = {phrase: kind for kind, phrases in _ACTIONS.items() for phrase in phrases}


def asks_about_assistant(query):
    return bool(re.search(r"\b(?:did you|you (?:previously |once )?(?:said|suggested|gave|told|recommended|"
                          r"mentioned|provided|listed|explained)|your (?:earlier |previous )?(?:answer|response|advice))\b"
                          r"|你(?:之前|上次|当时|曾经|原来).{0,8}(?:说|给|提|推荐|建议|列|回答)", query, re.I))


def _number(value):
    return int(value) if value.isdecimal() else _NUMBERS[value.lower()]


def _resolve(match, day):
    phrase = match[0].lower()
    if phrase in ("last month", "上个月", "上月"):
        return (day.replace(day=1) - timedelta(days=1)).isoformat()[:7]
    if phrase in ("last year", "去年"):
        return str(day.year - 1)
    if phrase in ("last week", "上周"):
        monday = day - timedelta(days=day.weekday() + 7)
        return f"{monday}/{monday + timedelta(days=6)}"
    if match["n"] or match["cn"]:
        days = _number(match["n"] or match["cn"])
        unit = (match["unit"] or match["unit_cn"]).lower()
        if unit.startswith(("month", "个月")):
            year, month = divmod(day.year * 12 + day.month - 1 - days, 12)
            return date(year, month + 1, 1).isoformat()[:7]
        if unit.startswith(("year", "年")):
            return date(day.year - days, 1, 1).isoformat()[:4]
        if unit.startswith(("week", "周")):
            days *= 7
    else:
        days = 0 if phrase in ("today", "今天") else 1 if phrase in ("yesterday", "昨天") else 2
    return (day - timedelta(days=days)).isoformat()


def reading_hints(text, recorded_at):
    """Annotate only literal cues in the visible excerpt, relative to its own clock."""
    hints = {}
    day = date.fromisoformat(recorded_at[:10])
    dates = {}
    for match in _RELATIVE.finditer(text):
        try:
            dates[match[0]] = _resolve(match, day)
        except (OverflowError, ValueError):
            continue
        if len(dates) == 4:
            break
    if dates:
        hints["dates"] = dates
    changes = []
    for match in _CHANGE.finditer(text):
        prefix = re.split(r"[.!?。！？\n]", text[:match.start()])[-1]
        if (re.search(r"\b(?:if|whether|suppose|imagine|wish|pretend)\b|如果|假如|假设", prefix, re.I)
                or prefix.count('"') % 2 or prefix.rfind("“") > prefix.rfind("”")):
            continue
        kind = _ACTION[(match["en"] or match["cn"]).lower()]
        action = {"cue": match[0], "op": kind}
        quantity = _QUANTITY.match(text, match.end())
        if quantity and re.match(r"\s*(?:days?|months?|years?|weeks?|hours?|minutes?)\b|\s*[年月周天时分]",
                                 text[quantity.end():], re.I):
            quantity = None
        if kind == "snapshot" and (not quantity or not quantity["count"]):
            continue
        if quantity and kind in ("add", "remove", "snapshot"):
            amount = _number(quantity["count"]) if quantity["count"] else 1
            action["count" if kind == "snapshot" else "delta"] = -amount if kind == "remove" else amount
            action["cue"] = text[match.start():quantity.end()].strip()
        changes.append(action)
        if len(changes) == 4:
            break
    if changes:
        hints["changes"] = changes
    return hints
