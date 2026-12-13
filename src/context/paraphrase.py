"""将少量常见中文问法映射到候选记忆字段。规则不接触记忆值。"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    topics: tuple[str, ...]
    kind: str
    question: re.Pattern[str]


_CODING = r"(?:写代码|写程序|编程)"
_TOOL = r"(?:哪个|哪款|什么)(?:工具|软件|应用|编辑器)"
_HABIT = r"(?:现在|平时|平常|通常|一般)?"
_MEETING = r"(?:实验室碰头|课题组例会|组内例会|组会|我们组开会|开组会)"
_PLACE = r"(?:在哪(?:里|儿|个房间|间(?:教室|会议室))|用哪间(?:教室|会议室))"
_READING = r"(?:看|读|阅读)(?:哪篇|什么)(?:论文|文章|文献)"

_FIELDS = (
    Field(("偏好编辑器", "常用编辑器", "编辑器"), "preference", re.compile(
        rf"(?:我)?{_HABIT}(?:{_CODING}(?:时|的时候)?用{_TOOL}|用{_TOOL}{_CODING})")),
    Field(("组会地点", "组会会议室"), "fact", re.compile(rf"{_MEETING}{_PLACE}(?:开|开会)?")),
    Field(("阅读重点", "当前阅读重点"), "plan", re.compile(
        rf"(?:我)?(?:最近|目前|现在)(?:主要|重点)?(?:在)?{_READING}")),
)


def question_field(query: str) -> Field | None:
    """只接受完整问句，以免将同事、否定、价格和其他限定条件丢掉。"""
    question = query.strip().removeprefix("请问").lstrip().rstrip("?。").rstrip()
    return next((field for field in _FIELDS if field.question.fullmatch(question)), None)
