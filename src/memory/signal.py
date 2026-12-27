"""主回复末行的写入意向。只接受独立末行，保留正文、代码示例和工具参数。"""

import re

INSTRUCTION = (
    "\n仅最终答复在引用后另起末行。按本轮用户原话判断，有可复用事实、偏好、经验、变更或例外写 @wm:Y，存疑 @wm:M，无 @wm:N。"
)
_LABELS = {"Y": "YES", "M": "MAYBE", "N": "NO"}
_PREFIX = "@wm:"
# 限定保留的末行长度。尾随换行和分片都不应让标记进入流式预览。
_TAIL = re.compile(r"(?:\A|\r?\n)[ \t]{0,3}@wm:([^\r\n]{0,16}?)[ \t\r\n]{0,4}\Z")


def split_signal(text):
    match = _TAIL.search(text, max(0, len(text) - 32))
    if not match:
        return text, None
    return text[:match.start()], _LABELS.get(match[1])


class SignalStream:
    """只缓存有可能成为协议末行的短后缀，正文到达即发。"""

    def __init__(self, emit):
        self.emit = emit
        self.tail = ""
        self.started = False

    def __call__(self, chunk):
        data = self.tail + chunk
        start = max(0, len(data) - 32)
        match = _TAIL.search(data, start)
        if match and (match.start() or not self.started or data.startswith(("\r", "\n"))):
            cut = match.start()
        else:
            pos = data.rfind("\n", start)
            line = data[pos + 1:]
            cut = len(data)
            if (pos >= 0 or not self.started) and len(line) <= 8 and _PREFIX.startswith(line.lstrip(" \t")):
                cut = max(0, pos - int(pos > 0 and data[pos - 1] == "\r"))
            elif data.endswith("\r"):
                cut -= 1
        self.tail = data[cut:]
        if cut:
            self.started = True
            self.emit(data[:cut])

    def finish(self):
        visible, _ = split_signal(self.tail)
        if visible:
            self.emit(visible)
        self.tail = ""
