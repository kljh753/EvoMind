"""离线模型和 Runtime 交换的消息。"""

from dataclasses import dataclass


class ModelProtocolError(ValueError):
    """模型回复无法转换为可执行的单个动作。"""

    def __init__(self, message, *, partial_text=""):
        super().__init__(message)
        self.partial_text = partial_text


class ModelCancelled(ModelProtocolError):
    """用户停止当前回合。"""


class ModelOutputLimit(ModelProtocolError):
    def __init__(self, partial_text=""):
        super().__init__("这次回复达到了长度上限，未取得可显示的正文。", partial_text=partial_text)


class ModelTransportError(ModelProtocolError):
    """模型传输未返回可解析的回执。"""


class ModelBudgetError(ModelProtocolError):
    """模型预算在发送或结算环节中止。"""


class ContextBudgetError(ModelBudgetError):
    def __init__(self, estimated, limit):
        super().__init__(f"模型输入估算为 {estimated} Token，超过本地上限 {limit}，已在发送前停止。")


@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    request: ToolRequest


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    result: dict[str, str]


@dataclass(frozen=True)
class Exchange:
    """已配对、可以作为下一轮模型输入的一次调用。"""

    call: ToolCall
    reply: ToolResult


@dataclass(frozen=True)
class FinalAnswer:
    text: str


def paper_author_script(project_id: str, history: tuple[Exchange, ...]) -> ToolRequest | FinalAnswer:
    """输入合成项目 ID，按实际工具返回值决定下一步。"""
    if not history:
        return ToolRequest("get_project", {"project_id": project_id})

    last = history[-1]
    result = last.reply.result
    if "error" in result:
        return FinalAnswer(result["message"])
    if last.call.request.name == "get_project":
        return ToolRequest("get_paper", {"paper_id": result["paper_id"]})
    return FinalAnswer(f"第一作者是{result['first_author']}。")
