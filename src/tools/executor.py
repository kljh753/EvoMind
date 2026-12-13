"""按名称分派已经解析为 Python 对象的工具请求。"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from .spec import QueryRegistry
from .catalog import query_registry


_TOOLS = query_registry()
_IO = ThreadPoolExecutor(max_workers=4, thread_name_prefix="evomind-tool")
_SLOTS = BoundedSemaphore(4)


class ToolFailure(ValueError):
    """允许返回给模型的工具错误。"""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def invoke(spec, arguments):
    if spec.timeout is None:
        return spec.handler(**arguments)
    if not _SLOTS.acquire(blocking=False):
        raise ToolFailure("tool_busy", "本地工具繁忙，请稍后再试。")
    future = _IO.submit(spec.handler, **arguments)
    future.add_done_callback(lambda _: _SLOTS.release())
    return future.result(timeout=spec.timeout)


def active_tools(registry):
    """省略注册表是历史论文实验入口；显式空表保持为空。"""
    return _TOOLS if registry is None else registry


def tool_parameters(registry: QueryRegistry | None = None) -> dict[str, str]:
    """供模型适配器声明现有查询工具，每项对应唯一的字符串参数。"""
    return {name: spec.parameter for name, spec in active_tools(registry).items()}


def execute_tool(name: str, arguments: object, *, registry: QueryRegistry | None = None) -> dict[str, str]:
    """校验请求后调用已登记的工具，成功分派时直接返回工具结果。"""
    if registry is None:
        registry = _TOOLS
    if name not in registry:
        return {
            "error": "unknown_tool",
            "tool": name,
            "message": f"未登记工具 {name}。可用工具有 {', '.join(registry)}。",
        }

    spec = registry[name]
    parameter = spec.parameter
    if not isinstance(arguments, dict):
        message = f"{name} 需要参数对象，其中应包含字符串字段 {parameter}。"
    elif parameter not in arguments or arguments.keys() - {parameter, *spec.optional}:
        received = "、".join(key if isinstance(key,str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,23}",key)
                           else "[省略]" for key in list(arguments)[:8]) or "（无）"
        signatures = "、".join(f"{tool}({item.parameter})" for tool,item in registry.items())[:480]
        message = f"{name} 参数不符。必填字段 {parameter}，收到 {received}。可用工具：{signatures}。"
    elif not all(isinstance(value, str) for value in arguments.values()):
        message = f"{name} 的参数 {parameter} 必须是字符串。"
    elif spec.choices and arguments[parameter] not in spec.choices:
        message = f"{name} 的 {parameter} 应为 {', '.join(spec.choices)} 之一。"
    else:
        try:
            result = invoke(spec, arguments)
            if not isinstance(result, dict):
                raise ToolFailure("invalid_result", "工具未返回结构化对象。")
            if len(json.dumps(result, ensure_ascii=False,allow_nan=False).encode("utf-8")) > spec.max_result_bytes:
                raise ToolFailure("result_too_large", "结果超出工具回执上限，请缩小读取范围。")
            return result
        except ToolFailure as exc:
            return {"error": exc.code, "tool": name, "message": str(exc)}
        except TimeoutError:
            return {"error":"tool_timeout", "tool":name, "message":"工具超时，请缩小范围或换一个来源。"}
        except Exception:
            return {"error":"tool_failed", "tool":name, "message":"工具执行失败，可尝试更具体的来源或参数。"}

    return {"error": "invalid_arguments", "tool": name, "message": message}
