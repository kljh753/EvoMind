"""同步离线 Runtime，按任务预算执行工具并关联结果。"""

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from evomind.tools.executor import QueryRegistry, execute_tool
from .models import ContextBudgetError, Exchange, FinalAnswer, ModelBudgetError, ModelCancelled, ModelOutputLimit, ModelProtocolError, ModelTransportError, ToolCall, ToolRequest, ToolResult


@dataclass(frozen=True)
class Attempt:
    call: ToolCall
    received_id: str
    retry_of: str | None
    elapsed_ms: int = 0
    status: str = "ok"


@dataclass
class RunResult:
    text: str
    stop_reason: str
    trace: list[Attempt]
    history: list[Exchange]


def dispatch_local(call: ToolCall, *, registry: QueryRegistry | None = None) -> ToolResult:
    result = execute_tool(call.request.name, call.request.arguments, registry={} if registry is None else registry)
    return ToolResult(call.call_id, result)


def _query_description(request: ToolRequest) -> str:
    from evomind.tools.files import redact_arguments
    args = ", ".join(f"{key}={value!r}" for key, value in redact_arguments(request.arguments).items())[:200]
    return f"{request.name}({args})"


def run(
    task: str,
    model: Callable[[str, tuple[Exchange, ...]], ToolRequest | FinalAnswer],
    *,
    max_tool_calls: int = 3,
    dispatch: Callable[[ToolCall], ToolResult] | None = None,
    registry: QueryRegistry | None = None,
    on_event: Callable[[str, dict], None] | None = None,
    before_dispatch: Callable[[ToolRequest], None] | None = None,
) -> RunResult:
    """预算按分派次数计算，包括重试；最终答复无需消耗工具额度。"""
    if max_tool_calls < 0:
        raise ValueError("工具调用预算必须大于或等于 0")

    history: list[Exchange] = []
    tools = {} if registry is None else registry
    trace: list[Attempt] = []
    since_write = 0
    run_id = uuid4().hex

    def stop(request: ToolRequest, reason: str, detail: str) -> RunResult:
        text = f"{detail} 未能确认 {_query_description(request)} 的结果。"
        if history:
            previous = history[-1]
            prior = previous.call.request
            spec = tools.get(request.name)
            summary = spec.partial_result(previous, request) if spec and spec.partial_result else None
            if summary:
                text = summary + detail
            else:
                observed = str(previous.reply.result)
                if len(observed)>480:
                    observed = observed[:480]+"…"
                text = f"上一步 {_query_description(prior)} 已返回 {observed}。{text}"
        return RunResult(text, reason, trace, history)

    while True:
        try:
            action = model(task, tuple(history))
        except ModelOutputLimit as exc:
            if exc.partial_text:
                return RunResult(exc.partial_text, "partial_answer", trace, history)
            return RunResult(str(exc), "model_output_limit", trace, history)
        except ModelProtocolError as exc:
            reason = {ModelCancelled:"user_cancelled", ModelBudgetError:"model_budget_exhausted",
                      ContextBudgetError:"context_budget_exhausted",
                      ModelTransportError:"model_transport_error"}.get(type(exc), "model_protocol_error")
            return RunResult(exc.partial_text or str(exc), reason, trace, history)
        if isinstance(action, FinalAnswer):
            return RunResult(action.text, "final_answer", trace, history)

        retry_of = None
        while True:
            provider_id = getattr(action, "provider_call_id", None)
            if before_dispatch:
                try:
                    before_dispatch(action)
                except ModelProtocolError as exc:
                    reason = "model_budget_exhausted" if isinstance(exc,ModelBudgetError) else (
                        "user_cancelled" if isinstance(exc,ModelCancelled) else "model_protocol_error")
                    if on_event:
                        on_event("tool_not_dispatched", {"tool":action.name, "provider_call_id":provider_id,
                                                        "reason":reason})
                    return RunResult(str(exc), reason, trace, history)
            if len(trace) >= max_tool_calls:
                detail = "调用 ID 错配，剩余预算不足以重试。" if retry_of else "工具调用预算已耗尽。"
                if on_event:
                    on_event("tool_not_dispatched", {"tool": action.name, "provider_call_id": provider_id,
                                                     "reason": "tool_budget_exhausted"})
                return stop(action, "tool_budget_exhausted", detail)

            call = ToolCall(f"{run_id}:c{len(trace) + 1}", action)
            call_info = {"call_id": call.call_id, "provider_call_id": provider_id,
                         "tool": action.name, "retry_of": retry_of}
            spec = tools.get(action.name)
            duplicate = spec and spec.permission != "registry" and any(
                x.call.request.name == action.name and x.call.request.arguments == action.arguments
                and not x.reply.result.get("error") for x in history[since_write:]
            )
            if on_event:
                if duplicate:
                    on_event("tool_not_dispatched", {**call_info, "reason": "duplicate_call"})
                else:
                    on_event("tool_dispatched", call_info)
            started = monotonic()
            if duplicate:
                reply = ToolResult(call.call_id, {"error":"duplicate_call","message":"已取得相同调用的结果，请继续任务。"})
            else:
                reply = dispatch(call) if dispatch else dispatch_local(call, registry=tools)
            status = "mismatched" if reply.call_id != call.call_id else "error" if reply.result.get("error") else "ok"
            elapsed_ms = round((monotonic()-started)*1000)
            trace.append(Attempt(call, reply.call_id, retry_of, elapsed_ms, status))
            if on_event:
                receipt = {**call_info, "received_id": reply.call_id, "elapsed_ms": elapsed_ms, "status": status}
                if status != "mismatched":
                    receipt["result"] = reply.result
                    if reply.result.get("error") == "tool_timeout":
                        receipt["status"] = "unknown"
                on_event("tool_result", receipt)
            if reply.call_id == call.call_id:
                history.append(Exchange(call, reply))
                if spec and spec.permission=="workspace_write" and status=="ok":
                    since_write = len(history)
                break

            # 错配内容不写入模型历史。只有明确允许重放的只读查询可再试一次。
            if retry_of is not None:
                return stop(action, "call_id_mismatch", "重试后调用 ID 仍然错配。")
            spec = tools.get(action.name)
            if not spec or not spec.replay_safe:
                return stop(action, "call_id_mismatch", "调用 ID 错配，该工具未启用自动重试。")
            retry_of = call.call_id
