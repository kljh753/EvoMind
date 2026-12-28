"""Chat Completions 非流式适配器。默认单工具，按工作区策略可接收成组只读请求。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evomind.context.budget import DEFAULT_INPUT_TOKEN_LIMIT, fit_dialogue
from evomind.core.models import ContextBudgetError, Exchange, FinalAnswer, ModelOutputLimit, ModelProtocolError, ToolRequest
from evomind.tools.spec import QueryRegistry
from evomind.memory.signal import INSTRUCTION as SIGNAL_INSTRUCTION, split_signal


@dataclass(frozen=True)
class ChatToolRequest(ToolRequest):
    provider_call_id: str
    assistant_content: str | None


def parse_chat_response(response: dict[str, Any], *, recover_arguments=False) -> ChatToolRequest | FinalAnswer:
    try:
        choice = response["choices"][0]
        message = choice["message"]
        reason = choice["finish_reason"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelProtocolError("模型回复缺少有效的 choices[0]、message 或 finish_reason。") from exc

    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ModelProtocolError("模型回复应提供 assistant 消息。")
    content = message.get("content")
    calls = message.get("tool_calls")
    if reason == "length":
        # 不执行被截断的工具调用，也不把其前言当成答复。
        raise ModelOutputLimit(content if not calls and isinstance(content, str) and content.strip() else "")
    if reason == "stop" and not calls and isinstance(content, str) and content.strip():
        return FinalAnswer(content)
    if reason != "tool_calls":
        raise ModelProtocolError(f"无法从结束原因 {reason!r} 和消息内容取得完整动作。")
    if not isinstance(calls, list) or len(calls) != 1:
        raise ModelProtocolError("当前 Runtime 要求每轮恰好一个工具调用。")
    return parse_call(calls[0], content, recover_arguments=recover_arguments)


def parse_call(call, content, *, recover_arguments=False):
    if not isinstance(call, dict) or call.get("type") != "function":
        raise ModelProtocolError("工具调用应为 function 类型。")
    call_id = call.get("id")
    function = call.get("function")
    if not isinstance(call_id, str) or not call_id.strip() or not isinstance(function, dict):
        raise ModelProtocolError("工具调用缺少有效的 id 或 function。")
    name = function.get("name")
    raw_arguments = function.get("arguments")
    if not isinstance(name, str) or not name.strip() or not isinstance(raw_arguments, str):
        raise ModelProtocolError("工具调用需要函数名和 JSON 字符串参数。")
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        if not recover_arguments:
            raise ModelProtocolError(f"{name} 的 arguments 不是有效 JSON。") from exc
        arguments = {}
    if not isinstance(arguments, dict):
        if not recover_arguments:
            raise ModelProtocolError(f"{name} 的 arguments 应解码为 JSON 对象。")
        arguments = {}
    if content is not None and not isinstance(content, str):
        raise ModelProtocolError("工具调用附带的 assistant 内容应为文本或 null。")
    return ChatToolRequest(name, arguments, call_id, content)


class ChatAdapter:
    def __init__(self, complete: Callable[[dict[str, Any]], dict[str, Any]], *, memory_evidence: str = "",
                 session_evidence: str = "", dialogue: tuple[dict, ...] = (),
                 task_evidence: str = "",
                 memory_enabled: bool = False, registry: QueryRegistry | None = None,
                 system_prompt: str = "", legacy_tools: bool = True, batch_tools=(), dispatch_limit=0,
                 recover_arguments=False, on_event: Callable[[str, dict], None] | None = None,
                 input_token_limit: int = DEFAULT_INPUT_TOKEN_LIMIT,
                 prepare_payload: Callable[[dict], dict] | None = None,
                 dialogue_summary_sources: tuple[int | None, ...] = (), projection=None,
                 preserve_users=False, outputs=None, work_evidence="", work_brief="", task_brief=""):
        self.complete = complete
        self.memory_evidence = memory_evidence
        self.session_evidence = session_evidence
        self.task_evidence = task_evidence
        self.dialogue = dialogue
        self.memory_enabled = memory_enabled
        self.memory_signal = None
        self.registry = {} if registry is None else registry
        self.system_prompt = system_prompt
        self.batch_tools = frozenset(batch_tools)
        self.dispatch_limit = dispatch_limit
        self.pending = []
        self.batch_sizes = {}
        self.legacy_tools = legacy_tools
        self.recover_arguments = recover_arguments
        self.on_event = on_event
        self.input_token_limit = input_token_limit
        self.prepare_payload = prepare_payload
        self.dialogue_summary_sources = dialogue_summary_sources
        self.projection = projection
        self.preserve_users = preserve_users
        self.outputs = outputs
        self.work_evidence = work_evidence
        self.work_brief = work_brief
        self.task_brief = task_brief
        self.delivered = 0
        self.budget_checks = []
        self.inspection_messages = []

    def _record_action(self, action: FinalAnswer | list[ChatToolRequest]):
        if self.on_event:
            if isinstance(action, FinalAnswer):
                self.on_event("model_action", {"type": "final_answer"})
            else:
                calls = [{"provider_call_id": request.provider_call_id, "tool": request.name} for request in action]
                self.on_event("model_action", {"type": "tool_calls", "calls": calls})

    def __call__(self, task: str, history: tuple[Exchange, ...]) -> ChatToolRequest | FinalAnswer:
        if self.pending:
            return self.pending.pop(0)
        self.inspection_messages = []
        messages: list[dict[str, Any]] = []
        instructions = [self.system_prompt] if self.system_prompt else []
        if self.memory_enabled:
            instructions.append(
                "本轮已启用记忆候选处理。你的答复保存后，宿主会另行提取并核验本轮原话，"
                "终端将显示候选、确认请求或实际写入结果。当前答复只说明已知信息和后续处理，"
                "写入是否成功以宿主回执为准。")
        if instructions:
            messages.append({"role": "system", "content": "\n".join(instructions)})
        if self.session_evidence:
            messages.append({"role": "user", "content": "当前会话的笔记与历史查询，仅作为记录。\n" + self.session_evidence})
        if self.memory_evidence:
            messages.append({"role": "user", "content": "以下是已确认的历史记录，可结合当前问题使用。"
                             "session、source_turn、id 仅用于追溯记忆出处，均不是项目或论文编号。\n" + self.memory_evidence})
        task_index = len(messages)
        if self.task_evidence:
            messages.append({"role": "user", "content": self.task_evidence})
        if self.work_evidence:
            messages.append({"role": "user", "content": self.work_evidence})
        dialogue_start = len(messages)
        messages.extend(self.dialogue)
        messages.append({"role": "user", "content": task})
        group_end = 0
        for i, exchange in enumerate(history):
            request = exchange.call.request
            if not isinstance(request, ChatToolRequest) or exchange.call.call_id != exchange.reply.call_id:
                raise ModelProtocolError("工具历史缺少供应商调用信息，或本地请求与回执未配对。")
            function_call = {
                "id": request.provider_call_id,
                "type": "function",
                "function": {"name": request.name, "arguments": json.dumps(request.arguments, ensure_ascii=False)},
            }
            if i == group_end:
                group_end = i + self.batch_sizes.get(i, 1)
                calls = []
                messages.append({"role": "assistant", "content": request.assistant_content, "tool_calls": calls})
            calls.append(function_call)
            preview = self.outputs.previews.get(exchange.call.call_id) if self.outputs else None
            messages.append({
                "role": "tool",
                "tool_call_id": request.provider_call_id,
                "content": preview or json.dumps(exchange.reply.result, ensure_ascii=False, separators=(",", ":")),
            })

        tools = [spec.declaration(name, legacy=self.legacy_tools)
                 for name, spec in self.registry.items()]
        payload = {"messages": messages}
        if tools:
            payload.update(tools=tools, parallel_tool_calls=False)
        if self.prepare_payload:
            payload = self.prepare_payload(payload)
        fit = self.projection.fit if self.projection else fit_dialogue
        def fitted():
            return fit(payload, start=dialogue_start, pairs=len(self.dialogue) // 2,
                       limit=self.input_token_limit, summary_sources=self.dialogue_summary_sources,
                       preserve_users=self.preserve_users)

        def crowded():
            return budget["status"] == "blocked" or budget.get("omitted_answers") or budget["dropped_history_pairs"]

        outgoing, budget = fitted()
        if self.outputs and self.delivered:
            excess = self.outputs.pressure(budget, self.budget_checks[0]["estimated_input_tokens"],
                                           len(history), self.dispatch_limit)
            if excess:
                previous = len(self.outputs.previews)
                self.outputs.fold(payload["messages"], history, self.delivered, self.registry, excess)
                if len(self.outputs.previews) > previous:
                    if self.outputs.web_reader and not previous:
                        # Public browsing only gets an ephemeral reader once a page is actually folded.
                        self.registry["read_artifact"] = spec = self.outputs.web_reader
                        self.batch_tools |= {"read_artifact"}
                        payload["tools"] = [*payload["tools"], spec.declaration("read_artifact", legacy=self.legacy_tools)]
                    outgoing, budget = fitted()
        brief_checkpoint = self.task_brief and crowded()
        if brief_checkpoint:
            payload["messages"][task_index] = {"role":"user", "content":self.task_brief}
            outgoing, budget = fitted()
        if self.work_evidence:
            if crowded() and self.work_brief:
                payload["messages"][dialogue_start-1] = {"role":"user", "content":self.work_brief}
                outgoing, budget = fitted()
                budget["brief_work"] = True
            if crowded():
                # Optional progress must not displace the user's recent exchanges.
                dialogue_start -= 1
                payload = {**payload, "messages":payload["messages"][:dialogue_start] +
                           payload["messages"][dialogue_start + 1:]}
                messages = messages[:dialogue_start] + messages[dialogue_start + 1:]
                outgoing, budget = fitted()
            else:
                budget["working_state"] = True
        if brief_checkpoint:
            budget["brief_checkpoint"] = True
        if self.outputs and self.outputs.previews:
            budget["folded_tool_results"] = len(self.outputs.previews)
        payload = outgoing
        self.budget_checks.append(budget)
        if budget["status"] == "blocked":
            raise ContextBudgetError(budget["estimated_input_tokens"], self.input_token_limit)
        start = dialogue_start + int("summary_sources" in budget)
        end = start + 2 * budget["retained_history_pairs"]
        self.inspection_dialogue = tuple(payload["messages"][start:end])
        # Use unexpanded media for inspection, but show the actual fitted history and tool views.
        tail = messages[dialogue_start + len(self.dialogue):]
        if budget.get("folded_tool_results"):
            for item, exchange in zip((m for m in tail if m["role"] == "tool"), history):
                if exchange.call.call_id in self.outputs.previews:
                    item["content"] = self.outputs.previews[exchange.call.call_id]
        self.inspection_messages = payload["messages"][:end] + tail
        response = self.complete(payload)
        self.delivered = len(history)
        if SIGNAL_INSTRUCTION in self.system_prompt and isinstance(response, dict):
            choices = response.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else None
            message = choice.get("message") if isinstance(choice, dict) else None
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                clean, label = split_signal(message["content"])
                # 仅完整终答能触发提取。工具前言、截断片段和历史均剥离控制行。
                if choice.get("finish_reason") == "stop" and not message.get("tool_calls"):
                    self.memory_signal = label
                if clean != message["content"]:
                    response = {**response, "choices": [{**choice, "message": {**message, "content": clean}}]}
        previous_ids = {x.call.request.provider_call_id for x in history}
        if self.batch_tools:
            choices = response.get("choices") if isinstance(response, dict) else None
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            message = choice.get("message")
            if choice.get("finish_reason") == "tool_calls" and isinstance(message, dict) and message.get("role") == "assistant":
                calls = message.get("tool_calls")
                if not isinstance(calls, list) or not calls:
                    raise ModelProtocolError("工具结束信号缺少非空调用列表。")
                if len(calls) > 1:
                    if len(calls) > self.dispatch_limit - len(history):
                        raise ModelProtocolError(f"同一回复含 {len(calls)} 次调用，超出本轮剩余工具额度。")
                    parsed = [parse_call(call, message.get("content"),recover_arguments=self.recover_arguments) for call in calls]
                    if any(req.name not in self.batch_tools for req in parsed):
                        raise ModelProtocolError("本次组合包含未启用批量读取的工具。")
                    if len({req.provider_call_id for req in parsed}) != len(parsed):
                        raise ModelProtocolError("批量读取的供应商调用编号必须唯一。")
                    if any(req.provider_call_id in previous_ids for req in parsed):
                        raise ModelProtocolError("供应商重复使用了本轮已有的工具调用编号。")
                    self._record_action(parsed)
                    self.batch_sizes[len(history)] = len(parsed)
                    self.pending = parsed[1:]
                    return parsed[0]
        action = parse_chat_response(response,recover_arguments=self.recover_arguments)
        if isinstance(action,ChatToolRequest) and action.provider_call_id in previous_ids:
            raise ModelProtocolError("供应商重复使用了本轮已有的工具调用编号。")
        self._record_action([action] if isinstance(action, ChatToolRequest) else action)
        return action
