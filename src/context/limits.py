"""Turn-local admission control. A shared provider ledger independently accounts for money."""

from dataclasses import dataclass
from time import monotonic

from evomind.core.models import ContextBudgetError, ModelBudgetError
from .budget import estimate_input_tokens


@dataclass(frozen=True)
class TurnLimits:
    context_window: int | None = None
    output_tokens: int = 512
    total_tokens: int | None = None
    seconds: int = 120

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.output_tokens, self.seconds)):
            raise ValueError("输出预留和回合时间须为正整数。")
        if self.context_window is not None and self.context_window <= self.output_tokens:
            raise ValueError("上下文窗口须大于回答输出预留。")
        if self.total_tokens is not None and self.total_tokens < 1:
            raise ValueError("回合累计 Token 上限须为正整数。")

    def input_limit(self, limit):
        return min(limit,self.context_window-self.output_tokens) if self.context_window else limit


class TurnMeter:
    def __init__(self, limits, input_limit):
        self.limits = limits
        self.limit = limits.input_limit(input_limit)
        self.start = monotonic()
        self.accounted = 0
        self.requests = []

    def check(self):
        if monotonic()-self.start >= self.limits.seconds:
            raise ModelBudgetError("本轮执行时间已用尽，未继续分派。")

    def reserve(self, payload, phase):
        self.check()
        estimated = estimate_input_tokens(payload)
        if estimated > self.limit:
            raise ContextBudgetError(estimated,self.limit)
        cost = estimated + self.limits.output_tokens
        if self.limits.total_tokens is not None and cost + self.accounted > self.limits.total_tokens:
            raise ModelBudgetError("本轮累计 Token 额度不足，已在模型请求前停止。")
        self.requests.append(dict(phase=phase, estimated_input=estimated, reserved=cost))
        self.accounted += cost

    def settle(self, reply):
        usage = reply.get("usage") if isinstance(reply, dict) else None
        if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k]>=0
                                          for k in ("prompt_tokens","completion_tokens")):
            row = self.requests[-1]
            row.update(input=usage["prompt_tokens"], output=usage["completion_tokens"],
                       input_error=usage["prompt_tokens"]-row["estimated_input"])
            for key in ("prompt_cache_hit_tokens","prompt_cache_miss_tokens"):
                if type(usage.get(key)) is int and 0<=usage[key]<=usage["prompt_tokens"]:
                    row[key] = usage[key]
            self.accounted += row["input"]+row["output"]-row["reserved"]
            if self.limits.total_tokens is not None and self.accounted > self.limits.total_tokens:
                raise ModelBudgetError("本轮实际 Token 用量超过预留，已停止分派。")
        self.check()

    def receipt(self):
        return dict(context_window=self.limits.context_window, output_reserve=self.limits.output_tokens,
                    token_limit=self.limits.total_tokens, accounted=self.accounted, requests=self.requests,
                    time_limit_seconds=self.limits.seconds, elapsed_ms=round((monotonic()-self.start)*1000))
