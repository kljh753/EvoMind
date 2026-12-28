"""一个已获准的本地工具；声明、校验及重试共用此规格。"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolSpec:
    parameter: str
    handler: Callable[..., dict]
    description: str
    choices: tuple[str, ...] = ()
    replay_safe: bool = False
    partial_result: Callable | None = None

    optional: tuple[str, ...] = ()
    permission: str = "registry"
    timeout: float | None = None
    max_result_bytes: int = 65536
    artifact_scope: str | None = None
    scope_valid: Callable[[], bool] | None = None

    def declaration(self, name, *, legacy=False):
        field = {"type": "string"}
        if self.choices and not legacy:
            field["enum"] = list(self.choices)
        function = {"name": name, "parameters": {"type": "object", "properties": {self.parameter: field, **{p: {"type": "string"} for p in self.optional}},
                    "required": [self.parameter], "additionalProperties": False}}
        if not legacy:
            function["description"] = self.description
        return {"type": "function", "function": function}


QueryRegistry = dict[str, ToolSpec]
