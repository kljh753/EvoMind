"""按回合隔离的短暂进度，结束后的权威记录在 SQLite。"""

import json
from contextlib import contextmanager
from threading import Condition

from evomind.core.models import ModelCancelled, ModelProtocolError
from evomind.tools.files import redact_arguments


class Generation:
    def __init__(self):
        self.changed = Condition()
        self.stopped = False
        self.finished = False
        self.status = "正在准备回答"
        self.chunks = []
        self.epoch = 0
        self.revision = 0
        self.observed = None

    def notify(self):
        self.revision += 1
        self.changed.notify_all()

    def inspect(self, observed, messages):
        with self.changed:
            calls = {call["id"]:call["function"] for message in messages for call in message.get("tool_calls",[])}
            self.observed = {**observed, "tools": [
                {**message, "name":calls[message["tool_call_id"]]["name"],
                 "arguments":redact_arguments(json.loads(calls[message["tool_call_id"]]["arguments"]))}
                for message in messages if message["role"] == "tool"
            ]}
            self.notify()

    def check(self):
        if self.stopped:
            raise ModelCancelled("已按你的要求停止生成。", partial_text="".join(self.chunks))

    def transport(self, complete):
        def send(payload):
            extracting = "response_format" in payload
            with self.changed:
                self.check()
                self.status = "正在整理记忆候选" if extracting else "正在等待模型回复"
                if getattr(payload,"phase",None)=="summary":
                    self.status = "正在压缩已授权的较早对话"
                if getattr(payload,"phase",None)=="skill_learning":
                    self.status = "正在复盘本轮工具轨迹"
                if (payload.get("messages") or [{}])[-1].get("role") == "tool":
                    self.status = "已收到工具结果，正在整理答复"
                self.notify()
            try:
                reply = complete(payload)
            except ModelProtocolError as exc:
                with self.changed:
                    self.check()
                    if not extracting and not exc.partial_text:
                        exc.partial_text = "".join(self.chunks)
                raise
            with self.changed:
                self.check()
                choices = reply.get("choices") if isinstance(reply, dict) else None
                choice = choices[0] if isinstance(choices, list) and choices else None
                if not extracting and isinstance(choice, dict) and choice.get("finish_reason") == "tool_calls":
                    self.chunks.clear()
                    self.epoch += 1
                    self.status = "正在调用工具"
                    self.notify()
            return reply

        return send

    def token(self, content):
        with self.changed:
            if not self.stopped:
                self.status = "正在回答"
                self.chunks.append(content)
                self.notify()

    def snapshot(self, stop=False):
        with self.changed:
            if stop:
                self.stopped = True
                self.status = "已要求停止，正在等待在途请求结算"
                self.notify()
            return {"active": True, "status": self.status, "text": "".join(self.chunks),
                    "stopped": self.stopped, "inspector": self.observed}

    def events(self):
        revision, epoch, offset, observed = -1, -1, 0, None
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.revision != revision, timeout=10)
                if self.revision == revision:
                    event = None
                else:
                    revision = self.revision
                    if epoch != self.epoch:
                        epoch, offset = self.epoch, 0
                    event = {"epoch": epoch, "delta": "".join(self.chunks[offset:]), "status": self.status,
                             "stopped": self.stopped, "finished": self.finished}
                    offset = len(self.chunks)
                    if observed is not self.observed:
                        observed = self.observed
                        event["inspector"] = observed
            yield event
            if event and event["finished"]:
                return


class Generations:
    def __init__(self):
        self.changed = Condition()
        self.jobs = {}

    @contextmanager
    def start(self, session, turn):
        key = session, turn
        with self.changed:
            if key in self.jobs:
                raise ValueError("这条消息仍在生成，请等待本轮结果")
            active = self.jobs[key] = Generation()
            self.changed.notify_all()
        try:
            yield active
        finally:
            with active.changed:
                active.finished = True
                active.notify()
            with self.changed:
                self.jobs.pop(key, None)

    def progress(self, session, turn, stop=False):
        with self.changed:
            active = self.jobs.get((session, turn))
        return active.snapshot(stop) if active else {"active": False}

    def follow(self, session, turn):
        key = session, turn
        with self.changed:
            self.changed.wait_for(lambda: key in self.jobs, timeout=5)
            return self.jobs.get(key)
