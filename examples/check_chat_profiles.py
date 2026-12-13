"""通过本机 HTTP 和离线回放，记录四组装配及同一个工具请求的真实分派。"""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from uuid import uuid4

from evomind.storage.store import open_store


def check(directory, profile, replay):
    db = directory / (profile + ".db")
    args = [sys.executable, "-X", "utf8", "-m", "evomind", "--db", str(db), "web",
            "--port", "0", "--profile", profile, "--replay", str(replay)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, encoding="utf8") as process:
        try:
            origin = process.stdout.readline().strip().split()[-1].rstrip("/")
            key = str(uuid4())
            body = json.dumps(dict(session="synthetic", turn_id=key, text="回放一次本地索引调用")).encode()
            request = Request(origin + "/api/turn", body, {"Origin": origin, "Content-Type": "application/json"})
            with urlopen(request, timeout=10) as response:
                assert json.load(response)["ok"]
            with open_store(db) as store:
                result = store.turn("synthetic", key)["result"]
            step, = result["history"]
            return {"context": result["context"], "tool": step["call"]["request"]["name"],
                    "receipt": step["reply"]["result"], "stop_reason": result["stop_reason"]}
        finally:
            process.terminate()
            process.wait(timeout=10)


def main():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        # 回放最后一条文本仅标记结束；能力边界要以真实工具回执判定。
        replay = directory / "replies.json"
        replies = json.loads(Path("examples/chat-replay.json").read_text(encoding="utf8"))
        replies[-1]["choices"][0]["message"]["content"] = "回放结束"
        replay.write_text(json.dumps(replies), encoding="utf8")
        rows = [check(directory, profile, replay) for profile in ("legacy", "prompt-only", "menu-only", "general")]
    print(json.dumps({"transport": "offline-replay", "provider_requests": 0, "runs": rows},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
