"""Launch the memory graph with synthetic turns in a disposable, offline workspace."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from evomind.__main__ import main
from evomind.core.chat import run_turn
from evomind.memory.center import change_memory, initialize_memory, memory_rows
from evomind.storage.store import open_store


SESSION = "周报安排演示"
TOPIC = "周报接收时间"


def seed(path):
    """Use normal extraction, correction and renewal paths with a scripted provider."""
    if path.exists():
        raise ValueError("演示仅可使用新建的临时库。")
    today = datetime.now(UTC).replace(hour=2, minute=0, second=0, microsecond=0)
    now = today - timedelta(days=28)
    with open_store(path, clock=lambda: now) as store:
        initialize_memory(store)

        def turn(key, text, value, decision, **fields):
            item = dict(type="preference", topic=TOPIC, quote=text, value=value, decision=decision, **fields)

            def reply(payload):
                content = json.dumps({"candidates": [item]}, ensure_ascii=False) if "response_format" in payload else "收到。\n@wm:Y"
                return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}

            run_turn(store, SESSION, text, reply, turn_id=key, workspace=True, window=0)

        turn("initial", "我习惯在周一 09:00 收到周报。", "周一 09:00", "ADD")
        now += timedelta(days=4)
        turn("once", "仅本次请在周二 14:00 发周报。", "周二 14:00", "NOOP", transition="temporary")
        now += timedelta(days=3)
        deadline = (today - timedelta(days=14)).isoformat()
        turn("correction", f"之前我把时间说早了，正确时间是周一 09:30，有效期到{deadline}。",
             "周一 09:30", "UPDATE", transition="correction", reason="之前我把时间说早了", valid_until=deadline)
        now = today - timedelta(days=12)
        expired = next(memory_rows(store, latest=True))
        change_memory(store, SESSION, dict(action="renew", topic=TOPIC, version=expired["id"],
                                           valid_until=(today + timedelta(days=14)).isoformat()))
        now = today - timedelta(days=2)
        turn("change", "因为复盘会改到了周五下午，我以后希望在周五 17:00 收到周报。", "周五 17:00",
             "UPDATE", transition="change", reason="复盘会改到了周五下午")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766, help="本机端口，0 为自动选择")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="evomind-graph-") as directory:
        db = Path(directory) / "demo.sqlite3"
        seed(db)
        if args.port:
            print(f"记忆演化演示 · http://127.0.0.1:{args.port}/memory", flush=True)
        raise SystemExit(main(["--db", str(db), "--session", SESSION, "web", "--port", str(args.port)]))
