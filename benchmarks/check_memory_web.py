"""Run two synthetic Web turns using local replay and a temporary database."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from uuid import uuid4

from evomind.storage.store import open_store

QUESTIONS = ["露和霜在物态上有什么区别？", "依据之前确定的标记，怎样分辨雨棚入口和营房入口？"]

# The Windows venv launcher may exit before its server child closes SQLite.
# Closing the pipe tells the server process itself to exit.
SERVER = """
import os
import sys
from threading import Thread
from evomind.__main__ import main

def exit_on_eof():
    sys.stdin.read()
    os._exit(0)

Thread(target=exit_on_eof, daemon=True).start()
raise SystemExit(main())
"""


def post(url, path, data):
    req = Request(url + path, json.dumps(data).encode(), headers={"Content-Type":"application/json", "Origin":url})
    with urlopen(req, timeout=300) as res:
        return json.load(res)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="可选结果 JSON 路径")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        db = directory / "synthetic.db"
        with open_store(db) as store:
            for topic, value in [("雨棚入口","青瓷风铃"),("雨棚日期","周三"),("营房入口","木雕燕子")]:
                store.remember(topic, topic, value, "fact")
        final = {"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"离线接线验证"}}]}
        calls = [dict(id=str(i), type="function", function=dict(name="memory_search",
                 arguments=json.dumps({"query":q}))) for i,q in enumerate(["雨棚入口","营房入口"])]
        replay = directory / "replay.json"
        replay.write_text(json.dumps([final, {"choices":[{"finish_reason":"tool_calls","message":{
            "role":"assistant","tool_calls":calls}}]}, final]), encoding="utf8")
        options = ["--replay",str(replay)]
        command = [sys.executable,"-X","utf8","-c",SERVER,"--db",str(db),"web","--port","0",
                   "--profile","general","--history-bytes","4096",*options]
        records = []
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf8") as process:
            try:
                url = process.stdout.readline().strip().split()[-1].rstrip("/")
                post(url,"/api/memory/settings",dict(session="验收",mode="review",strategy="adaptive-exact"))
                for i, question in enumerate(QUESTIONS):
                    turn = str(uuid4())
                    session = f"新会话{i}"
                    post(url,"/api/turn",dict(session=session, turn_id=turn, text=question))
                    with open_store(db) as store:
                        saved = store.turn(session,turn)
                    records.append(dict(question=question, result=saved["result"]))
            finally:
                process.stdin.close()
                process.wait(timeout=10)
        stops = [r["result"]["stop_reason"] for r in records]
        if stops != ["final_answer", "final_answer"]:
            raise RuntimeError(f"Unexpected stop reasons: {stops}")
        calls = records[1]["result"]["history"]
        topics = {item["topic"] for call in calls for item in call["reply"]["result"].get("items", [])}
        if len(calls) != 2 or not {"雨棚入口", "营房入口"}.issubset(topics):
            raise RuntimeError("The paired memory tools did not retrieve both synthetic records.")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(transport="dry", records=records),
                ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print("dry", stops)



if __name__ == "__main__":
    main()
