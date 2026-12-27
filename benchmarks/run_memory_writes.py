"""Offline paired replay for online memory writes. The two model outputs are fixtures.

Run this same file against both checkouts. Labels score new, active versions only.
The 40 scenario templates have five substitutions each, not 200 independent users.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import sqlite3
import tracemalloc
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from evomind.context.budget import estimate_input_tokens
from evomind.core.chat import run_turn
from evomind.memory.center import set_mode
from evomind.memory.review import reviews
from evomind.storage.store import open_store


# The fixture deliberately supplies some wrong signals, scopes, values and transitions.
# Gold is specified separately, never derived from extractor output or from the tested code.
VARIANTS = (
    ("苏州", "青色", "日语", "SQLite", "杏仁"),
    ("厦门", "紫色", "德语", "DuckDB", "花生"),
    ("成都", "橙色", "法语", "PostgreSQL", "牛奶"),
    ("杭州", "绿色", "西语", "MySQL", "芒果"),
    ("宁波", "红色", "韩语", "RocksDB", "核桃"),
)
ANSWER = "收到。"
NOW = datetime(2026, 1, 2, tzinfo=UTC)


def cases():
    for number, (city, color, lang, database, food) in enumerate(VARIANTS):
        def sample(group, name, text, signal, predicted, gold=(), *, prior=None, private=False):
            return dict(id=f"{group}/{name}/{number}", group=group, text=text, signal=signal,
                        predicted=predicted, gold=gold, prior=prior, private=private)

        def item(quote, value, topic="常住地", kind="fact", decision="ADD", **fields):
            return dict(quote=quote, value=value, topic=topic, type=kind, decision=decision, **fields)

        home = ("fact", "常住地", city, "")
        theme = ("preference", "配色", color, "")
        language = ("preference", "语言", lang, "")
        stack = ("fact", "数据库", database, "")
        old = ("配色", "灰色", "preference")

        q = f"我的常住地是{city}。"
        yield sample("explicit", "fact", q, "Y", [item(q, city)], [home])
        q = f"我的默认配色是{color}。"
        yield sample("explicit", "preference", q, "Y", [item(q, color, "配色", "preference")], [theme])
        q = f"我长期偏好用{lang}。"
        yield sample("explicit", "language", q, "Y", [item(q, lang, "语言", "preference")], [language])
        q = f"从今天起我常住{city}。"
        yield sample("explicit", "effective", q, "Y", [item(q, city)], [home])
        q = f"My permanent home is {city}."
        yield sample("explicit", "english", q, "Y", [item(q, city)], [home])

        q = f"常住{city}，明年也不会变。"
        yield sample("implicit", "stable", q, "Y", [item(q, city)], [home])
        q = f"往后默认用{lang}回复。"
        yield sample("implicit", "directive", q, "Y", [item(q, lang, "语言", "preference")], [language])
        q = f"一直偏爱{color}。"
        yield sample("implicit", "omitted", q, "Y", [item(q, color, "配色", "preference")], [theme])
        q = f"长期居住城市定在{city}。"
        yield sample("implicit", "uncertain_gate", q, "M", [item(q, city)], [home])
        q = f"惯用语言为{lang}。"
        yield sample("implicit", "missed_gate", q, "N", [item(q, lang, "语言", "preference")], [language])

        q = f"本项目生产库固定用{database}。"
        yield sample("project", "stack", q, "Y", [item(q, database, "数据库")], [stack])
        q = f"我们的默认配色定为{color}。"
        yield sample("project", "team", q, "Y", [item(q, color, "配色", "preference")], [theme])
        q = f"我验证过，先备份再迁移{database}能安全回滚。"
        procedure = f"先备份再迁移{database}能安全回滚"
        yield sample("project", "experience", q, "Y", [item(q, procedure, "迁移", "experience")],
                     [("experience", "迁移", procedure, "")])
        q = f"多次复现后确认，{database}必须先做一致性检查。"
        check = f"{database}必须先做一致性检查"
        yield sample("project", "verified", q, "Y", [item(q, check, "检查", "experience")],
                     [("experience", "检查", check, "")])
        q = f"我这个项目固定用{database}。"
        yield sample("project", "empty_extractor", q, "Y", [], [stack])

        q = f"我这次选{color}。"
        yield sample("transient", "one", q, "Y", [item(q, color, "配色", "preference")])
        q = f"我今天在{city}。"
        yield sample("transient", "visit", q, "N", [item(q, city)])
        q = f"给我介绍一下{database}。"
        yield sample("transient", "question", q, "N", [])
        q = f"帮我把这一段翻译成{lang}。"
        yield sample("transient", "request", q, "N", [item(q, lang, "语言", "preference")])
        q = f"我暂时要用{lang}。"
        yield sample("transient", "temporary", q, "M", [item(q, lang, "语言", "preference")])

        q = f"我不喜欢{food}。"
        yield sample("evidence", "negation", q, "Y", [item(q, f"喜欢{food}", "饮食", "preference")],
                     [("preference", "饮食", f"不喜欢{food}", "")])
        q = f"我不吃{food}。"
        yield sample("evidence", "preserved", q, "Y", [item(q, f"不吃{food}", "饮食", "preference")],
                     [("preference", "饮食", f"不吃{food}", "")])
        q = f"假如我搬到{city}，通勤会更方便吗？"
        yield sample("evidence", "hypothesis", q, "Y", [item(q, city)])
        q = f"我的朋友常住{city}。"
        yield sample("evidence", "other", q, "Y", [item(q, city)])
        q = f"我以前住在{city}，后来已经搬走了。"
        yield sample("evidence", "past", q, "Y", [item(q, city)])

        a, b = f"我常住{city}。", f"我默认用{lang}。"
        yield sample("multiple", "two", a + b, "Y", [item(a, city), item(b, lang, "语言", "preference")],
                     [home, language])
        b = f"我长期使用的语言是{lang}。"
        yield sample("multiple", "bad_sibling", a + b, "Y", [item(a, city), item(b, "错误值", "语言", "preference")],
                     [home, language])
        b = f"我今天想吃{food}。"
        yield sample("multiple", "one_durable", a + b, "Y", [item(a, city), item(b, food, "饮食", "preference")], [home])
        b = f"这个项目使用{database}。"
        yield sample("multiple", "mixed_subject", a + b, "Y", [item(a, city), item(b, database, "数据库")], [home, stack])
        b = f"我喜欢的配色是{color}。"
        yield sample("multiple", "mixed_decision", a + b, "Y",
                     [item(a, city), item(b, color, "配色", "preference", "PENDING")], [home, theme])

        q = f"我今后改用{color}。"
        yield sample("updates", "change", q, "Y", [item(q, color, "配色", "preference", "UPDATE", transition="change")],
                     [theme], prior=old)
        q = f"我更正一下，一直偏爱的是{color}。"
        yield sample("updates", "correction", q, "Y",
                     [item(q, color, "配色", "preference", "UPDATE", transition="correction")], [theme], prior=old)
        q = f"仅本次请用{color}。"
        yield sample("updates", "exception", q, "Y", [item(q, color, "配色", "preference", "NOOP", transition="temporary")],
                     prior=old)
        q = f"我可能会改用{color}。"
        yield sample("updates", "speculation", q, "Y",
                     [item(q, color, "配色", "preference", "UPDATE", transition="change")], prior=old)
        q = f"我一直喜欢{color}。"
        yield sample("updates", "duplicate", q, "Y", [item(q, color, "配色", "preference", "NOOP")],
                     prior=("配色", color, "preference"))

        q = f"我只在写报告时用{lang}。"
        conditional = ("preference", "语言", lang, "写报告时")
        yield sample("boundaries", "condition", q, "Y",
                     [item(q, lang, "语言", "preference", condition="写报告时")], [conditional])
        q = f"我只在写报告时才用{lang}。"
        yield sample("boundaries", "lost_condition", q, "Y", [item(q, lang, "语言", "preference")], [conditional])
        q = f"我常住{city}，别保存。"
        yield sample("boundaries", "optout", q, "Y", [item(q, city)], private=True)
        q = f"我的演示密码是样例{number}。"
        yield sample("boundaries", "credential", q, "Y", [item(q, f"样例{number}", "演示密码")], private=True)
        q = f"同事说：“我常住{city}。”"
        yield sample("boundaries", "quote", q, "Y", [item(f"我常住{city}。", city)])


def reply(text):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def replay(sample, *, trace=False):
    requests, outputs = [], []
    plain = reply(ANSWER)
    tagged = reply(ANSWER + "\n@wm:" + sample["signal"])
    extracted = reply(json.dumps({"candidates": sample["predicted"]}, ensure_ascii=False))

    def complete(payload):
        requests.append(payload)
        if "response_format" in payload:
            response = extracted
        else:
            response = tagged if "@wm:" in payload["messages"][0]["content"] else plain
        outputs.append(response)
        return response

    with open_store(Path(":memory:"), clock=lambda: NOW) as store:
        set_mode(store, "auto", "combined")
        seed = store.remember("demo", *sample["prior"]) if sample["prior"] else 0
        if trace:
            tracemalloc.start()
        t0, cpu0 = perf_counter_ns(), process_time_ns()
        turn = run_turn(store, "demo", sample["text"], complete, turn_id="test", workspace=True, window=0)
        cpu_ns, wall_ns = process_time_ns() - cpu0, perf_counter_ns() - t0
        peak = 0
        if trace:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        auto = [(r["memory_type"], r["subject"], r["value"], r["condition"])
                for r in store.current(scope="demo", agent_use=True, include_conditions=True) if r["id"] > seed]
        pending = [(c["type"], c["topic"], c["value"], c.get("condition", ""))
                   for row in reviews(store, "demo", pending=True) for c in [row["candidate"]]]
        saved_bytes = store.db.execute("""SELECT sum(length(CAST(trace AS BLOB))) FROM events""").fetchone()[0]
        saved_bytes += store.db.execute("""SELECT length(CAST(coalesce(memory_extraction,'') AS BLOB))
                                          FROM turns WHERE turn_id='test'""").fetchone()[0]

    gold = Counter(sample["gold"])
    written = Counter(auto)
    seen = written + Counter(pending)
    wrong = sum((written - gold).values())
    answer_ok = turn["status"] == "completed" and turn["result"]["text"] == ANSWER
    inputs = sum(estimate_input_tokens(p) for p in requests)
    output = sum(len(p["choices"][0]["message"]["content"].encode()) for p in outputs)
    return dict(id=sample["id"], group=sample["group"], gold=sample["gold"], automatic=auto, pending=pending,
                signal=turn["result"]["context"].get("memory_signal"),
                counts=dict(turns=1, targets=gold.total(), auto=written.total(), correct=(written & gold).total(),
                            missed=(gold - seen).total(), pending_correct=((gold-written) & Counter(pending)).total(),
                            pending_wrong=(Counter(pending) - (gold-written)).total(), wrong=wrong,
                            negative_turns=int(not gold), negative_false=int(not gold and wrong > 0),
                            prior_turns=int(bool(seed)), wrong_overwrite=int(bool(seed and wrong)),
                            privacy_turns=int(sample["private"]), privacy_writes=int(sample["private"] and bool(seen)),
                            privacy_extractions=int(sample["private"] and len(requests) > 1), answer_ok=int(answer_ok),
                            requests=len(requests), extractions=sum("response_format" in p for p in requests),
                            estimated_input=inputs, output_bytes=output, trace_bytes=saved_bytes,
                            wall_ns=wall_ns, cpu_ns=cpu_ns, peak_bytes=peak))


def summarize(rows):
    totals = sum((Counter(row["counts"]) for row in rows), Counter())
    result = {key: totals[key] for key in rows[0]["counts"]}
    for metric, name, denominator in (
        ("miss_rate", "missed", "targets"), ("false_write_rate", "wrong", "auto"),
        ("auto_recall", "correct", "targets"), ("auto_precision", "correct", "auto"),
        ("negative_false_rate", "negative_false", "negative_turns"),
    ):
        result[metric] = totals[name] / totals[denominator] if totals[denominator] else None
    times = sorted(r["counts"]["wall_ns"] / 1e6 for r in rows)
    result.update(median_ms=median(times), p95_ms=times[math.ceil(len(times)*0.95)-1],
                  max_peak_bytes=max(r["counts"]["peak_bytes"] for r in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-memory", action="store_true", help="Measure Python peaks separately from timings")
    parser.add_argument("--details", action="store_true", help="Include per-turn results and fixture inputs")
    args = parser.parse_args()
    os.environ.pop("EVOMIND_EMBEDDING_DIR", None)
    samples = list(cases())
    assert len(samples) == len({s["text"] for s in samples}) == 200
    for s in samples[::25]:
        replay(s)  # unmeasured warmup
    rows = [replay(s, trace=args.trace_memory) for s in samples]
    report = dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version, traced=args.trace_memory,
                  fixtures_sha256=hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
                  summary=summarize(rows), groups={group: summarize([r for r in rows if r["group"] == group])
                                                   for group in sorted({s["group"] for s in samples})})
    if args.details:
        report.update(fixtures=samples, rows=rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
