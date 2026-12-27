"""Time local, authorized lookups in a fresh synthetic database. No network or LLM."""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sqlite3
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from evomind.core import retrieval, semantic
from evomind.memory import policy
from evomind.memory.center import set_mode
from evomind.storage.store import open_store
from run_memory_text_retrieval import seed_corpus


# Same ten queries at all sizes. Repeated topics with distinct project codes
# deliberately exercise common terms and the sparse model's shared axes.
EXAMPLES = [
    ("数据库选型", "使用 SQLite，定期导出只读副本。", "fact"),
    ("周报接收时间", "周五下午五点，在复盘会结束后发送。", "preference"),
    ("部署前验证", "先检查配置文件，再跑全部离线测试。", "experience"),
    ("组会地点", "科研楼三层，东侧研讨室。", "fact"),
    ("演示文稿格式", "用中文标题和白色背景，图表保留原始比例。", "preference"),
    ("日志归档", "保留最近两周的运行记录，按日期压缩。", "experience"),
    ("实验数据导出", "需要使用 UTF-8，首行附字段名称。", "preference"),
    ("基线模型", "选用之前评审过的小型英语句向量模型。", "fact"),
    ("故障恢复流程", "先用最近的备份恢复，然后核对版本号。", "experience"),
    ("评审截止日期", "暂定在十二月最后一个工作日。", "fact"),
    ("搜索页配色", "主色使用深绿色，禁用项用浅灰色。", "preference"),
    ("差旅报销", "按城市整理电子发票并计算总金额。", "experience"),
    ("权限复核", "如有团队成员退出，重新核对授权列表。", "experience"),
    ("训练数据来源", "只使用公开的英文问答语料。", "fact"),
    ("开发环境", "以 Python 3.13 作为当前运行环境。", "fact"),
    ("文献引用规则", "保留原始论文链接和对应的页码。", "preference"),
    ("附件命名", "使用日期和短标题，不附项目成员姓名。", "preference"),
    ("交付目录", "上传最终的 PDF 和演示脚本。", "fact"),
    ("工具异常处理", "遇到超时先确认上次操作结果。", "experience"),
    ("样本过滤", "检查所有字段并剔除重复编号。", "experience"),
]


def note(i):
    title, value, kind = EXAMPLES[i % len(EXAMPLES)]
    topic = f"p{i // len(EXAMPLES):03d} {title}"
    return dict(id=str(i), type=kind, topic=topic, value=value, quote=topic + "，" + value,
                evidence_ref=dict(kind="user", session="writer", turn_id=f"t{i}"))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class CountRows:
    def __init__(self, session):
        self.session = session
        self.rows = 0

    def run(self, outputs, inputs):
        self.rows += len(inputs["input_ids"])
        return self.session.run(outputs, inputs)


def measure(store, args, counter):
    def lookup(query):
        if args.bm25:
            return policy.search_current(store, query, method="bm25", scope="reader")
        reader = policy.MemoryReader(store, "reader", 4096, history_access=True)
        result = reader.registry()["memory_search"].handler(query=query)
        assert result.get("retriever") == "hybrid"
        return result["items"]

    def timed(queries):
        times, answers = [], []
        encoded = counter.rows
        cpu = process_time_ns()
        for query in queries:
            start = perf_counter_ns()
            items = lookup(query)
            times.append((perf_counter_ns() - start) / 1e6)
            answers.append(items)
        cpu_ms = (process_time_ns() - cpu) / 1e6
        return dict(ms=times, median_ms=median(times), p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                    cpu_ms=cpu_ms, encoded_rows=counter.rows-encoded, sha256=digest(answers),
                    top_ids=[[r["id"] for r in rows] for rows in answers])

    queries = [f"请问{note(i)['topic']}是什么？" for i in range(10)]
    gc.collect()
    if args.allocations:
        tracemalloc.start()
    result = {"first": timed(queries[:1]), "warm": timed(queries[:1] if args.allocations else queries * args.passes)}
    if args.allocations:
        gc.collect()
        result["retained_bytes"], result["peak_bytes"] = tracemalloc.get_traced_memory()
    original = note(0)
    # The oldest note moves to the front. Editing it again leaves its position
    # unchanged, so we can distinguish batch shifts from a local replacement.
    for stage, word in (("after_edit", "加密"), ("edit_latest", "备份")):
        start = perf_counter_ns()
        version = store.remember("writer", original["topic"], original["value"].replace("只读", word), "fact")
        elapsed = (perf_counter_ns() - start) / 1e6
        result[stage] = timed(queries[:1])
        result[stage]["write_ms"] = elapsed
        result[stage]["edit_hit"] = version in result[stage]["top_ids"][0]
    result["reused"] = timed(queries[:1])
    assert result["edit_latest"]["sha256"] == result["reused"]["sha256"]
    if args.allocations:
        result["peak_including_edit_bytes"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--size", type=int, default=100)
    cli.add_argument("--passes", type=int, default=1)
    cli.add_argument("--allocations", action="store_true", help="Separate tracemalloc run, not for timing")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--encoder-dir", type=Path, help="Optional existing local ONNX directory")
    mode.add_argument("--bm25", action="store_true", help="Only search_current with BM25, no memory tool")
    args = cli.parse_args()
    if args.size < 10 or args.passes < 1:
        cli.error("Use at least ten memories and one pass")
    os.environ["EVOMIND_EMBEDDING_DIR"] = str(args.encoder_dir or "")
    start = perf_counter_ns()
    encoder = semantic.configured_encoder()
    load_ms = (perf_counter_ns() - start) / 1e6
    counter = CountRows(encoder.session if encoder else None)
    if encoder:
        encoder.session = counter
    fixture = dict(projects={"synthetic": ["writer", "reader"]}, grant_sessions=[], revoke_sessions=[],
                   memories=[note(i) for i in range(args.size)])
    now = datetime(2026, 12, 1, tzinfo=UTC)
    with TemporaryDirectory(prefix="evo-search-") as folder:
        path = Path(folder) / "bench.sqlite3"
        with open_store(path, clock=lambda: now) as store:
            seed_corpus(store, fixture)
            set_mode(store, "review", "combined")
        with open_store(path, clock=lambda: now) as store:
            assert len(store.current(agent_use=True, scope="reader")) == args.size
            result = measure(store, args, counter)
        result["db_bytes"] = path.stat().st_size
    result.update(size=args.size, passes=args.passes, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                  method="bm25" if args.bm25 else "onnx" if encoder else "sparse", model_load_ms=load_ms,
                  dataset_sha256=digest(fixture), llm_calls=0, allocations=args.allocations)
    paths = [Path(m.__file__) for m in (retrieval, semantic, policy)] + [Path(__file__)]
    if encoder:
        paths += [args.encoder_dir / file for file in ("model.onnx", "tokenizer.json")]
    result["files"] = {}
    for path in paths:
        with path.open("rb") as stream:
            result["files"][path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
