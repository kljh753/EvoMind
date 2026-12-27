import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event
from types import SimpleNamespace

import pytest

from benchmarks.run_memory_text_retrieval import DATASET, seed_corpus
from evomind.core import retrieval, semantic
from evomind.memory import history, policy
from evomind.memory.center import change_memory, set_mode
from evomind.storage.store import open_store


def test_warm_ranking_reuses_terms_with_exact_tie_order_and_corpus_statistics(monkeypatch):
    index = retrieval.SearchIndex()
    docs = [(4, "数据库选型", "SQLite 默认"), (3, "数据库选型", "SQLite 默认"),
            (2, "localRoot", "路径"), (1, "分析", "SQLite 报告")]
    calls = []
    original = retrieval.tokens

    def count(text):
        calls.append(text)
        yield from original(text)

    monkeypatch.setattr(retrieval, "tokens", count)
    for method in ("bm25", "hybrid", "embedding"):
        first = retrieval.rank_text("SQLite", docs, method=method, index=index)
        assert first.index(4) < first.index(3)
        calls.clear()
        retrieval.rank_text("local_root", docs, method=method, index=index)
        assert calls == ["local_root"]
        calls.clear()
        added = [(5, "发布", "SQLite 测试"), *docs]
        actual = retrieval.rank_text("测试", added, method=method, index=index)
        assert calls == ["测试", "发布", "SQLite 测试"]
        assert actual == retrieval.rank_text("测试", added, method=method)
        for snapshot in (added[::-1], docs[1:], docs, [(4, "新主题", "新内容"), *docs[1:]]):
            for query in ("SQLite", "数据库选型", "local_root", "新内容", "无关"):
                expected = retrieval.rank_text(query, snapshot, method=method)
                assert retrieval.rank_text(query, snapshot, method=method, index=index) == expected


def test_sparse_and_dense_rows_and_capacity_fallback(monkeypatch):
    docs = [(i, f"unit{i}", f"item{i}") for i in range(5)]
    docs += [(100+i, "shared", str(i)) for i in range(20)]
    index = retrieval.SearchIndex()
    for query in ("unit4", "shared", "item2"):
        assert retrieval.rank_text(query, docs, index=index) == retrieval.rank_text(query, docs)
    assert list(index.current.centroids[0][0]) == [0]
    assert index.current.centroids[100][0] is None
    # Run out of packed storage mid-corpus. A relevant later row must still win.
    monkeypatch.setattr(retrieval, "_CENTROID_BYTES", 20)
    index.discard()
    for query in ("shared", "unit4", "item1"):
        assert retrieval.rank_text(query, docs, index=index) == retrieval.rank_text(query, docs)
    assert list(index.current.centroids) == [0, 1]
    big = [(i, "word" + str(i), "") for i in range(4097)]
    assert retrieval.rank_text("word999", big, index=index) == retrieval.rank_text("word999", big)
    assert index.prepare({0: ("title", "x"*262145)}, scope=None) is None

    def no_space(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(index, "prepare", no_space)
    assert retrieval.rank_text("shared", docs, index=index) == retrieval.rank_text("shared", docs)


def test_live_index_checks_scope_condition_expiry_correction_and_removal(tmp_path, monkeypatch):
    monkeypatch.delenv("EVOMIND_EMBEDDING_DIR", raising=False)
    data = json.loads(DATASET.read_bytes())
    now = datetime.fromisoformat(data["seed_at"])
    path = tmp_path / "old.db"
    shared = retrieval.SearchIndexes()
    with open_store(path, clock=lambda: now, indexes=shared) as store:
        corpus = seed_corpus(store, data)
        set_mode(store, "review", "combined")
        now = datetime.fromisoformat(data["as_of"])
        store.remember("atlas", "临时项目", "鲜红", "preference",
                       valid_until=(now + timedelta(hours=1)).isoformat())
        assert policy.consolidate(store)
        policy.precompute(store)
        before = shared.memory.current
        assert before and not store.db.in_transaction

    with open_store(path, clock=lambda: now, indexes=shared) as store:
        def lookup(query, session="atlas-reader"):
            tool = policy.MemoryReader(store, session, 4096).registry()["memory_search"]
            return {item["id"]: item["value"] for item in tool.handler(query=query)["items"]}

        assert "鲜红" in lookup("临时项目").values()
        assert shared.memory.current is before
        for case in data["cases"]:
            ids = lookup(case["query"], case["session"])
            assert not set(ids).intersection(corpus[x]["version"] for x in case.get("excluded", []))
        now += timedelta(hours=1)
        assert "鲜红" not in lookup("临时项目").values()
        key = corpus["atlas-db"]["version"]
        assert lookup("数据库选型")[key] == "SQLite"
        change_memory(store, "atlas", dict(action="correct", topic="数据库选型", version=key, value="新引擎"))
        new = lookup("数据库选型")
        assert key not in new and "新引擎" in new.values()
        version = next(k for k, v in new.items() if v == "新引擎")
        for action in ("disable", "restore", "forget"):
            change_memory(store, "atlas", dict(action=action, topic="数据库选型", version=version))
            assert shared.memory.current is None
            assert (version in lookup("数据库选型")) == (action == "restore")
        assert "DuckDB" in lookup("数据库选型", "birch").values()
        set_mode(store, "off")
        assert shared.memory.current is None
        policy.precompute(store)
        assert shared.memory.current is None
    with open_store(path) as clean:
        assert clean.indexes.memory.current is None


def test_same_ids_after_rollback_or_external_update_cannot_reuse_old_text(tmp_path):
    path = tmp_path / "notes.db"
    with open_store(path) as store:
        def find(text):
            return policy.search_current(store, text, method="hybrid", scope="s")

        store.db.execute("BEGIN")
        original = store._append("s", "memory", "old", "secret", "fact")
        assert find("secret")
        store.db.rollback()
        assert store.remember("s", "new", "public", "fact") == original
        assert not find("secret") and find("public")
        with open_store(path) as writer:
            writer.forget("new")
        assert not find("public")


class BatchModel(semantic.LocalEncoder):
    """Run the real batching and pooling code with a batch-dependent offline test double."""

    def __init__(self):
        self.np = pytest.importorskip("numpy")
        self.inputs = {"input_ids", "attention_mask"}
        self.tokenizer = SimpleNamespace(encode_batch=self.encode_batch)
        self.session = self
        self.calls = []

    @staticmethod
    def encode_batch(texts):
        return [SimpleNamespace(ids=list(data), attention_mask=[1] * len(data))
                for data in (text.encode() for text in texts)]

    def run(self, _, data):
        ids = data["input_ids"]
        self.calls.append(len(ids))
        other = self.np.full_like(ids, ids.sum() % 79 + 1)
        return [self.np.stack((ids, other), axis=2).astype("float32")]


def test_quantized_batches_reuse_only_unchanged_ordered_inputs():
    model = BatchModel()
    index = retrieval.SearchIndex()
    docs = [(i, "a", f"{i:03d}") for i in range(50)]

    def compare(rows, count):
        model.calls.clear()
        selected = retrieval.rank_text("hello", rows, encoder=model, index=index)
        assert sum(model.calls[:-1]) == count and model.calls[-1] == 1
        assert selected == retrieval.rank_text("hello", rows, encoder=model)
        model.np.testing.assert_array_equal(index.current.encoded.matrix, model.encode(retrieval._passages(
            {k: (a, b) for k, a, b in rows})))

    compare(docs, 50)
    compare(docs, 0)
    docs[3] = (3, "a", "777")
    compare(docs, 24)
    compare(docs + [(50, "a", "last and longer")], 3)
    compare([(51, "", "x"), *docs], 51)
    compare(docs[::-1], 50)
    model = BatchModel()
    compare(docs[::-1], 50)


def test_model_batches_include_padding_and_attention_masks():
    model = BatchModel()
    texts = ["aa"] * 24 + ["bb"]
    first = model.prepare(texts)
    model.calls.clear()

    def padded(batch):
        n = max(map(len, batch))
        return [SimpleNamespace(ids=list(x.encode()) + [0] * (n - len(x)),
                                attention_mask=[1] * len(x) + [0] * (n - len(x))) for x in batch]

    model.tokenizer.encode_batch = padded
    texts[-1] = "a longer last row"
    second = model.prepare(texts, first)
    assert model.calls == [24, 1]
    model.np.testing.assert_array_equal(second.matrix, model.encode(texts))

    def masked(batch):
        rows = padded(batch)
        rows[0].attention_mask[1] = 0
        return rows

    model.tokenizer.encode_batch = masked
    model.calls.clear()
    third = model.prepare(texts, second)
    assert model.calls == [24]
    model.np.testing.assert_array_equal(third.matrix, model.encode(texts))


def test_local_model_reload_when_tokenizer_or_weights_change(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOMIND_EMBEDDING_DIR", str(tmp_path))
    monkeypatch.setattr(semantic, "LocalEncoder", lambda directory: object())
    weights, tokenizer = tmp_path / "model.onnx", tmp_path / "tokenizer.json"
    weights.write_bytes(b"fake")
    tokenizer.write_bytes(b"fake")
    first = semantic.configured_encoder()
    assert semantic.configured_encoder() is first
    tokenizer.write_bytes(b"new tokenizer")
    second = semantic.configured_encoder()
    assert first is not second
    weights.write_bytes(b"new weights")
    assert semantic.configured_encoder() is not second
    semantic._load.cache_clear()


def test_interrupted_build_keeps_last_good_index_and_retries(tmp_path, monkeypatch):
    model = BatchModel()
    monkeypatch.setattr(policy, "configured_encoder", lambda: model)
    with open_store(tmp_path / "warm.db") as store:
        set_mode(store, "review", "combined")
        store.remember("a", "topic", "first", "fact")
        policy.precompute(store)
        index = store.indexes.memory
        first = index.current
        assert first.encoded.matrix.shape[0] == 1 and not store.db.in_transaction
        model.calls.clear()
        assert policy.MemoryReader(store, "a", 4096).search("topic")["items"]
        assert model.calls == [1] and index.current is first
        with pytest.raises(InterruptedError):
            index.prepare({2: ("topic", "second")}, scope="workspace", encoder=model, cancelled=lambda: True)
        assert index.current is first
        store.remember("a", "topic", "second", "fact")
        policy.precompute(store)
        assert index.current is not first


def test_shared_encoder_never_retains_a_query_or_revoked_history(tmp_path, monkeypatch):
    model = BatchModel()
    monkeypatch.setattr(history, "configured_encoder", lambda: model)
    monkeypatch.setattr(policy, "configured_encoder", lambda: model)
    data = json.loads(DATASET.read_bytes())
    now = datetime.fromisoformat(data["seed_at"])
    with open_store(tmp_path / "history.db", clock=lambda: now) as store:
        seed_corpus(store, data)
        set_mode(store, "review", "combined")

        def find():
            return history.HistoryReader(store, 4096, "atlas-reader").search("SQLite")["items"]

        assert find()
        first = store.indexes.history.current
        assert first and store.indexes.memory.current is None
        model.calls.clear()
        assert find() and model.calls == [1]
        assert store.indexes.history.current is first
        policy.MemoryReader(store, "atlas-reader", 4096).search("SQLite")
        assert store.indexes.memory.current is not first
        history.change_access(store, "atlas", "revoke")
        assert not find()
        assert store.indexes.history.current is store.indexes.memory.current is None


def test_concurrent_preparation_is_shared_and_cannot_republish_after_clear(monkeypatch):
    indexes = retrieval.SearchIndexes()
    slot = indexes.memory
    started, release = Event(), Event()
    prepare = retrieval._Corpus.prepare_sparse
    calls = []

    def waiting(corpus):
        calls.append(1)
        started.set()
        assert release.wait(5)
        prepare(corpus)

    monkeypatch.setattr(retrieval._Corpus, "prepare_sparse", waiting)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(slot.prepare, {1: ("test", "value")}, scope="a")
        assert started.wait(3)
        second = pool.submit(slot.prepare, {1: ("test", "value")}, scope="a")
        indexes.clear()
        release.set()
        assert first.result() is second.result()
    assert len(calls) == 1 and indexes.memory.current is None


def test_slow_warmup_does_not_block_or_replace_another_scope(monkeypatch):
    slot = retrieval.SearchIndex()
    started, release = Event(), Event()
    prepare = retrieval._Corpus.prepare_sparse

    def waiting(corpus):
        if 1 in corpus.terms:
            started.set()
            assert release.wait(5)
        prepare(corpus)

    monkeypatch.setattr(retrieval._Corpus, "prepare_sparse", waiting)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(slot.prepare, {1: ("test", "a")}, scope="a")
        assert started.wait(3)
        try:
            second = pool.submit(slot.prepare, {2: ("test", "b")}, scope="b")
            assert second.result(timeout=3) is slot.current
        finally:
            release.set()
        assert first.result() is not slot.current
    assert slot.scope == "b" and list(slot.current.terms) == [2]
