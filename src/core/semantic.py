"""Optional offline sentence encoder. No model downloads or text storage."""

import hashlib
import json
import os
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from threading import Lock


@dataclass(frozen=True)
class EncodedDocuments:
    """Original row order, plus the positions of each exact quantization batch."""

    matrix: object
    batches: dict


class LocalEncoder:
    """BERT-style token states, mask-aware mean pooling and cosine similarity."""

    def __init__(self, directory):
        directory = Path(directory)
        if not all((directory / name).is_file() for name in ("tokenizer.json", "model.onnx")):
            raise ValueError("本地语义模型目录需要 tokenizer.json 和 model.onnx。")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValueError("本地语义检索需要安装 evomind[semantic]。") from exc
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs <= {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError("需要兼容 BERT 的 ONNX 输入。")

    def encode(self, texts, *, previous=None, batches=None, cancelled=None):
        np = self.np
        encoded = self.tokenizer.encode_batch(texts)
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i].ids))
        result = [None] * len(order)
        for start in range(0, len(order), 24):
            if cancelled and cancelled():
                raise InterruptedError("预计算已取消")
            batch = order[start:start + 24]
            ids = np.zeros((len(batch), len(encoded[batch[-1]].ids)), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(batch):
                tokens = encoded[i].ids
                ids[row, :len(tokens)] = tokens
                mask[row, :len(tokens)] = encoded[i].attention_mask
            data = {"input_ids": ids, "attention_mask": mask}
            if batches is not None:
                # Dynamic quantization depends on batch mates. The tokenizer may
                # also pad to a length set by a different batch of this corpus.
                key = ids.shape, hashlib.sha256(ids).digest(), hashlib.sha256(mask).digest()
                batches[key] = batch
                if previous is not None and key in previous.batches:
                    for i, old in zip(batch, previous.batches[key], strict=True):
                        result[i] = previous.matrix[old]
                    continue
            if "token_type_ids" in self.inputs:
                data["token_type_ids"] = np.zeros_like(ids)
            states = self.session.run(None, data)[0]
            if states.ndim != 3:
                raise ValueError("本地语义模型需要输出每个 Token 的隐藏状态。")
            # Dividing the sum by the valid length cancels under L2 normalization.
            vectors = np.einsum("btd,bt->bd", states, mask.astype(states.dtype))
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
            for i, vector in zip(batch, vectors):
                result[i] = vector
        return np.asarray(result)

    def prepare(self, texts, previous=None, *, cancelled=None):
        batches = {}
        matrix = self.encode(texts, previous=previous, batches=batches, cancelled=cancelled)
        return EncodedDocuments(matrix, batches)

    def __call__(self, query, texts):
        return (self.encode(texts) @ self.encode([query])[0]).tolist()


class CorpusEncoder:
    """Bounded, run-local reuse for a public corpus. Never installed in live readers."""

    def __init__(self, encoder, byte_limit=96 * 1024 * 1024):
        self.encoder = encoder
        self.limit = byte_limit
        self.cache = OrderedDict()
        self.inflight = {}
        self.lock = Lock()
        self.size = self.hits = self.misses = 0

    def _vectors(self, texts):
        # Cache entire ordered blocks. Dynamic quantization can depend on batch mates.
        key = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).digest()
        with self.lock:
            if key in self.cache:
                self.hits += len(texts)
                self.cache.move_to_end(key)
                return self.cache[key]
            pending = self.inflight.get(key)
            if pending is None:
                self.inflight[key] = future = Future()
                self.misses += len(texts)
            else:
                self.hits += len(texts)
        if pending is not None:
            return pending.result()
        try:
            vectors = self.encoder.encode(texts)
            with self.lock:
                if vectors.nbytes <= self.limit:
                    while self.size + vectors.nbytes > self.limit:
                        self.size -= self.cache.popitem(last=False)[1].nbytes
                    self.cache[key] = vectors
                    self.size += vectors.nbytes
            future.set_result(vectors)
            return vectors
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.inflight[key]

    def __call__(self, query, texts):
        return (self._vectors(texts) @ self._vectors([query])[0]).tolist()

    def for_sessions(self, sessions):
        def scores(query, texts):
            q = self._vectors([query])[0]
            pairs = zip(sessions, texts, strict=True)
            for _, group in groupby(pairs, key=lambda pair: pair[0]):
                yield from (self._vectors([text for _, text in group]) @ q).tolist()
        return scores

    def stats(self):
        with self.lock:
            return dict(reused_vectors=self.hits, encoded_vectors=self.misses, resident_bytes=self.size)


_model_lock = Lock()


@lru_cache(maxsize=1)
def _load(directory, revision):
    return LocalEncoder(directory)


def configured_encoder():
    directory = os.environ.get("EVOMIND_EMBEDDING_DIR", "").strip()
    if not directory:
        return None
    root = Path(directory).resolve()
    try:
        files = [(root / name).stat() for name in ("tokenizer.json", "model.onnx")]
    except OSError as exc:
        raise ValueError("本地语义模型目录需要 tokenizer.json 和 model.onnx。") from exc
    with _model_lock:
        return _load(str(root), tuple((s.st_size, s.st_mtime_ns, s.st_ino) for s in files))
