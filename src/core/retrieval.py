"""Small-corpus ranking. Callers must pass only currently authorized documents."""

import hashlib
import math
import re
from array import array
from collections import Counter, defaultdict
from concurrent.futures import Future
from operator import mul
from threading import Lock
from weakref import ref

from evomind.core.semantic import LocalEncoder
from evomind.storage.values import normalized

_CENTROID_BYTES = 8 * 1024 * 1024


def tokens(text):
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+|[^\W_\u3400-\u9fffa-z0-9]+", normalized(text)):
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 1:
            yield from (word[i:i+2] for i in range(len(word)-1))
        else:
            yield word


def _unit(vector):
    size = math.sqrt(math.fsum(x*x for x in vector.values()))
    return {k:x/size for k,x in vector.items()} if size else {}


def _centroid(terms, embedding, weights):
    vec = {}
    for term, count in terms.items():
        weight = (1+math.log(count)) * weights.get(term,1)
        for axis, value in embedding.get(term, {}).items():
            vec[axis] = vec.get(axis, 0) + weight * value
    return _unit(vec)


def _order(scores):
    # Input order breaks ties (the caller supplies a stable newest-first order).
    return sorted((key for key in scores if scores[key] > 0), key=scores.get, reverse=True)


def _passages(rows):
    return [(title + "\n" + text).strip() for title, text in rows.values()]


class _Corpus:
    """Document features only. No queries, final rankings or source permissions."""

    def __init__(self, rows, fingerprints=None, previous=None):
        self.fingerprints = fingerprints
        self.terms = {}
        self.postings = defaultdict(list) if fingerprints is not None else None
        lengths = {}
        for key, (title, text) in rows.items():
            if previous is not None and previous.fingerprints.get(key) == fingerprints[key]:
                counts = previous.terms[key]
            else:
                heading = list(tokens(title))
                counts = Counter(heading + heading)
                counts.update(tokens(text))
            self.terms[key] = counts
            lengths[key] = sum(counts.values())
            if self.postings is not None:
                for term in counts:
                    self.postings[term].append(key)

        # A single insertion can change every IDF and length normalization.
        n = len(rows)
        avg = max(1, sum(lengths.values()) / n)
        self.norm = {k: 1.2 * (0.25 + 0.75 * length / avg) for k, length in lengths.items()}
        if self.postings is None:
            frequencies = Counter(t for counts in self.terms.values() for t in counts)
        else:
            frequencies = {t: len(p) for t, p in self.postings.items()}
        self.idf = {t: math.log1p((n-df+0.5)/(df+0.5)) for t, df in frequencies.items()}
        self.model = self.centroids = self.encoded = None

    def lexical(self, query, query_terms, rows):
        candidates = self.terms if self.postings is None else {
            key for term in query_terms for key in self.postings.get(term, ())
        }
        scores = {}
        for key, counts in self.terms.items():
            if key not in candidates:
                continue
            norm = self.norm[key]
            score = math.fsum(self.idf[t] * counts[t] * 2.2 / (counts[t] + norm)
                              for t in query_terms if t in counts)
            if score:
                title = normalized(rows[key][0])
                scores[key] = score + (2 if title and title in query else 0)
        return scores

    def embedding(self):
        # Coordinates are positions in this exact ordered, authorized snapshot.
        vectors = defaultdict(dict)
        for axis, counts in enumerate(self.terms.values()):
            for term, count in counts.items():
                vectors[term][axis] = 1 + math.log(count)
        return {t: _unit(v) for t, v in vectors.items()}

    def prepare_sparse(self):
        self.model = self.embedding()
        # A ubiquitous word can turn sparse rows into an N x N matrix. Use
        # 16-bit positions (at most 4096 documents) only when they save space.
        self.centroids = {}
        remaining = _CENTROID_BYTES
        n = len(self.terms)
        for key, counts in self.terms.items():
            v = _centroid(counts, self.model, self.idf)
            remaining -= min(len(v) * 10, n * 8)
            if remaining < 0:
                break  # Stream the remaining rows on each lookup.
            if len(v) * 10 < n * 8:
                self.centroids[key] = array("H", v), array("d", v.values())
            else:
                row = array("d", [0.0]) * n
                for axis, value in v.items():
                    row[axis] = value
                self.centroids[key] = None, row

    def similarities(self, query_terms, vectors):
        model = vectors if vectors is not None else self.model
        if model is None:
            model = self.embedding()
        q = _centroid(query_terms, model, self.idf)
        if not q:
            return
        if self.centroids:
            packed = [q.get(axis, 0.0) for axis in range(len(self.terms))]
        for key, counts in self.terms.items():
            if self.centroids and key in self.centroids:
                axes, row = self.centroids[key]
                values = packed if axes is None else map(packed.__getitem__, axes)
                yield key, math.fsum(map(mul, values, row))
            else:
                v = _centroid(counts, model, self.idf)
                yield key, math.fsum(x*v.get(axis, 0) for axis, x in q.items())


class SearchIndex:
    """One bounded, immutable-after-publication corpus per live search channel."""

    def __init__(self):
        self.lock = Lock()
        self.current = self.scope = self.encoder = self.pending = None
        self.sparse = False

    def discard(self):
        with self.lock:
            self.current = self.scope = self.encoder = self.pending = None

    def prepare(self, rows, *, scope, encoder=None, sparse=True, cancelled=None):
        if not rows or len(rows) > 4096 or sum(len(t)+len(v) for t, v in rows.values()) > 262144:
            self.discard()
            return None
        fingerprints = {k: hashlib.sha256(f"{len(t)}:{t}{v}".encode("utf-8")).digest()
                        for k, (t, v) in rows.items()}
        with self.lock:
            if cancelled and cancelled():
                raise InterruptedError("预计算已取消")
            old = self.current if self.scope == scope else None
            same_model = (encoder is None and self.encoder is None) or (
                encoder is not None and self.encoder is not None and self.encoder() is encoder)
            if (old is not None and same_model and self.sparse == sparse
                    and fingerprints == old.fingerprints and tuple(rows) == tuple(old.terms)):
                return old

            # Join an identical build, but never queue a different workspace's
            # authorized read behind a long background inference.
            key = scope, id(encoder), sparse, tuple(fingerprints.items())
            waiting = self.pending and self.pending[0] == key
            if not waiting:
                self.pending = (key, Future())
            future = self.pending[1]
        if waiting:
            return future.result()
        try:
            new = _Corpus(rows, fingerprints, old)
            retain = sum(map(len, new.terms.values())) <= 65536
            if retain and encoder is not None:
                previous = old.encoded if old is not None and same_model else None
                new.encoded = encoder.prepare(_passages(rows), previous, cancelled=cancelled)
                retain = new.encoded.matrix.nbytes <= 16 * 1024 * 1024
            elif retain and sparse:
                new.prepare_sparse()
            with self.lock:
                if self.pending and self.pending[1] is future:
                    self.encoder = ref(encoder) if encoder is not None else None
                    self.current = new if retain else None
                    self.scope, self.sparse = scope, sparse
            future.set_result(new)
            return new
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                if self.pending and self.pending[1] is future:
                    self.pending = None


class SearchIndexes:
    """Owned by a CLI workspace or shared by the connections of one Web server."""

    def __init__(self):
        self.clear()

    def clear(self):
        # Detach in-flight builders without making revocation wait on inference.
        self.memory = SearchIndex()
        self.history = SearchIndex()


def rank_text(query, documents, *, method="hybrid", k=60, limit=6, vectors=None, encoder=None,
              index=None, scope=None):
    """Rank authorized (stable ID, title, body) tuples with optional sentence similarity."""
    if method not in ("bm25","embedding","hybrid") or k < 0 or limit < 1:
        raise ValueError("检索策略或排序参数无效。")
    query_terms = Counter(tokens(query))
    if not query_terms:
        return []
    rows = {key: (title, text) for key, title, text in documents}
    if not rows:
        if index is not None:
            index.discard()
        return []
    corpus = None
    if index is not None and vectors is None and (encoder is None or isinstance(encoder, LocalEncoder)):
        try:
            corpus = index.prepare(rows, scope=scope, encoder=encoder if method != "bm25" else None,
                                   sparse=method != "bm25" and encoder is None)
        except MemoryError:
            # Retry without retaining document vectors. Never drop a retrieval channel.
            corpus = None
    if corpus is None:
        corpus = _Corpus(rows)
    lexical, dense = {}, {}
    if method != "embedding":
        lexical = corpus.lexical(normalized(query), query_terms, rows)
    if method != "bm25" and encoder is not None:
        if corpus.encoded is not None:
            similarities = (corpus.encoded.matrix @ encoder.encode([query])[0]).tolist()
        else:
            similarities = encoder(query, _passages(rows))
        for key, sim in zip(rows, similarities, strict=True):
            if math.isfinite(sim) and sim >= 0.25:
                dense[key] = sim
    elif method != "bm25":
        for key, sim in corpus.similarities(query_terms, vectors):
            if sim >= 0.25:
                dense[key] = sim
    if method != "hybrid":
        return _order(lexical if method=="bm25" else dense)[:limit]
    rrf = Counter()
    for scores in (lexical, dense):
        for position, key in enumerate(_order(scores)[:max(20,limit)], 1):
            rrf[key] += 1/(k+position)
    return _order(rrf)[:limit]
