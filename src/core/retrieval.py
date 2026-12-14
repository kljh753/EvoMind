"""Small-corpus ranking. Callers must pass only currently authorized documents."""

import math
import re
from collections import Counter, defaultdict

from evomind.storage.values import normalized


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
    vec = Counter()
    for term, count in terms.items():
        weight = (1+math.log(count)) * weights.get(term,1)
        for axis, value in embedding.get(term, {}).items():
            vec[axis] += weight * value
    return _unit(vec)


def _embedding(docs):
    # A word's sparse vector is its log-TF-weighted distribution over this allowed corpus.
    # No global vocabulary or persisted vectors can carry data from another project.
    vectors = defaultdict(dict)
    for i, terms in docs.items():
        for term, count in terms.items():
            vectors[term][i] = 1+math.log(count)
    return {term:_unit(v) for term,v in vectors.items()}


def _order(scores):
    # Input order breaks ties (the caller supplies a stable newest-first order).
    return sorted((key for key in scores if scores[key] > 0), key=scores.get, reverse=True)


def rank_text(query, documents, *, method="hybrid", k=60, limit=6, vectors=None, encoder=None):
    """Rank authorized (stable ID, title, body) tuples with optional sentence similarity."""
    if method not in ("bm25","embedding","hybrid") or k < 0 or limit < 1:
        raise ValueError("检索策略或排序参数无效。")
    query_terms = Counter(tokens(query))
    if not query_terms:
        return []
    docs, titles, passages = {}, {}, {}
    for key, title, text in documents:
        docs[key] = Counter(tokens(title))
        docs[key].update(tokens(title))
        docs[key].update(tokens(text))
        titles[key] = normalized(title)
        if encoder is not None:
            passages[key] = (title + "\n" + text).strip()
    if not docs:
        return []
    n = len(docs)
    lengths = {key:sum(terms.values()) for key,terms in docs.items()}
    avg = max(1,sum(lengths.values())/n)
    freq = Counter(word for terms in docs.values() for word in terms)
    idf = {word:math.log1p((n-count+0.5)/(count+0.5)) for word,count in freq.items()}
    lexical, dense = {}, {}
    if method != "embedding":
        for key, terms in docs.items():
            denom = 1.2 * (0.25+0.75*lengths[key]/avg)
            score = math.fsum(idf[t]*terms[t]*2.2/(terms[t]+denom) for t in query_terms if t in terms)
            if score and titles[key] and titles[key] in normalized(query):
                score += 2
            lexical[key] = score
    if method != "bm25" and encoder is not None:
        similarities = encoder(query, list(passages.values()))
        for key, sim in zip(passages, similarities, strict=True):
            if math.isfinite(sim) and sim >= 0.25:
                dense[key] = sim
    elif method != "bm25":
        model = vectors if vectors is not None else _embedding(docs)
        q = _centroid(query_terms,model,idf)
        if q:
            for key, terms in docs.items():
                v = _centroid(terms,model,idf)
                sim = math.fsum(x*v.get(axis,0) for axis,x in q.items())
                if sim >= 0.25:
                    dense[key] = sim
    if method != "hybrid":
        return _order(lexical if method=="bm25" else dense)[:limit]
    rrf = Counter()
    for scores in (lexical, dense):
        for position, key in enumerate(_order(scores)[:max(20,limit)], 1):
            rrf[key] += 1/(k+position)
    return _order(rrf)[:limit]
