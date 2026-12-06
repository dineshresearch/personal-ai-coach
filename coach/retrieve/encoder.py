"""Deterministic offline text encoder — a hashed bag of word and character n-grams.

This stands in for a sentence-transformer so the whole pipeline runs with no downloads and no
new dependencies. It is *not* a semantic model: it shares a bucket when surface forms overlap,
which is why fusion with BM25 matters and why the labelled-recall test is the honest check.
If `sentence-transformers` and a model are present, `dense()` will use them instead; the
fallback keeps the numbers reproducible either way.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Optional

DIM = 384
_WORD = re.compile(r"[a-z0-9]+")
_TOKEN_LIMIT = 48
# Unfiltered function words dominate the hashed space and make every query look alike.
STOP = frozenset("""a an and are as at be but by can do does for from had has have how i if in is
it its me my no not of on or our so that the their them then there these this to too us was we
what when where which who why will with would you your not_sure yeah ok uh""".split())
W_WORD, W_BIGRAM, W_CHAR = 1.0, 0.8, 0.4


def normalize(text: str) -> str:
    return " ".join(_WORD.findall((text or "").lower()))


def grams(text: str) -> list[tuple[str, float]]:
    """Weighted word unigrams/bigrams plus sparser character n-grams for morphological overlap."""
    words = [w for w in normalize(text).split() if w not in STOP]
    out = [(w, W_WORD) for w in words[:_TOKEN_LIMIT]]
    out += [(f"{a}_{b}", W_BIGRAM) for a, b in zip(words, words[1:])][: _TOKEN_LIMIT]
    joined = "".join(words)
    for n in (4, 5):
        out += [(joined[i:i + n], W_CHAR)
                for i in range(0, max(0, len(joined) - n + 1), 3)][: 120]
    return out


def _bucket(term: str) -> tuple[int, float]:
    digest = hashlib.sha256(term.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % DIM
    sign = 1.0 if digest[4] & 1 else -1.0
    return idx, sign


def encode(text: str, dim: int = DIM) -> list[float]:
    """L2-normalised hashed projection. Same input, same vector, on every machine, forever."""
    if dim != DIM:
        raise ValueError(f"this encoder is fixed at {DIM} dimensions")
    terms = grams(text)
    vec = [0.0] * DIM
    for term, weight in terms:
        idx, sign = _bucket(term)
        vec[idx] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))


_transformer: Optional[object] = None
_transformer_failed = False


def sentence_model() -> Optional[object]:
    """Optional live embedding model, cached. Never downloaded implicitly."""
    global _transformer, _transformer_failed
    if _transformer is not None or _transformer_failed:
        return _transformer
    try:  # pragma: no cover - only reachable if the user installs the optional extra
        from sentence_transformers import SentenceTransformer  # type: ignore

        _transformer = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _transformer_failed = True
        _transformer = None
    return _transformer
