"""The hashing trick: map text features straight into a fixed-width vector.

No vocabulary is built, so memory does not grow with the corpus and unseen words
are free. The cost is collisions, and the demo measures what they cost in accuracy.
Hashing uses blake2b, so indices are stable across processes and machines; Python's
built-in `hash()` for strings is randomised per process and would not be.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _TOKEN_RE.findall(text.lower())


def ngrams(items, n: int) -> list[str]:
    """Join consecutive items into n-grams. Returns [] when there are fewer than n items."""
    if n < 1:
        raise ValueError("n must be at least 1")
    items = list(items)
    if len(items) < n:
        return []
    return [" ".join(items[i:i + n]) for i in range(len(items) - n + 1)]


def feature_index(feature: str, dim: int, seed: int = 0, signed: bool = False):
    """Map a feature to (index, sign). The sign is the second hash bit, not the index."""
    if dim < 1:
        raise ValueError("dim must be positive")
    if not isinstance(feature, str):
        raise TypeError("feature must be a string")
    digest = hashlib.blake2b(f"{seed}:{feature}".encode(), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    index = value % dim
    if not signed:
        return index, 1.0
    return index, 1.0 if (value >> 63) & 1 else -1.0


def features_of(text: str, ngram_range=(1, 2)) -> list[str]:
    toks = tokens(text)
    out = []
    for n in ngram_range:
        out.extend(ngrams(toks, n) if n > 1 else toks)
    return out


def vectorize(text: str, dim: int = 1024, ngram_range=(1, 2), signed: bool = True,
              seed: int = 0, normalize_l2: bool = True) -> np.ndarray:
    """Dense vector of counts (or signed counts) for one document."""
    vec = np.zeros(dim, dtype=np.float64)
    for feature in features_of(text, ngram_range):
        index, sign = feature_index(feature, dim, seed=seed, signed=signed)
        vec[index] += sign
    if normalize_l2:
        norm = np.linalg.norm(vec)
        if norm:
            vec /= norm
    return vec


def collisions(features, dim: int, seed: int = 0) -> dict:
    """How many distinct features share a bucket at this width."""
    features = list(dict.fromkeys(features))
    buckets: dict[int, int] = {}
    for feature in features:
        index, _ = feature_index(feature, dim, seed=seed)
        buckets[index] = buckets.get(index, 0) + 1
    collided = sum(count - 1 for count in buckets.values() if count > 1)
    return {
        "features": len(features),
        "buckets_used": len(buckets),
        "collided_features": collided,
        "collision_rate": collided / len(features) if features else 0.0,
    }
