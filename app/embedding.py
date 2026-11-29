"""Deterministic local embedder.

In production a real embedding model sits behind the same Embedder protocol.
Everything here is pure Python: no network call, no third-party SDK, so the
test corpus can be rebuilt byte-for-byte on any machine.
"""
from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from . import tokenizer


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Signed feature hashing over unigrams, word bigrams and CJK bigrams."""

    def __init__(self, dim: int = 1024) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = tokenizer.tokens(text)
        feats: list[str] = list(words)
        feats.extend(a + "_" + b for a, b in zip(words, words[1:]))
        return feats

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        feats = self._features(text)
        if not feats:
            vec[0] = 1.0
            return vec
        for feature in feats:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            weight = 1.0 + (digest[5] / 255.0)
            vec[slot] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


def to_vector_literal(values: Sequence[float]) -> str:
    """Serialise a vector for CAST(:param AS vector)."""
    return "[" + ",".join(format(float(v), ".9g") for v in values) + "]"


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _tangent(salt: str, dim: int) -> list[float]:
    """A deterministic pseudo-random direction, used to perturb a query vector."""
    out = [0.0] * dim
    counter = 0
    while counter < dim:
        digest = hashlib.blake2b(
            (salt + "#" + str(counter)).encode("utf-8"), digest_size=8
        ).digest()
        slot = int.from_bytes(digest[:4], "big") % dim
        value = 1.0 if digest[4] & 1 else -1.0
        out[slot] += value * (1.0 + digest[5] / 255.0)
        counter += 1
    norm = math.sqrt(sum(v * v for v in out)) or 1.0
    return [v / norm for v in out]


def unit_from_query(
    query_vec: Sequence[float],
    mode: str,
    salt: str = "",
    eps: float | None = None,
    dim: int = 1024,
) -> list[float]:
    """Build a corpus vector from a query vector.

    near returns the query vector pushed along a deterministic tangent by a
    salt-dependent amount, so every near chunk gets its own cosine distance
    (0.02 to 0.099 away from the query: cosine 0.9998 down to 0.9951) while
    staying unambiguously closest to that query. far returns the negation, the
    worst possible match under cosine distance. Salt is what makes the ranking
    reproducible: the same salt always yields the same vector, so a rebuild of
    the corpus cannot reshuffle the vector path.
    """
    base = [float(v) for v in query_vec]
    if len(base) != dim:
        raise ValueError("query vector must have " + str(dim) + " components")
    if mode == "far":
        norm = math.sqrt(sum(v * v for v in base)) or 1.0
        return [-v / norm for v in base]
    if mode != "near":
        raise ValueError("mode must be near or far, got " + repr(mode))

    if eps is None:
        digest = hashlib.blake2b(salt.encode("utf-8"), digest_size=8).digest()
        eps = 0.02 + (int.from_bytes(digest[:4], "big") % 80) * 0.001
    elif not 0.0 < float(eps) < 1.0:
        raise ValueError("eps must be between 0 and 1, got " + repr(eps))
    tangent = _tangent(salt, dim)
    out = [b + float(eps) * t for b, t in zip(base, tangent)]
    norm = math.sqrt(sum(v * v for v in out)) or 1.0
    return [v / norm for v in out]

