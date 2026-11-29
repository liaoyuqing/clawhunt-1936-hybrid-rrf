"""Tokenizer shared by the index side and the query side.

Chinese has no spaces, so a whitespace tokenizer would index a whole sentence
as one lexeme. jieba is used when installed; otherwise the fallback emits CJK
bigrams plus latin/digit runs. Both sides call this same function, so index
and query always agree even on the fallback.
"""
from __future__ import annotations

import re
from typing import Iterable

_LATIN = re.compile(r"[A-Za-z0-9_]+")
_CJK = re.compile(r"[\u4e00-\u9fff]+")
_UNSAFE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff_]")

try:
    import jieba

    _HAS_JIEBA = True
except Exception:
    jieba = None
    _HAS_JIEBA = False


def backend() -> str:
    return "jieba-search" if _HAS_JIEBA else "cjk-bigram"


def _cjk_bigrams(run: str) -> list[str]:
    if len(run) <= 2:
        return [run]
    return [run[i:i + 2] for i in range(len(run) - 1)]


def _fallback(text: str) -> list[str]:
    out: list[str] = []
    for match in _LATIN.finditer(text):
        out.append(match.group(0).lower())
    for match in _CJK.finditer(text):
        out.extend(_cjk_bigrams(match.group(0)))
    return out


def sanitize(token: str) -> str:
    """Strip characters that would break a to_tsquery expression."""
    return _UNSAFE.sub("", str(token))


def tokens(text: str) -> list[str]:
    """Return ordered, de-duplicated lexemes for text."""
    if not text:
        return []
    cleaned = str(text).strip()
    if not cleaned:
        return []
    raw: Iterable[str]
    raw = jieba.cut_for_search(cleaned) if _HAS_JIEBA else _fallback(cleaned)
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        token = sanitize(str(item).strip().lower())
        if not token or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def tokenized_text(text: str) -> str:
    """Space-joined lexemes, the input of to_tsvector(simple, ...)."""
    return " ".join(tokens(text))


def tsquery_text(text: str, mode: str = "or") -> str:
    """Build a to_tsquery argument: lexemes joined by OR or AND."""
    parts = tokens(text)
    if not parts:
        return ""
    joiner = " & " if mode == "and" else " | "
    return joiner.join(parts)
