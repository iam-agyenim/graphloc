"""Code-aware tokenizer shared by BM25 (files) and queries (issue text).

"QuerySet.bulk_create" -> ["queryset", "query", "set", "bulk_create", "bulk", "create"]
We keep the whole identifier (exact matches matter in code) and also its parts
(so "bulk create" in an issue still matches bulk_create).
"""
from __future__ import annotations

import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "not", "are", "but", "from", "have", "has",
    "was", "were", "will", "would", "should", "can", "could", "when", "what", "which", "there",
    "their", "then", "than", "into", "also", "been", "being", "its", "it's", "you", "your",
    "our", "all", "any", "some", "such", "only", "just", "like", "does", "did", "how", "why",
    "self", "none", "true", "false", "return", "def", "class", "import", "if", "else", "in",
    "is", "of", "to", "a", "an", "be", "on", "or", "as", "at", "by", "it", "we", "i",
}


def split_identifier(ident: str) -> list[str]:
    parts: list[str] = []
    for chunk in ident.split("_"):
        parts.extend(_CAMEL.findall(chunk))
    return [p.lower() for p in parts]


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for ident in _IDENT.findall(text):
        low = ident.lower()
        parts = split_identifier(ident)
        if len(parts) > 1 and low not in STOPWORDS:
            out.append(low)
        out.extend(p for p in parts if len(p) > 1 and p not in STOPWORDS and not p.isdigit())
    return out
