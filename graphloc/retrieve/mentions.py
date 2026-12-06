"""B2: boost files that the issue text names directly.

Three kinds of evidence, each found with regular expressions:
  1. file paths, including stack-trace lines like  File ".../django/db/models/query.py", line 12
  2. dotted module paths like  django.db.models.query.QuerySet
  3. code symbols (CamelCase, snake_case, `backticked`, or name followed by "(")
     that a file defines as a class, function or method
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from graphloc.parse import FileInfo, resolve_module

_PATH = re.compile(r"[\w./\\-]*\w\.py\b")
_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b")
_BACKTICK = re.compile(r"`([^`\n]{2,80})`")
_CAMEL = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+\b")
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CALL = re.compile(r"\b([A-Za-z_]\w{3,})\(")
_IDENT = re.compile(r"[A-Za-z_]\w*")

W_PATH, W_MODULE, W_SYMBOL = 3.0, 2.0, 1.0


def extract(text: str) -> dict[str, set[str]]:
    paths = {m.replace("\\", "/").lstrip("./") for m in _PATH.findall(text)}
    dotted = {d for d in _DOTTED.findall(text) if not d.endswith(".py")}
    symbols = set(_CAMEL.findall(text)) | set(_SNAKE.findall(text)) | set(_CALL.findall(text))
    for chunk in _BACKTICK.findall(text):
        symbols.update(i for i in _IDENT.findall(chunk) if len(i) >= 4)
    for d in dotted:
        symbols.add(d.rsplit(".", 1)[-1])
    return {"paths": paths, "dotted": dotted, "symbols": {s for s in symbols if len(s) >= 4}}


def _path_match(mention: str, path: str) -> float:
    """1.0 if the last >=2 path parts agree (or the whole path), 0.5 if only the file name does."""
    m, p = mention.split("/"), path.split("/")
    common = 0
    while common < min(len(m), len(p)) and m[-1 - common] == p[-1 - common]:
        common += 1
    if common >= 2 or (common == len(p) and common >= 1):
        return 1.0
    return 0.5 if common == 1 else 0.0


def mention_scores(paths: list[str], infos: dict[str, FileInfo], idx: dict[str, str],
                   text: str) -> np.ndarray:
    found = extract(text)
    pos = {p: i for i, p in enumerate(paths)}
    score = np.zeros(len(paths), dtype=np.float32)

    for mention in found["paths"]:
        for p, i in pos.items():
            s = _path_match(mention, p)
            if s:
                score[i] += W_PATH * s
    for d in found["dotted"]:
        target, rest = resolve_module(d, idx)
        if target in pos and target is not None and rest != d:
            score[pos[target]] += W_MODULE

    definers: dict[str, set[str]] = defaultdict(set)
    for p in paths:
        info = infos.get(p)
        if info is None:
            continue
        for name in info.classes + info.functions + [m.split(".", 1)[1] for m in info.methods]:
            definers[name].add(p)
    for sym in found["symbols"]:
        owners = definers.get(sym)
        if owners:
            for p in owners:  # rarer symbols are stronger evidence
                score[pos[p]] += W_SYMBOL / len(owners)
    return score
