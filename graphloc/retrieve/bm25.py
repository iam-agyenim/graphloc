"""B1: BM25 over each file's path and contents."""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from graphloc.tokenize import tokenize


def bm25_scores(paths: list[str], files: dict[str, str], query: str,
                cache: dict | None = None) -> np.ndarray:
    """BM25 score of every file in `paths` for `query`.

    The path is included twice in the document so a match on the file name
    counts a bit more than one stray mention deep in the code. `cache` maps
    (path, content) -> tokens so unchanged files are not re-tokenized.
    """
    def doc(p):
        key = (p, files[p])
        if cache is not None and key in cache:
            return cache[key]
        d = tokenize(p) * 2 + tokenize(files[p])
        if cache is not None:
            cache[key] = d
        return d

    docs = [doc(p) for p in paths]
    docs = [d if d else ["<empty>"] for d in docs]
    index = BM25Okapi(docs)
    return np.asarray(index.get_scores(tokenize(query)), dtype=np.float32)
