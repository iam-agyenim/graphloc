"""G1 / G2: re-rank text results with personalized PageRank over the code graph.

Personalized PageRank (PPR): imagine a walker who starts on one of the top-k
text results (chosen in proportion to their text score). At each step, with
probability `damping` it follows a graph edge (in proportion to edge weight),
otherwise it jumps back to a seed. A file's PPR score is how often the walker
is there in the long run. Files that are well connected to many good text
results score high, even if their own text does not match the issue.

final score = lam * norm(text) + (1 - lam) * norm(ppr), over candidate files.

Implemented with numpy power iteration (networkx's pagerank needs scipy).
"""
from __future__ import annotations

import numpy as np


def normalize(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Min-max scale x to [0, 1] over the masked entries; others become 0."""
    out = np.zeros_like(x, dtype=np.float64)
    v = x[mask].astype(np.float64)
    if v.size and v.max() > v.min():
        out[mask] = (v - v.min()) / (v.max() - v.min())
    return out


def edge_arrays(feats: dict, w: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten typed edges into (src, dst, weight) arrays, adding reverse edges."""
    src, dst, wt = [], [], []

    def add(pairs: np.ndarray, weight: float, reverse: bool = False):
        if weight <= 0 or len(pairs) == 0:
            return
        a, b = (pairs[:, 1], pairs[:, 0]) if reverse else (pairs[:, 0], pairs[:, 1])
        src.append(a); dst.append(b); wt.append(np.full(len(a), weight))

    e = feats["edges"]
    add(e["imports"], w["imports"]); add(e["imports"], w["imports_reverse"], reverse=True)
    add(e["calls"], w["calls"]); add(e["calls"], w.get("calls_reverse", 0.0), reverse=True)
    add(e["tests"], w["tests"]); add(e["tests"], w["tests"], reverse=True)
    if not src:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(src), np.concatenate(dst), np.concatenate(wt)


def ppr(n: int, src: np.ndarray, dst: np.ndarray, wt: np.ndarray, dirs: np.ndarray,
        w_dir: float, seeds: np.ndarray, damping: float, iters: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Personalized PageRank. `seeds` is the restart distribution (sums to 1).

    Same-folder links are handled without listing pairs: each file sends
    w_dir to every other file in its folder, which equals sending w_dir to
    the folder total and subtracting what it would send to itself.
    """
    dir_size = np.bincount(dirs, minlength=dirs.max() + 1) if n else np.zeros(0)
    out_w = np.bincount(src, weights=wt, minlength=n).astype(np.float64) + w_dir * (dir_size[dirs] - 1)
    dangling = out_w == 0
    inv = np.where(dangling, 0.0, 1.0 / np.where(dangling, 1.0, out_w))
    x = seeds.copy()
    for _ in range(iters):
        y = x * inv
        nxt = np.bincount(dst, weights=y[src] * wt, minlength=n).astype(np.float64)
        if w_dir > 0:
            folder = np.bincount(dirs, weights=y, minlength=len(dir_size))
            nxt += w_dir * (folder[dirs] - y)
        nxt = damping * (nxt + x[dangling].sum() * seeds) + (1 - damping) * seeds
        if np.abs(nxt - x).sum() < tol:
            return nxt
        x = nxt
    return x


def seed_vector(text: np.ndarray, cand: np.ndarray, k: int) -> np.ndarray:
    """Restart distribution over the top-k candidates, proportional to text score."""
    s = np.where(cand, text, -np.inf)
    top = np.argsort(-s, kind="stable")[:k]
    v = np.zeros(len(text))
    v[top] = np.maximum(text[top] - text[top].min(), 0) + 1e-6
    return v / v.sum()


def graph_scores(feats: dict, text: np.ndarray, k: int, damping: float, w: dict) -> np.ndarray:
    src, dst, wt = edge_arrays(feats, w)
    seeds = seed_vector(text, feats["candidate"], k)
    return ppr(len(text), src, dst, wt, feats["dir"], w["same_dir"], seeds, damping)


def combine(text: np.ndarray, graph: np.ndarray, cand: np.ndarray, lam: float) -> np.ndarray:
    return lam * normalize(text, cand) + (1 - lam) * normalize(graph, cand)
