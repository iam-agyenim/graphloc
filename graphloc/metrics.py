"""Ranking metrics, bootstrap confidence intervals and paired tests."""
from __future__ import annotations

from math import comb

import numpy as np


def gold_ranks(scores: np.ndarray, cand: np.ndarray, gold: list[int]) -> list[int]:
    """1-based rank of each gold file among candidates (ties broken by file order).
    A gold file that is not a candidate gets rank 10**9 (never found)."""
    s = np.where(cand, scores, -np.inf)
    order = np.argsort(-s, kind="stable")
    rank = np.empty(len(s), dtype=np.int64)
    rank[order] = np.arange(1, len(s) + 1)
    return [int(rank[g]) if cand[g] else 10**9 for g in gold] or [10**9]


def per_instance(ranks: list[int], gold_total: int, ks=(1, 3, 5, 10)) -> dict[str, float]:
    """Acc@k: any gold file in top k.  Recall@k: share of gold files in top k.
    MRR: 1 / rank of the best-ranked gold file. Gold files that could not be
    found at all still count in the denominator (gold_total)."""
    best = min(ranks)
    m = {f"acc@{k}": float(best <= k) for k in ks}
    m.update({f"recall@{k}": sum(r <= k for r in ranks) / gold_total for k in ks})
    m["mrr"] = 1.0 / best if best < 10**9 else 0.0
    return m


def bootstrap_ci(values: np.ndarray, n: int = 1000, ci: float = 0.95, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 42) -> dict[str, float]:
    """Mean of (b - a), its 95% CI, and a two-sided bootstrap p-value."""
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": float(min(p, 1.0))}


def sign_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Exact two-sided sign test on per-issue wins/losses (ties dropped)."""
    wins, losses = int((b > a).sum()), int((b < a).sum())
    n = wins + losses
    if n == 0:
        return {"wins": 0, "losses": 0, "p_sign": 1.0}
    tail = sum(comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n
    return {"wins": wins, "losses": losses, "p_sign": float(min(1.0, 2 * tail))}
