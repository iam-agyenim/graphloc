"""Compute, once per issue, everything the evaluation needs, in a compact form.

For each issue we store (data/features/<instance_id>.pkl, a few hundred KB):
  - the file list and which files are candidates (non-test source files)
  - BM25 (B1) and mention (B2) scores for every candidate
  - graph edges as integer index arrays per type, plus a folder id per file
    (same-folder links are kept implicit as folder ids: storing every pair
    would be millions of edges for big folders)
  - the index of the gold file(s)

Run: python -m graphloc.features   (all 300 issues; skips ones already cached)
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import PurePosixPath
from types import SimpleNamespace

import numpy as np

from graphloc.config import ROOT, load_config
from graphloc.data import load_instances
from graphloc.graph import structural_edges
from graphloc.parse import module_index, module_name, parse_file
from graphloc.repo import snapshot
from graphloc.retrieve.bm25 import bm25_scores
from graphloc.retrieve.mentions import mention_scores

TEST_DIRS = {"tests", "testing"}
TEST_NAMES = {"conftest.py", "tests.py"}


def is_test_path(path: str) -> bool:
    """Test code is not a valid answer: SWE-bench puts test changes in test_patch."""
    p = PurePosixPath(path)
    return (p.name.startswith("test_") or p.name.endswith("_test.py") or p.name in TEST_NAMES
            or any(part in TEST_DIRS for part in p.parts[:-1]))


class Cache:
    """Reuse parsing and tokenizing for files unchanged since the previous
    snapshot of the same repo. Keyed by path + content (+ module name for
    parsing), so a cached result is identical to recomputing it. Only the
    previous snapshot is kept, which bounds memory."""

    def __init__(self):
        self.parse_prev, self.parse_now = {}, {}
        self.tok_prev, self.tok_now = {}, {}

    def next_snapshot(self):
        self.parse_prev, self.parse_now = self.parse_now, {}
        self.tok_prev, self.tok_now = self.tok_now, {}

    def parse(self, files: dict[str, str]):
        all_paths = set(files)
        infos = {}
        for p, src in files.items():
            key = (p, module_name(p, all_paths), src)
            info = self.parse_prev.get(key) or self.parse_now.get(key) or parse_file(p, src, all_paths)
            self.parse_now[key] = info
            infos[p] = info
        return infos

    def tokens(self) -> dict:
        merged = _Tokens(self.tok_prev, self.tok_now)
        return merged


class _Tokens(dict):
    """dict view: look up in previous snapshot, store into current."""

    def __init__(self, prev, now):
        super().__init__()
        self.prev, self.now = prev, now

    def __contains__(self, key):
        return key in self.now or key in self.prev

    def __getitem__(self, key):
        if key in self.now:
            return self.now[key]
        v = self.prev[key]
        self.now[key] = v
        return v

    def __setitem__(self, key, value):
        self.now[key] = value


def compute(inst, cfg: dict, cache: Cache | None = None) -> dict:
    cache = cache or Cache()
    cache.next_snapshot()
    files = snapshot(inst.repo, inst.base_commit, cfg)
    infos = cache.parse(files)
    idx = module_index(infos)
    paths = sorted(files)
    pos = {p: i for i, p in enumerate(paths)}
    cand = np.array([not is_test_path(p) for p in paths])
    cand_paths = [p for p, c in zip(paths, cand) if c]

    text = np.zeros(len(paths), dtype=np.float32)
    text[cand] = bm25_scores(cand_paths, files, inst.problem_statement, cache.tokens())
    ment = np.zeros(len(paths), dtype=np.float32)
    ment[cand] = mention_scores(cand_paths, infos, idx, inst.problem_statement)

    edges = structural_edges(files, infos, idx, cfg["graph"]["calls_unique_name"])
    # sorted so the saved arrays are identical across runs (set order is not)
    arr = {k: np.array(sorted((pos[a], pos[b]) for a, b in v), dtype=np.int32).reshape(-1, 2)
           for k, v in edges.items()}
    dirs = [str(PurePosixPath(p).parent) for p in paths]
    dir_ids = {d: i for i, d in enumerate(sorted(set(dirs)))}

    return {
        "instance_id": inst.instance_id, "repo": inst.repo,
        "paths": paths, "candidate": cand, "bm25": text, "mention": ment,
        "edges": arr, "dir": np.array([dir_ids[d] for d in dirs], dtype=np.int32),
        "gold": [pos[g] for g in inst.gold_files if g in pos],
        "gold_total": len(inst.gold_files),
        "parse_failures": sum(not i.parse_ok for i in infos.values()),
    }


def feature_path(cfg: dict, instance_id: str):
    return ROOT / cfg["data"]["features_dir"] / f"{instance_id}.pkl"


def load_features(cfg: dict, instance_id: str) -> dict:
    with open(feature_path(cfg, instance_id), "rb") as f:
        return pickle.load(f)


def _write(out, feats):
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(feats, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)  # atomic: a crash never leaves a half-written file


def _run_chunk(chunk: list) -> list[str]:
    """Process consecutive issues of one repo (oldest first) with a shared cache."""
    cfg = load_config()
    cache = Cache()
    lines = []
    for row in chunk:
        inst = SimpleNamespace(**row)
        out = feature_path(cfg, inst.instance_id)
        if out.exists():
            continue
        t0 = time.time()
        feats = compute(inst, cfg, cache)
        out.parent.mkdir(parents=True, exist_ok=True)
        _write(out, feats)
        gold_ok = (len(feats["gold"]) == feats["gold_total"]
                   and all(feats["candidate"][g] for g in feats["gold"]))
        line = (f"{inst.instance_id:<36} files {len(feats['paths']):>5}  "
                f"gold_ok {gold_ok}  {time.time() - t0:.1f}s")
        print(line, flush=True)
        lines.append(line)
    return lines


def main() -> int:
    cfg = load_config()
    df = load_instances(cfg, all_repos=True).sort_values(["repo", "created_at"])
    # Chunks of up to 20 consecutive issues per repo, so big repos split across workers.
    chunks = []
    for _, g in df.groupby("repo", sort=False):
        cols = ["instance_id", "repo", "base_commit", "problem_statement", "gold_files"]
        rows = [{c: r[c] for c in cols} for r in g.to_dict("records")]
        chunks += [rows[i:i + 20] for i in range(0, len(rows), 20)]
    chunks.sort(key=len, reverse=True)
    t_all = time.time()
    workers = int(os.environ.get("GRAPHLOC_WORKERS", "4"))
    with Pool(workers) as pool:
        done = sum(len(r) for r in pool.imap_unordered(_run_chunk, chunks))
    n = sum(feature_path(cfg, i).exists() for i in df["instance_id"])
    print(f"computed {done} new, {n}/{len(df)} cached, in {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
