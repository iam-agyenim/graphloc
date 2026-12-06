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

import pickle
import sys
import time
from pathlib import PurePosixPath

import numpy as np

from graphloc.config import ROOT, load_config
from graphloc.data import load_instances
from graphloc.graph import structural_edges
from graphloc.parse import module_index, parse_repo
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


def compute(inst, cfg: dict) -> dict:
    files = snapshot(inst.repo, inst.base_commit, cfg)
    infos = parse_repo(files)
    idx = module_index(infos)
    paths = sorted(files)
    pos = {p: i for i, p in enumerate(paths)}
    cand = np.array([not is_test_path(p) for p in paths])
    cand_paths = [p for p, c in zip(paths, cand) if c]

    text = np.zeros(len(paths), dtype=np.float32)
    text[cand] = bm25_scores(cand_paths, files, inst.problem_statement)
    ment = np.zeros(len(paths), dtype=np.float32)
    ment[cand] = mention_scores(cand_paths, infos, idx, inst.problem_statement)

    edges = structural_edges(files, infos, idx, cfg["graph"]["calls_unique_name"])
    arr = {k: np.array([(pos[a], pos[b]) for a, b in v], dtype=np.int32).reshape(-1, 2)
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


def main() -> int:
    cfg = load_config()
    df = load_instances(cfg, all_repos=True)
    t_all = time.time()
    for n, inst in enumerate(df.itertuples(), 1):
        out = feature_path(cfg, inst.instance_id)
        if out.exists():
            continue
        t0 = time.time()
        feats = compute(inst, cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            pickle.dump(feats, f, protocol=pickle.HIGHEST_PROTOCOL)
        gold_ok = all(feats["candidate"][g] for g in feats["gold"]) and len(feats["gold"]) == feats["gold_total"]
        print(f"[{n:>3}/{len(df)}] {inst.instance_id:<36} files {len(feats['paths']):>5}  "
              f"gold_ok {gold_ok}  {time.time() - t0:.1f}s", flush=True)
    print(f"done in {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
