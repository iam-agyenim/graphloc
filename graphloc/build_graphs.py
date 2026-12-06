"""Build and cache one file graph per instance; write results/graph_stats.csv.

Run: python -m graphloc.build_graphs            (development repos from config)
     python -m graphloc.build_graphs --all      (all 12 repos)
"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from graphloc.config import ROOT, load_config
from graphloc.data import load_instances
from graphloc.graph import build_graph, graph_stats, load_graph, save_graph
from graphloc.repo import snapshot


def graph_path(cfg: dict, repo: str, commit: str):
    return ROOT / cfg["graph"]["graphs_dir"] / f"{repo.replace('/', '__')}__{commit[:12]}.pkl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all 12 repos instead of the dev repos")
    ap.add_argument("--rebuild", action="store_true", help="ignore cached graphs")
    args = ap.parse_args()

    cfg = load_config()
    df = load_instances(cfg, all_repos=args.all)
    weights, unique = cfg["graph"]["edge_weights"], cfg["graph"]["calls_unique_name"]
    rows = []
    for inst in df.itertuples():
        t0 = time.time()
        gp = graph_path(cfg, inst.repo, inst.base_commit)
        if gp.exists() and not args.rebuild:
            g = load_graph(gp)
        else:
            g = build_graph(snapshot(inst.repo, inst.base_commit, cfg), weights, unique)
            save_graph(g, gp)
        s = graph_stats(g)
        # How many gold files are even reachable as graph nodes (non-.py files are not)
        s["gold_in_graph"] = sum(f in g for f in inst.gold_files)
        s["gold_total"] = len(inst.gold_files)
        s["gold_tests_in_graph"] = sum(f in g for f in inst.gold_test_files)
        s["gold_tests_total"] = len(inst.gold_test_files)
        rows.append({"instance_id": inst.instance_id, "repo": inst.repo, **s,
                     "seconds": round(time.time() - t0, 2)})
        r = rows[-1]
        print(f"{r['instance_id']:<32} nodes {r['nodes']:>5}  edges {r['edges']:>7}  "
              f"imp {r['e_imports']:>5}  calls {r['e_calls']:>5}  tests {r['e_tests']:>5}  "
              f"dir {r['e_same_dir']:>6}  parse_fail {r['parse_failures']:>3}  "
              f"gold {r['gold_in_graph']}/{r['gold_total']}  {r['seconds']}s")

    out = pd.DataFrame(rows)
    path = ROOT / "results" / ("graph_stats_all.csv" if args.all else "graph_stats.csv")
    path.parent.mkdir(exist_ok=True)
    out.drop(columns="seconds").to_csv(path, index=False)
    print(f"\nWrote {path.relative_to(ROOT)}  ({len(out)} instances)")
    summary = out.groupby("repo")[["nodes", "edges", "e_imports", "e_calls", "e_tests",
                                   "e_same_dir", "parse_failures"]].median()
    print("\nMedian per repo:\n" + summary.to_string())
    print(f"\nGold source files that are graph nodes: {out.gold_in_graph.sum()}/{out.gold_total.sum()}")
    print(f"Gold test files that are graph nodes:   "
          f"{out.gold_tests_in_graph.sum()}/{out.gold_tests_total.sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
