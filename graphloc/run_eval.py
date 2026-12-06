"""RQ1 evaluation: tune on the dev split, report on the held-out test split.

Run: python -m graphloc.run_eval   (needs `python -m graphloc.features` first)

Methods
  B1     BM25
  B2     mention boost alone
  B1+B2  norm(BM25) + beta * norm(mentions)
  G1     BM25 seeds -> personalized PageRank -> lam*text + (1-lam)*graph
  G2     same as G1, but the text score and seeds come from B1+B2

Every tunable (beta, k, lam, damping, same_dir weight, calls_reverse weight)
is chosen by MRR on the dev split only. Test issues are never used for tuning.

Writes
  results/dev_tuning.csv      every configuration tried, with dev metrics
  results/best_params.json    the chosen configuration per method
  results/main.csv            test-split metrics with 95% bootstrap CIs
  results/per_repo.csv        test-split metrics per repository
  results/significance.json   paired tests: graph method vs its text baseline
  results/random_split.csv    the same pipeline on a random 70/30 split
  results/per_instance.csv    test-split rank of the gold file for every method
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

from graphloc.config import ROOT, load_config
from graphloc.data import load_instances
from graphloc.features import load_features
from graphloc.metrics import bootstrap_ci, gold_ranks, paired_bootstrap, per_instance, sign_test
from graphloc.retrieve.graph_rerank import combine, graph_scores, normalize

BETAS = [0.25, 0.5, 1.0, 2.0, 4.0]
KS = [5, 10, 20, 50]
DAMPINGS = [0.5, 0.85]
SAME_DIR = [0.0, 0.2]
CALLS_REV = [0.0, 0.5]
LAMBDAS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
METRICS = ["acc@1", "acc@3", "acc@5", "acc@10", "recall@5", "recall@10", "mrr"]


def time_split(df: pd.DataFrame, frac: float) -> tuple[list[str], list[str]]:
    ids = df.sort_values("created_at")["instance_id"].tolist()
    cut = int(round(len(ids) * frac))
    return ids[:cut], ids[cut:]


def random_split(df: pd.DataFrame, frac: float, seed: int) -> tuple[list[str], list[str]]:
    ids = df["instance_id"].tolist()
    perm = np.random.default_rng(seed).permutation(len(ids))
    cut = int(round(len(ids) * frac))
    return [ids[i] for i in perm[:cut]], [ids[i] for i in perm[cut:]]


def evaluate(scores: dict[str, np.ndarray], F: dict, ids: list[str]) -> pd.DataFrame:
    rows = []
    for i in ids:
        f = F[i]
        r = gold_ranks(scores[i], f["candidate"], f["gold"])
        rows.append({"instance_id": i, "repo": f["repo"], "rank": min(r),
                     **per_instance(r, f["gold_total"])})
    return pd.DataFrame(rows)


def b1(F, ids):
    return {i: F[i]["bm25"].astype(np.float64) for i in ids}


def b2(F, ids):
    return {i: F[i]["mention"].astype(np.float64) for i in ids}


def b12(F, ids, beta):
    return {i: normalize(F[i]["bm25"], F[i]["candidate"])
            + beta * normalize(F[i]["mention"], F[i]["candidate"]) for i in ids}


def graph_method(F, ids, text: dict, cfg_w: dict, k, damping, sd, cr) -> dict[str, np.ndarray]:
    w = dict(cfg_w, same_dir=sd, calls_reverse=cr)
    return {i: graph_scores(F[i], text[i], k, damping, w) for i in ids}


def tune(F, dev, cfg_w, log: list, split_name: str) -> dict:
    """Grid search on dev. Returns the chosen parameters per method."""
    best: dict = {}

    # B1+B2: beta
    res = []
    for beta in BETAS:
        m = evaluate(b12(F, dev, beta), F, dev)[METRICS].mean()
        res.append((m["mrr"], m["acc@5"], beta))
        log.append({"split": split_name, "method": "B1+B2", "beta": beta, **m.to_dict()})
    best["B1+B2"] = {"beta": max(res)[2]}

    # G1 (text = B1) and G2 (text = tuned B1+B2)
    texts = {"G1": b1(F, dev), "G2": b12(F, dev, best["B1+B2"]["beta"])}
    for name, text in texts.items():
        res = []
        for k, damping, sd, cr in itertools.product(KS, DAMPINGS, SAME_DIR, CALLS_REV):
            g = graph_method(F, dev, text, cfg_w, k, damping, sd, cr)
            for lam in LAMBDAS:
                s = {i: combine(text[i], g[i], F[i]["candidate"], lam) for i in dev}
                m = evaluate(s, F, dev)[METRICS].mean()
                p = {"k": k, "damping": damping, "same_dir": sd, "calls_reverse": cr, "lam": lam}
                res.append((m["mrr"], m["acc@5"], lam, p))
                log.append({"split": split_name, "method": name, **p, **m.to_dict()})
        # Pick best dev MRR; break ties toward lam=1 (less graph) so we never
        # credit the graph for a tie.
        top = max(r[0] for r in res)
        tied = [r for r in res if r[0] == top]
        chosen = max(tied, key=lambda r: (r[1], r[2]))
        best[name] = chosen[3]
    return best


def run_split(F, dev, test, cfg, log, split_name):
    cfg_w = cfg["graph"]["edge_weights"]
    best = tune(F, dev, cfg_w, log, split_name)
    beta = best["B1+B2"]["beta"]
    text_g1, text_g2 = b1(F, test), b12(F, test, beta)

    def g(name, text):
        p = best[name]
        gs = graph_method(F, test, text, cfg_w, p["k"], p["damping"], p["same_dir"], p["calls_reverse"])
        return {i: combine(text[i], gs[i], F[i]["candidate"], p["lam"]) for i in test}

    scores = {
        "B1 BM25": text_g1,
        "B2 mentions only": b2(F, test),
        "B1+B2 BM25 + mentions": text_g2,
        "G1 BM25 + graph": g("G1", text_g1),
        "G2 BM25 + mentions + graph": g("G2", text_g2),
    }
    return best, {name: evaluate(s, F, test) for name, s in scores.items()}


def summarize(per: dict[str, pd.DataFrame], n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for name, df in per.items():
        row = {"method": name, "n": len(df)}
        for m in METRICS:
            v = df[m].to_numpy()
            lo, hi = bootstrap_ci(v, n_boot, 0.95, seed)
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = v.mean(), lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.time()
    cfg = load_config()
    seed, n_boot = cfg["seed"], cfg["eval"]["bootstrap_resamples"]
    frac = cfg["splits"]["time_dev_fraction"]
    df = load_instances(cfg, all_repos=True)
    F = {i: load_features(cfg, i) for i in df["instance_id"]}
    out = ROOT / "results"
    log: list = []

    dev, test = time_split(df, frac)
    print(f"time split: dev {len(dev)}, test {len(test)} "
          f"(test from {df.set_index('instance_id').loc[test, 'created_at'].min().date()})")
    best, per = run_split(F, dev, test, cfg, log, "time")
    main_tab = summarize(per, n_boot, seed)
    main_tab.to_csv(out / "main.csv", index=False)

    rows = []
    for name, d in per.items():
        for repo, g in d.groupby("repo"):
            rows.append({"method": name, "repo": repo, "n": len(g), **g[METRICS].mean().to_dict()})
    pd.DataFrame(rows).to_csv(out / "per_repo.csv", index=False)

    pi = per["B1 BM25"][["instance_id", "repo"]].copy()
    for name, d in per.items():
        pi[name.split(" ")[0] + "_rank"] = d["rank"].to_numpy()
    pi.to_csv(out / "per_instance.csv", index=False)

    sig = {}
    for graph_name, base_name in [("G1 BM25 + graph", "B1 BM25"),
                                  ("G2 BM25 + mentions + graph", "B1+B2 BM25 + mentions"),
                                  ("B1+B2 BM25 + mentions", "B1 BM25")]:
        a, b = per[base_name], per[graph_name]
        sig[f"{graph_name} vs {base_name}"] = {
            m: {**paired_bootstrap(a[m].to_numpy(), b[m].to_numpy(), n_boot, seed),
                **sign_test(a[m].to_numpy(), b[m].to_numpy())}
            for m in ["acc@1", "acc@5", "mrr"]
        }
    (out / "significance.json").write_text(json.dumps(sig, indent=2))

    rdev, rtest = random_split(df, cfg["splits"]["random_dev_fraction"], seed)
    rbest, rper = run_split(F, rdev, rtest, cfg, log, "random")
    summarize(rper, n_boot, seed).to_csv(out / "random_split.csv", index=False)

    pd.DataFrame(log).to_csv(out / "dev_tuning.csv", index=False)
    (out / "best_params.json").write_text(json.dumps({"time": best, "random": rbest}, indent=2))

    pd.set_option("display.width", 160)
    show = ["method", "n", "acc@1", "acc@5", "recall@10", "mrr"]
    print("\nTEST split (latest 30%):\n" + main_tab[show].round(3).to_string(index=False))
    print("\nRandom split test:\n" + summarize(rper, n_boot, seed)[show].round(3).to_string(index=False))
    print("\nChosen on dev:", json.dumps(best))
    for k, v in sig.items():
        print(f"\n{k}:")
        for m, s in v.items():
            print(f"  {m}: diff {s['diff']:+.3f} [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}] "
                  f"p_boot {s['p_boot']:.3f}  wins/losses {s['wins']}/{s['losses']} p_sign {s['p_sign']:.3f}")
    print(f"\ndone in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
