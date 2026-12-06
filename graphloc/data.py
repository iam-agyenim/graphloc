"""Load SWE-bench Lite and derive gold labels.

Run `python -m graphloc.data` to download the dataset (once) and print how many
instances each repo has.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import requests

from graphloc.config import ROOT, load_config

HF_URL = "https://huggingface.co/datasets/{name}/resolve/{rev}/data/{split}-00000-of-00001.parquet"

# Lines like "diff --git a/src/flask/app.py b/src/flask/app.py"
_DIFF_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.MULTILINE)


def download(cfg: dict) -> Path:
    """Download the pinned parquet file into the cache dir (skips if present)."""
    d = cfg["data"]
    out = ROOT / d["cache_dir"] / f"swebench_lite_{d['split']}_{d['revision'][:8]}.parquet"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    url = HF_URL.format(name=d["hf_dataset"], rev=d["revision"], split=d["split"])
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    out.write_bytes(resp.content)
    return out


def files_in_patch(patch: str) -> list[str]:
    """Return the file paths a unified diff touches, in order, without duplicates.

    We read the `b/` side (the path after the change). For a deleted file that
    path still names the original file, which is what we want to retrieve.
    """
    seen: dict[str, None] = {}
    for _a, b in _DIFF_HEADER.findall(patch):
        seen.setdefault(b, None)
    return list(seen)


def load_instances(cfg: dict | None = None, all_repos: bool = False) -> pd.DataFrame:
    """Load instances with gold labels. By default keep only repos in config."""
    cfg = cfg or load_config()
    df = pd.read_parquet(download(cfg))
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    # Gold labels come ONLY from patch/test_patch; they are never used as input.
    df["gold_files"] = df["patch"].map(files_in_patch)
    df["gold_test_files"] = df["test_patch"].map(files_in_patch)
    if not all_repos:
        df = df[df["repo"].isin(cfg["repos"])]
    return df.sort_values("created_at").reset_index(drop=True)


def main() -> int:
    cfg = load_config()
    df_all = load_instances(cfg, all_repos=True)
    print(f"SWE-bench Lite ({cfg['data']['split']} split, rev {cfg['data']['revision'][:8]}): "
          f"{len(df_all)} instances, {df_all['repo'].nunique()} repos\n")
    counts = df_all["repo"].value_counts()
    chosen = set(cfg["repos"])
    print(f"{'repo':<32}{'n':>5}  in config")
    for repo, n in counts.items():
        print(f"{repo:<32}{n:>5}  {'yes' if repo in chosen else ''}")
    sub = df_all[df_all["repo"].isin(chosen)]
    print(f"\nSelected repos: {len(sub)} instances")
    print(f"Gold source files per instance: mean {sub['gold_files'].map(len).mean():.2f}, "
          f"max {sub['gold_files'].map(len).max()}")
    print(f"Gold test files per instance:   mean {sub['gold_test_files'].map(len).mean():.2f}, "
          f"max {sub['gold_test_files'].map(len).max()}")
    print(f"Date range: {sub['created_at'].min().date()} to {sub['created_at'].max().date()}")

    # Save per-repo counts so the README table comes from a file, not by hand.
    table = df_all.groupby("repo").agg(
        instances=("instance_id", "size"),
        gold_files_mean=("gold_files", lambda s: round(s.map(len).mean(), 2)),
        gold_files_max=("gold_files", lambda s: s.map(len).max()),
        first=("created_at", lambda s: s.min().date()),
        last=("created_at", lambda s: s.max().date()),
    ).sort_values("instances", ascending=False)
    table["dev_repo"] = table.index.isin(chosen)
    out = ROOT / "results" / "dataset_counts.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out)
    print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
