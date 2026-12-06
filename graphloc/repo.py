"""Access repository code exactly as it was at an instance's base_commit.

We keep one bare clone per repo (data/repos/<owner>__<name>.git) and read files
straight out of git's object store for a given commit. Nothing is checked out,
so there is no working tree that could accidentally contain later code, and
no disk is spent on one copy per instance.

Leakage guard: every read goes through a specific commit hash, and callers only
ever pass `base_commit` (the commit before the fix).
"""
from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path

import requests

from graphloc.config import ROOT, load_config


def repo_dir(repo: str, cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["data"]["repos_dir"] / (repo.replace("/", "__") + ".git")


def ensure_clone(repo: str, cfg: dict | None = None) -> Path:
    """Bare-clone https://github.com/<repo> once; reuse it afterwards."""
    path = repo_dir(repo, cfg)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--bare", "--quiet", f"https://github.com/{repo}.git", str(path)],
            check=True,
        )
    return path


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--git-dir", str(path), *args], check=True, capture_output=True, text=True
    ).stdout


def has_commit(path: Path, commit: str) -> bool:
    r = subprocess.run(
        ["git", "--git-dir", str(path), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
    )
    return r.returncode == 0


def list_files(path: Path, commit: str, suffix: str = ".py") -> list[str]:
    """All file paths in the tree at `commit` ending with `suffix`."""
    out = _git(path, "ls-tree", "-r", "--name-only", commit)
    return [p for p in out.splitlines() if p.endswith(suffix)]


def read_files(path: Path, commit: str, paths: list[str]) -> dict[str, str]:
    """Read many files at `commit` in one `git cat-file --batch` call.

    Returns {path: text}. Bytes that are not valid UTF-8 are replaced, which is
    fine for search and parsing.
    """
    if not paths:
        return {}
    request = "".join(f"{commit}:{p}\n" for p in paths).encode()
    raw = subprocess.run(
        ["git", "--git-dir", str(path), "cat-file", "--batch"],
        input=request, check=True, capture_output=True,
    ).stdout
    result: dict[str, str] = {}
    pos = 0
    for p in paths:
        nl = raw.index(b"\n", pos)
        header = raw[pos:nl].split()
        pos = nl + 1
        if header[-1] == b"missing":
            continue
        size = int(header[2])
        result[p] = raw[pos:pos + size].decode("utf-8", errors="replace")
        pos += size + 1  # content is followed by a newline
    return result


def snapshot_archive(repo: str, commit: str) -> dict[str, str]:
    """{path: source} for every .py file, streamed from GitHub's archive of `commit`.

    Nothing is written to disk: the .tar.gz is decompressed as it downloads and
    only .py files are kept in memory. The archive is GitHub's export of exactly
    that commit, so the leakage guarantee is the same as reading the clone.
    """
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        files: dict[str, str] = {}
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".py"):
                    rel = m.name.split("/", 1)[1]  # drop the "<repo>-<sha>/" prefix
                    files[rel] = tf.extractfile(m).read().decode("utf-8", errors="replace")
    return files


def snapshot(repo: str, commit: str, cfg: dict | None = None) -> dict[str, str]:
    """{path: source} for every .py file in `repo` at `commit`.

    Uses a local bare clone when one exists (or when data.source is "clone"),
    otherwise streams the commit archive ("archive" needs almost no disk).
    """
    cfg = cfg or load_config()
    source = cfg["data"].get("source", "auto")
    if source == "archive" or (source == "auto" and not repo_dir(repo, cfg).exists()):
        return snapshot_archive(repo, commit)
    path = ensure_clone(repo, cfg)
    if not has_commit(path, commit):
        raise ValueError(f"{repo}: commit {commit} not found in clone")
    return read_files(path, commit, list_files(path, commit))
