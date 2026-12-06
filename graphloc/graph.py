"""Build a file-level code graph with networkx.

Nodes are .py files. Edges carry a weight per edge type; the total `weight`
on an edge is the sum over its types (each type counted once per edge).

Edge types (weights come from config.yaml -> graph.edge_weights):
  imports          A imports B                      A -> B
  imports_reverse  the same import, read backwards  B -> A
  calls            a call in A resolves to B         A -> B
  calls_reverse    the same call, read backwards     B -> A
  tests            test file <-> source file it tests (by name or by import), both ways
  same_dir         files in the same folder, both ways
"""
from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path, PurePosixPath

import networkx as nx

from graphloc.parse import FileInfo, module_index, parse_repo, resolve_module, resolved_imports

# Method names of built-in types (dict.update, list.append, str.split, ...).
# A call like `d.update()` is almost always on a built-in, so we never link it
# by name alone. Without this, flask's cli.py got a false "calls" edge to an
# example app's `update` view function.
BUILTIN_METHOD_NAMES = {
    n for t in (dict, list, str, set, bytes, tuple, int, float, object) for n in dir(t)
}

EDGE_TYPES = ["imports", "imports_reverse", "calls", "calls_reverse", "tests", "same_dir"]


def is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return name.startswith("test_") or name.endswith("_test.py")


def stem_under_test(path: str) -> str:
    """test_app.py -> app, app_test.py -> app."""
    stem = PurePosixPath(path).stem
    if stem.startswith("test_"):
        return stem[5:]
    if stem.endswith("_test"):
        return stem[:-5]
    return stem


def _add(g: nx.DiGraph, u: str, v: str, etype: str, w: float) -> None:
    if u == v or w <= 0:
        return
    if not g.has_edge(u, v):
        g.add_edge(u, v, types={}, weight=0.0)
    types = g[u][v]["types"]
    if etype not in types:
        types[etype] = w
        g[u][v]["weight"] += w


def _alias_map(info: FileInfo) -> dict[str, str]:
    out: dict[str, str] = {}
    for imp in info.imports:
        out.update(imp.alias)
    return out


def resolve_calls(infos: dict[str, FileInfo], idx: dict[str, str], unique_names: bool) -> set[tuple[str, str]]:
    """Best-effort call resolution. Returns (caller_file, callee_file) pairs.

    1. Through imports: if `x.f()` or `f()` uses a name the file imported,
       replace it with the imported target and look that up as a module path.
    2. Unique names (optional): if the called name is not defined or imported
       locally, but exactly one other file defines a function/method with that
       name, link to it. This catches `obj.method()` calls where we cannot know
       the type of `obj`. Names starting with "_", very short names, and
       method names of built-in types (update, append, ...) are skipped.
    """
    definers: dict[str, set[str]] = defaultdict(set)
    for path, info in infos.items():
        for f in info.functions:
            definers[f].add(path)
        for m in info.methods:
            definers[m.split(".", 1)[1]].add(path)
        for c in info.classes:
            definers[c].add(path)

    pairs: set[tuple[str, str]] = set()
    for path, info in infos.items():
        aliases = _alias_map(info)
        local = set(info.functions) | set(info.classes) | {m.split(".", 1)[1] for m in info.methods}
        for call in info.calls:
            if call.dotted:
                head, _, rest = call.dotted.partition(".")
                if head in aliases:
                    target = aliases[head] + ("." + rest if rest else "")
                    callee, _ = resolve_module(target, idx)
                    if callee and callee != path:
                        pairs.add((path, callee))
                    continue
            if not unique_names or call.name in local or call.name in aliases:
                continue
            if call.name.startswith("_") or len(call.name) < 4 or call.name in BUILTIN_METHOD_NAMES:
                continue
            owners = definers.get(call.name, set()) - {path}
            if len(owners) == 1 and len(definers[call.name]) == 1:
                pairs.add((path, next(iter(owners))))
    return pairs


def structural_edges(files: dict[str, str], infos: dict[str, FileInfo], idx: dict[str, str],
                     unique_names: bool = True) -> dict[str, set[tuple[str, str]]]:
    """The directed pairs behind each non-folder edge type.

    imports: (A, B) when A imports B.  calls: (A, B) when a call in A resolves to B.
    tests:   (T, S) when test file T matches source S by name or imports it.
    Reverse edges and same-folder edges are derived from these and the paths.
    """
    imports = {(a, b) for a, info in infos.items() for b in resolved_imports(info, idx)}
    calls = resolve_calls(infos, idx, unique_names)

    by_stem: dict[str, list[str]] = defaultdict(list)
    for p in files:
        if not is_test_file(p) and not p.endswith("__init__.py"):
            by_stem[PurePosixPath(p).stem].append(p)
    imported_by: dict[str, set[str]] = defaultdict(set)
    for a, b in imports:
        imported_by[a].add(b)
    tests: set[tuple[str, str]] = set()
    for t in files:
        if is_test_file(t):
            linked = set(by_stem.get(stem_under_test(t), []))
            linked |= {s for s in imported_by[t] if not is_test_file(s)}
            tests |= {(t, s) for s in linked}
    return {"imports": imports, "calls": calls, "tests": tests}


def build_graph(files: dict[str, str], weights: dict[str, float], unique_names: bool = True) -> nx.DiGraph:
    infos = parse_repo(files)
    idx = module_index(infos)
    g = nx.DiGraph()
    for path, info in infos.items():
        g.add_node(path, is_test=is_test_file(path), parse_ok=info.parse_ok)

    edges = structural_edges(files, infos, idx, unique_names)
    for a, b in edges["imports"]:
        _add(g, a, b, "imports", weights["imports"])
        _add(g, b, a, "imports_reverse", weights["imports_reverse"])
    for a, b in edges["calls"]:
        _add(g, a, b, "calls", weights["calls"])
        _add(g, b, a, "calls_reverse", weights.get("calls_reverse", 0.0))
    for t, s in edges["tests"]:
        _add(g, t, s, "tests", weights["tests"])
        _add(g, s, t, "tests", weights["tests"])

    by_dir: dict[str, list[str]] = defaultdict(list)
    for p in files:
        by_dir[str(PurePosixPath(p).parent)].append(p)
    for members in by_dir.values():
        for a, b in permutations(members, 2):
            _add(g, a, b, "same_dir", weights["same_dir"])
    return g


def graph_stats(g: nx.DiGraph) -> dict[str, int]:
    counts = Counter(t for _, _, d in g.edges(data=True) for t in d["types"])
    stats = {
        "nodes": g.number_of_nodes(),
        "test_nodes": sum(1 for _, d in g.nodes(data=True) if d["is_test"]),
        "parse_failures": sum(1 for _, d in g.nodes(data=True) if not d["parse_ok"]),
        "edges": g.number_of_edges(),
    }
    stats.update({f"e_{t}": counts.get(t, 0) for t in EDGE_TYPES})
    return stats


def save_graph(g: nx.DiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(g, f)


def load_graph(path: Path) -> nx.DiGraph:
    with open(path, "rb") as f:
        return pickle.load(f)
