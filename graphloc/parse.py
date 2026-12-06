"""Parse Python files with the standard-library `ast` module.

For each file we extract:
  - its module name (e.g. src/flask/app.py -> flask.app)
  - imports, resolved to files inside the repo where possible
  - top-level classes and functions, plus methods (as Class.method)
  - call sites (best effort: we record the called name, not its type)
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from pathlib import PurePosixPath


@dataclass
class Import:
    module: str            # absolute dotted module after resolving relative dots
    names: list[str]       # names after "from m import ..."; empty for "import m"
    alias: dict[str, str]  # local name -> what it refers to (module or module.name)


@dataclass
class Call:
    name: str              # called name: "foo" for foo(), "bar" for x.y.bar()
    dotted: str | None     # full chain when it is plain names: "x.y.bar"; None for e.g. f().bar()


@dataclass
class FileInfo:
    path: str
    module: str
    is_package: bool                       # True for __init__.py
    parse_ok: bool = True
    imports: list[Import] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)  # top-level functions
    methods: list[str] = field(default_factory=list)    # "Class.method"
    calls: list[Call] = field(default_factory=list)


def module_name(path: str, all_paths: set[str]) -> str:
    """Dotted module name for `path`, found by walking up through packages.

    A directory is a package if it contains __init__.py. We stop at the first
    directory that is not a package, so src/flask/app.py -> flask.app because
    `src/` has no __init__.py, while testing/test_x.py -> test_x.
    """
    p = PurePosixPath(path)
    parts = [] if p.name == "__init__.py" else [p.stem]
    d = p.parent
    while str(d) != "." and f"{d}/__init__.py" in all_paths:
        parts.insert(0, d.name)
        d = d.parent
    return ".".join(parts)


def _resolve_relative(current: str, is_package: bool, level: int, module: str | None) -> str:
    """Turn `from ..x import y` into an absolute module name.

    `level` is the number of dots. One dot means "the current package". For a
    regular module a.b.c the current package is a.b; for a package's
    __init__.py (module a.b) the current package is a.b itself.
    """
    pkg = current.split(".") if current else []
    if not is_package:
        pkg = pkg[:-1]
    if level > 1:
        pkg = pkg[: len(pkg) - (level - 1)] if level - 1 <= len(pkg) else []
    if module:
        pkg = pkg + module.split(".")
    return ".".join(pkg)


sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))


class _Visitor(ast.NodeVisitor):
    def __init__(self, info: FileInfo):
        self.info = info
        self.class_stack: list[str] = []
        self.func_depth = 0

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            local = a.asname or a.name.split(".")[0]
            target = a.name if a.asname else a.name.split(".")[0]
            self.info.imports.append(Import(a.name, [], {local: target}))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            mod = _resolve_relative(self.info.module, self.info.is_package, node.level, node.module)
        else:
            mod = node.module or ""
        names = [a.name for a in node.names if a.name != "*"]
        alias = {(a.asname or a.name): f"{mod}.{a.name}" for a in node.names if a.name != "*"}
        self.info.imports.append(Import(mod, names, alias))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if not self.class_stack and self.func_depth == 0:
            self.info.classes.append(node.name)
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self.func_depth == 0:
            if len(self.class_stack) == 1:
                self.info.methods.append(f"{self.class_stack[0]}.{node.name}")
            elif not self.class_stack:
                self.info.functions.append(node.name)
        self.func_depth += 1
        self.generic_visit(node)
        self.func_depth -= 1

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Name):
            self.info.calls.append(Call(f.id, f.id))
        elif isinstance(f, ast.Attribute):
            parts = [f.attr]
            base = f.value
            while isinstance(base, ast.Attribute):
                parts.insert(0, base.attr)
                base = base.value
            dotted = ".".join([base.id, *parts]) if isinstance(base, ast.Name) else None
            self.info.calls.append(Call(f.attr, dotted))
        self.generic_visit(node)


def parse_file(path: str, source: str, all_paths: set[str]) -> FileInfo:
    """Parse one file. Files that fail to parse (e.g. Python 2 syntax in old
    commits) are kept with parse_ok=False so they still appear as graph nodes."""
    info = FileInfo(path, module_name(path, all_paths), path.endswith("__init__.py"))
    try:
        tree = ast.parse(source)
        _Visitor(info).visit(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        # RecursionError: some generated files nest expressions thousands of
        # levels deep; walking them exceeds Python's recursion limit.
        return FileInfo(path, info.module, info.is_package, parse_ok=False)
    return info


def module_index(infos: dict[str, FileInfo]) -> dict[str, str]:
    """Map dotted module name -> file path. If two files claim the same name
    (e.g. two top-level conftest.py-style scripts), keep the shorter path."""
    idx: dict[str, str] = {}
    for path, info in sorted(infos.items(), key=lambda kv: len(kv[0])):
        if info.module:
            idx.setdefault(info.module, path)
    return idx


def resolve_module(name: str, idx: dict[str, str]) -> tuple[str | None, str]:
    """Find the file for `name`, trying the longest prefix that exists.

    Returns (path or None, leftover) where leftover is the dotted part that was
    not a module, e.g. resolve("flask.app.Flask") -> ("src/flask/app.py", "Flask").
    """
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        mod = ".".join(parts[:i])
        if mod in idx:
            return idx[mod], ".".join(parts[i:])
    return None, name


def resolved_imports(info: FileInfo, idx: dict[str, str]) -> set[str]:
    """Files inside the repo that `info` imports."""
    out: set[str] = set()
    for imp in info.imports:
        if imp.names:
            # "from a.b import c": c may be a submodule (a/b/c.py) or a name in a.b
            for n in imp.names:
                path, _ = resolve_module(f"{imp.module}.{n}", idx)
                if path:
                    out.add(path)
        else:
            path, _ = resolve_module(imp.module, idx)
            if path:
                out.add(path)
    out.discard(info.path)
    return out


def parse_repo(files: dict[str, str]) -> dict[str, FileInfo]:
    all_paths = set(files)
    return {p: parse_file(p, src, all_paths) for p, src in files.items()}
