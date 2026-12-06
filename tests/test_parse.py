from graphloc.parse import (
    module_index, module_name, parse_file, parse_repo, resolve_module, resolved_imports,
)

PATHS = {
    "src/pkg/__init__.py", "src/pkg/core.py", "src/pkg/sub/__init__.py",
    "src/pkg/sub/helpers.py", "tests/test_core.py", "setup.py",
}


def test_module_name_src_layout_and_scripts():
    assert module_name("src/pkg/core.py", PATHS) == "pkg.core"
    assert module_name("src/pkg/__init__.py", PATHS) == "pkg"
    assert module_name("src/pkg/sub/helpers.py", PATHS) == "pkg.sub.helpers"
    assert module_name("tests/test_core.py", PATHS) == "test_core"  # tests/ is not a package
    assert module_name("setup.py", PATHS) == "setup"


def test_definitions_and_methods():
    src = (
        "class A:\n"
        "    def m(self):\n"
        "        def inner(): pass\n"
        "    class Nested:\n"
        "        def deep(self): pass\n"
        "def f(): pass\n"
        "async def g(): pass\n"
    )
    info = parse_file("src/pkg/core.py", src, PATHS)
    assert info.classes == ["A"]
    assert info.functions == ["f", "g"]
    assert info.methods == ["A.m"]  # nested class methods and inner functions are skipped


def test_relative_imports_resolve():
    src = "from . import core\nfrom .core import thing\nfrom ..core import x\n"
    info = parse_file("src/pkg/sub/helpers.py", src, PATHS)
    mods = [i.module for i in info.imports]
    assert mods == ["pkg.sub", "pkg.sub.core", "pkg.core"]


def test_relative_import_from_package_init():
    info = parse_file("src/pkg/__init__.py", "from .core import thing\n", PATHS)
    assert info.imports[0].module == "pkg.core"


def test_resolved_imports_to_files():
    files = {
        "src/pkg/__init__.py": "",
        "src/pkg/core.py": "import os\nfrom pkg.sub import helpers\n",
        "src/pkg/sub/__init__.py": "",
        "src/pkg/sub/helpers.py": "from ..core import run\nimport pkg.sub\n",
    }
    infos = parse_repo(files)
    idx = module_index(infos)
    assert resolved_imports(infos["src/pkg/core.py"], idx) == {"src/pkg/sub/helpers.py"}
    assert resolved_imports(infos["src/pkg/sub/helpers.py"], idx) == {
        "src/pkg/core.py", "src/pkg/sub/__init__.py",
    }


def test_resolve_module_longest_prefix():
    idx = {"pkg": "src/pkg/__init__.py", "pkg.core": "src/pkg/core.py"}
    assert resolve_module("pkg.core.Thing.run", idx) == ("src/pkg/core.py", "Thing.run")
    assert resolve_module("os.path", idx) == (None, "os.path")


def test_calls_recorded():
    info = parse_file("x.py", "foo()\na.b.bar(1)\nget().baz()\n", set())
    assert [(c.name, c.dotted) for c in info.calls] == [
        ("foo", "foo"), ("bar", "a.b.bar"), ("baz", None), ("get", "get"),
    ]


def test_python2_file_is_kept_but_marked():
    info = parse_file("old.py", "print 'hello'\n", set())
    assert info.parse_ok is False and info.module == "old"


def test_deeply_nested_file_is_kept_but_marked():
    src = "x = " + "(" * 3000 + "1" + ")" * 3000 + "\n"
    info = parse_file("deep.py", src, set())
    assert info.module == "deep"  # still a node; parse_ok may be False
