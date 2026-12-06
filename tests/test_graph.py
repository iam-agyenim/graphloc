from graphloc.graph import build_graph, graph_stats, is_test_file, stem_under_test

W = {"imports": 1.0, "imports_reverse": 0.5, "calls": 1.0, "calls_reverse": 0.5,
     "tests": 1.0, "same_dir": 0.2}

FILES = {
    "src/pkg/__init__.py": "",
    "src/pkg/app.py": "from pkg import helpers\n\ndef run():\n    return helpers.clean(1)\n",
    "src/pkg/helpers.py": "def clean(x):\n    return x\n\nclass Store:\n    def persist_all(self): pass\n",
    "src/pkg/worker.py": "def go(store):\n    store.persist_all()\n",
    "tests/test_app.py": "def test_run(): pass\n",
    "tests/test_misc.py": "from pkg.helpers import clean\n",
}


def g():
    return build_graph(FILES, W)


def test_test_file_detection():
    assert is_test_file("tests/test_app.py") and is_test_file("x/app_test.py")
    assert not is_test_file("src/pkg/app.py")
    assert stem_under_test("tests/test_app.py") == "app" and stem_under_test("app_test.py") == "app"


def test_import_edges_both_directions_with_weights():
    e = g()["src/pkg/app.py"]["src/pkg/helpers.py"]["types"]
    assert e["imports"] == 1.0
    assert g()["src/pkg/helpers.py"]["src/pkg/app.py"]["types"]["imports_reverse"] == 0.5


def test_calls_through_import_alias():
    assert "calls" in g()["src/pkg/app.py"]["src/pkg/helpers.py"]["types"]


def test_calls_by_unique_method_name():
    # worker.py never imports helpers, but persist_all is defined only in helpers.py
    assert "calls" in g()["src/pkg/worker.py"]["src/pkg/helpers.py"]["types"]
    g2 = build_graph(FILES, W, unique_names=False)
    assert not g2.has_edge("src/pkg/worker.py", "src/pkg/helpers.py") or \
        "calls" not in g2["src/pkg/worker.py"]["src/pkg/helpers.py"]["types"]


def test_tests_edges_by_name_and_by_import():
    graph = g()
    assert "tests" in graph["tests/test_app.py"]["src/pkg/app.py"]["types"]
    assert "tests" in graph["src/pkg/app.py"]["tests/test_app.py"]["types"]
    assert "tests" in graph["tests/test_misc.py"]["src/pkg/helpers.py"]["types"]


def test_same_dir_and_total_weight():
    graph = g()
    assert graph["tests/test_app.py"]["tests/test_misc.py"]["types"] == {"same_dir": 0.2}
    e = graph["src/pkg/app.py"]["src/pkg/helpers.py"]
    assert abs(e["weight"] - sum(e["types"].values())) < 1e-9


def test_stats():
    s = graph_stats(g())
    assert s["nodes"] == 6 and s["test_nodes"] == 2 and s["parse_failures"] == 0
    assert s["e_imports"] >= 2


def test_builtin_method_names_not_linked_by_name():
    files = {"a.py": "d = {}\nd.update(x=1)\n", "views.py": "def update(): pass\n"}
    graph = build_graph(files, W)
    assert not (graph.has_edge("a.py", "views.py") and "calls" in graph["a.py"]["views.py"]["types"])
