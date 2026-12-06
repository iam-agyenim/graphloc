import numpy as np

from graphloc.features import is_test_path
from graphloc.metrics import bootstrap_ci, gold_ranks, paired_bootstrap, per_instance, sign_test
from graphloc.parse import module_index, parse_repo
from graphloc.retrieve.bm25 import bm25_scores
from graphloc.retrieve.graph_rerank import combine, normalize, ppr, seed_vector
from graphloc.retrieve.mentions import extract, mention_scores
from graphloc.tokenize import tokenize


def test_tokenizer_splits_identifiers_and_keeps_whole():
    toks = tokenize("QuerySet.bulk_create()")
    assert {"queryset", "query", "set", "bulk_create", "bulk", "create"} <= set(toks)
    assert "the" not in tokenize("the value")


def test_bm25_prefers_matching_file():
    # BM25's IDF is 0 for a word in exactly half the files, so use a corpus
    # with several files (real repos have hundreds).
    files = {"a/models.py": "class QuerySet: def bulk_create(self): pass",
             **{f"a/mod{i}.py": f"def render_page_{i}(): pass" for i in range(5)}}
    s = bm25_scores(list(files), files, "bulk_create is broken on QuerySet")
    assert s[0] > s[1:].max()


def test_mentions_stack_trace_module_and_symbol():
    files = {"django/__init__.py": "", "django/db/__init__.py": "",
             "django/db/query.py": "class QuerySet:\n    def only(self): pass\n",
             "django/db/other.py": "def helper(): pass\n"}
    infos = parse_repo(files)
    idx = module_index(infos)
    paths = sorted(files)
    text = 'File "/site-packages/django/db/query.py", line 3\nSee django.db.query and `QuerySet`.'
    s = mention_scores(paths, infos, idx, text)
    assert paths[int(np.argmax(s))] == "django/db/query.py"
    assert "query.py" not in extract(text)["dotted"]


def test_test_paths_excluded_from_candidates():
    assert is_test_path("tests/admin/models.py") and is_test_path("pkg/test_x.py")
    assert is_test_path("testing/python/fixtures.py")
    assert not is_test_path("django/test/testcases.py")  # django.test is library code


def test_ppr_sums_to_one_and_flows_along_edges():
    x = ppr(3, np.array([0, 1]), np.array([1, 2]), np.ones(2), np.array([0, 1, 2]),
            0.0, np.array([1.0, 0, 0]), 0.85)
    assert abs(x.sum() - 1) < 1e-9 and x[1] > 0 and x[2] > 0


def test_implicit_same_dir_equals_explicit_pairs():
    seeds = np.array([1.0, 0, 0])
    a = ppr(3, np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.array([0, 0, 0]), 0.2, seeds, 0.85)
    b = ppr(3, np.array([0, 0, 1, 1, 2, 2]), np.array([1, 2, 0, 2, 0, 1]), np.full(6, 0.2),
            np.array([0, 1, 2]), 0.0, seeds, 0.85)
    assert np.allclose(a, b)


def test_seed_vector_only_top_k_candidates():
    v = seed_vector(np.array([5.0, 9.0, 1.0, 7.0]), np.array([True, False, True, True]), 2)
    assert v[1] == 0 and v[2] == 0 and abs(v.sum() - 1) < 1e-9


def test_combine_lambda_one_is_text_ranking():
    cand = np.ones(3, bool)
    text, graph = np.array([1.0, 3.0, 2.0]), np.array([9.0, 0.0, 0.0])
    assert np.allclose(combine(text, graph, cand, 1.0), normalize(text, cand))


def test_ranks_metrics_and_tests():
    assert gold_ranks(np.array([0.1, 0.9, 0.5]), np.ones(3, bool), [2]) == [2]
    assert gold_ranks(np.array([0.1, 0.9]), np.array([True, False]), [1]) == [10**9]
    m = per_instance([2], 1)
    assert m["acc@1"] == 0 and m["acc@3"] == 1 and m["mrr"] == 0.5
    assert per_instance([10**9], 1)["mrr"] == 0
    assert sign_test(np.zeros(4), np.array([1, 1, 1, 0.0]))["wins"] == 3
    lo, hi = bootstrap_ci(np.array([0.0, 1.0] * 50))
    assert lo < 0.5 < hi
    assert paired_bootstrap(np.zeros(10), np.zeros(10))["diff"] == 0
