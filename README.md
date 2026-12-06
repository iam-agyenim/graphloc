# graphloc

**Does a code dependency graph help find the files a bug fix needs to change?**

A pilot study of file-level bug localization on [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite): 300 real GitHub issues from 12 open-source Python projects.

> **Main result (RQ1):** on the 90 most recent issues (held out from all tuning), adding the code graph to text retrieval did **not** improve file-level localization (BM25 Acc@5 0.633 vs. 0.656 with the graph, not significant). Matching names mentioned in the issue text did help: Acc@5 rose from 0.633 to **0.756** (+12 points, 95% CI +4 to +20, sign test p = 0.003).
>
> **Status (December 2026):** RQ1 complete. RQ2 (affected tests) and RQ3 (error analysis) are next. Every number on this page is produced by a script in this repo.

---

## Motivation

When an AI coding agent gets a bug report, its first job is **localization**: finding which files need to change. If it picks the wrong file, everything after that is wasted. Most tools rank files by text or embedding similarity to the issue. That finds files that *look like* the bug report, but can miss files that are *connected* to them: the helper a function calls, the module it imports, the test that covers it.

This project measures whether adding those connections, as a graph over the repository, improves on text search alone.

## Research questions

| | Question |
|---|---|
| **RQ1** | Does adding a repository dependency graph to text retrieval improve file-level bug localization? |
| **RQ2** | Given the files a fix changes, can the graph find the affected **test files** better than name matching? |
| **RQ3** | When each method fails, why? (tagged error analysis) |

## Method

![The fixed file and its graph neighbours in one real issue](results/figures/example_graph.png)

*A real example. The issue `pallets__flask-5063` was fixed in `cli.py` (orange). Text search sees each file on its own; the graph also knows that `cli.py` is linked to `app.py`, `helpers.py` and its own tests. The question is whether those links help rank the right file higher.*

```mermaid
flowchart LR
    A[Issue text] --> B[Text retrieval<br/>BM25 + mention boost]
    R[Repo at base_commit] --> P[AST parser]
    P --> G[File graph<br/>imports · calls · tests · same_dir]
    B -->|top-k files as seeds| PPR[Personalized PageRank]
    G --> PPR
    B --> M[Combine scores<br/>λ·text + 1−λ·graph]
    PPR --> M
    M --> O[Ranked files]
```

1. **Code at the right moment.** Each issue is evaluated against the repository exactly as it was before the fix (`base_commit`), read directly from git's object store. No later code can leak in.
2. **Parser.** Python's built-in `ast` module extracts each file's imports (including relative imports), classes, functions, methods and call sites.
3. **Graph.** One node per `.py` file, with weighted edges:

   | Edge | Meaning | Weight |
   |---|---|---|
   | `imports` / reverse | A imports B | 1.0 / 0.5 |
   | `calls` / reverse | a call in A resolves to a definition in B | 1.0 / 0.5 |
   | `tests` | test file matches a source file by name or imports it | 1.0 |
   | `same_dir` | files share a folder | 0.2 |

4. **Retrieval methods** *(planned, not implemented yet; `graphloc/retrieve/` is still empty)*.

   | ID | Method |
   |---|---|
   | B1 | BM25 over file contents and path, with a code-aware tokenizer (splits `snake_case` / `camelCase`) |
   | B2 | Mention boost: exact matches of file paths, symbols and stack-trace lines named in the issue |
   | G1 | B1 results as seeds → personalized PageRank on the graph → weighted combination |
   | G2 | Same as G1, seeded from the best text method |

5. **Evaluation** *(planned)*. Acc@1/3/5, Recall@5/10 and MRR, overall and per repo, with 95% bootstrap confidence intervals (1,000 resamples) and paired significance tests. Weights, k, λ and damping are tuned **only** on the dev split.
6. **Time-based split** *(set in `config.yaml`; used once evaluation exists)*. Issues are sorted by creation date: the earliest 70% are used for tuning, and the latest 30% are held out for reporting. This mirrors deployment, where a tool is built on past issues and used on new ones. A random split is reported as a sanity check.

## Results

### Dataset (`results/dataset_counts.csv`)

| Repository | Issues | Date range |
|---|---:|---|
| django/django | 114 | 2019-01 – 2023-07 |
| sympy/sympy | 77 | 2016-07 – 2023-03 |
| matplotlib/matplotlib | 23 | 2020-11 – 2023-05 |
| scikit-learn/scikit-learn | 23 | 2017-12 – 2023-03 |
| pytest-dev/pytest | 17 | 2019-04 – 2023-06 |
| sphinx-doc/sphinx | 16 | 2020-05 – 2023-05 |
| astropy/astropy | 6 | 2017-12 – 2023-06 |
| psf/requests | 6 | 2012-09 – 2016-06 |
| pylint-dev/pylint | 6 | 2022-03 – 2022-12 |
| pydata/xarray | 5 | 2019-10 – 2021-04 |
| mwaskom/seaborn | 4 | 2022-06 – 2023-06 |
| pallets/flask | 3 | 2021-05 – 2023-04 |
| **Total** | **300** | |

![Issues per repository](results/figures/issues_per_repo.png)

**Finding:** every one of the 300 gold patches changes exactly **one** source file. For this benchmark, Acc@k and Recall@k are therefore the same number, and multi-file fixes cannot be studied with it.

### Code graphs (`results/graph_stats.csv`, development repos)

Median per issue, each graph built from the repository at that issue's `base_commit`:

| Repository | Files | Edges | imports | calls | tests | same_dir |
|---|---:|---:|---:|---:|---:|---:|
| pallets/flask | 80 | 1,190 | 172 | 181 | 112 | 882 |
| psf/requests | 83 | 1,895 | 218 | 157 | 23 | 1,750 |
| pytest-dev/pytest | 209 | 5,142 | 504 | 625 | 414 | 3,928 |

- **Coverage:** 26 of 26 gold source files are graph nodes, so the graph can reach every correct answer.
- **Parse failures:** rare, and all caused by Python 2 code. `psf__requests-863` (2012) has 15 such files. Seven pytest issues have one each, a Python 2 example file in pytest's own docs (`doc/en/example/py2py3/test_py2.py`). Those files stay in the graph as nodes, without parsed edges.
- **Observation:** same-folder links make up more than half of every graph (52–69% of edge links, chart below). Each is weak (weight 0.2), but there are so many that they could swamp the more meaningful import and call edges, so their weight is a key value to tune.

![Edge types in the code graph](results/figures/edge_composition.png)

### Localization (RQ1)

Test split: the latest 30% of issues by creation date (n = 90, from 2021-12-19 on). All settings were tuned on the earliest 70% (n = 210) only. 95% bootstrap confidence intervals in brackets (`results/main.csv`).

| Method | Acc@1 | Acc@5 | Recall@10 | MRR |
|---|---|---|---|---|
| B1: BM25 | 0.422 [0.31, 0.52] | 0.633 [0.54, 0.73] | 0.756 [0.67, 0.84] | 0.529 [0.44, 0.61] |
| B2: mentions only | 0.367 [0.27, 0.47] | 0.622 [0.52, 0.72] | 0.656 [0.56, 0.76] | 0.475 [0.39, 0.57] |
| B1+B2: BM25 + mentions | **0.489** [0.39, 0.59] | **0.756** [0.67, 0.83] | **0.811** [0.73, 0.89] | **0.612** [0.52, 0.70] |
| G1: BM25 + graph | 0.411 [0.31, 0.51] | 0.656 [0.56, 0.76] | 0.756 [0.67, 0.84] | 0.524 [0.44, 0.61] |
| G2: BM25 + mentions + graph | 0.478 [0.38, 0.58] | 0.756 [0.67, 0.83] | 0.800 [0.71, 0.88] | 0.607 [0.52, 0.69] |

![Main results with confidence intervals](results/figures/main_results.png)

**Paired tests on the test split** (`results/significance.json`, 1,000 bootstrap resamples plus an exact sign test):

| Comparison | Acc@5 difference [95% CI] | Sign test (wins/losses, p) | MRR difference [95% CI] |
|---|---|---|---|
| G1 vs. B1 (graph on BM25) | +0.022 [0.000, +0.056] | 2 / 0, p = 0.50 | −0.004 [−0.018, +0.006] |
| G2 vs. B1+B2 (graph on best text) | 0.000 [0.000, 0.000] | 0 / 0, p = 1.00 | −0.006 [−0.017, 0.000] |
| B1+B2 vs. B1 (mentions on BM25) | **+0.122 [+0.044, +0.200]** | **12 / 1, p = 0.003** | **+0.084 [+0.035, +0.138]** |

**What this shows**
- **The graph did not help.** On dev, the best graph setting improved BM25's MRR only from 0.613 to 0.620, and on the held-out test split that gain disappeared. For G2, tuning chose λ = 0.95: 95% text and only 5% graph, so the graph was nearly switched off.
- **Names in the issue text are the strongest signal we found.** Stack traces, module paths and function names written in the report point at the right file more reliably than the code's structure does.
- **A typical failure** (`sympy__sympy-23191`): the bug *appears* in `sympy.vector`, so BM25 ranks vector files first. The fix was in the pretty printer. Mentions found it (rank 2) because the issue calls `pretty_print()`. The graph walk spread out from the vector files and pushed the printer down to rank 7. Seeding from the symptom pulls the ranking toward the symptom's neighbourhood, not toward the cause.
- **Time vs. random split:** on a random 70/30 split, BM25 scores Acc@5 0.700 instead of 0.633 (`results/random_split.csv`). Results on shuffled data look better than on the newest issues, so the time split is the more honest estimate.
- **Per repo** (`results/per_repo.csv`): the mention gain is largest on matplotlib (Acc@5 0.50 → 0.77, n = 22) and sympy (0.70 → 1.00, n = 10). Most repos have fewer than 5 test issues, so per-repo numbers are noisy.

### Affected tests (RQ2) and error analysis (RQ3)

*Next.*

## Reproduce

Requires Python 3.11 and git. No GPU needed.

```bash
git clone https://github.com/iam-agyenim/graphloc.git && cd graphloc
make setup   # virtual environment with pinned dependencies
make data    # download SWE-bench Lite (pinned revision) → results/dataset_counts.csv
make index   # build one graph per issue for the dev repos → results/graph_stats.csv
make features # score all 300 issues (streams each commit from GitHub, 4 parallel workers)
make eval    # tune on dev, report on test → results/main.csv, significance.json, ...
make figures # regenerate the charts in results/figures/ from the CSVs
make test    # unit tests (28)
```

The dataset is pinned to a fixed Hugging Face revision, and all settings live in [`config.yaml`](config.yaml).

## Repository layout

```
graphloc/
  data.py          load SWE-bench Lite, gold files from patches
  repo.py          code at base_commit: bare clone, or streamed GitHub archive
  parse.py         AST parser: imports, definitions, calls
  graph.py         file-level graph with typed, weighted edges
  build_graphs.py  build and cache a graph per issue, write stats
  tokenize.py      code-aware tokenizer (splits snake_case / camelCase)
  retrieve/        bm25.py, mentions.py, graph_rerank.py (personalized PageRank)
  features.py      per-issue scores and graph edges, computed once and cached
  metrics.py       Acc@k, Recall@k, MRR, bootstrap CIs, paired tests
  run_eval.py      time split, dev-only tuning, test-split report
analysis/
  figures.py       charts for this README, made from results/*.csv
results/           committed CSV outputs and figures (every number above comes from here)
tests/             pytest unit tests
```

## Limitations

- **Small sample:** 300 issues, all single-file fixes, from 12 Python projects. Two repos (django, sympy) make up 64% of the data.
- **Static analysis:** call resolution is best effort. Dynamic imports, plugins and calls on objects of unknown type are partly or fully missed.
- **File level only:** no function-level localization yet.
- **Tuning:** weights tuned on older issues may not transfer to newer ones. The time split exists to measure exactly this.
- **Small test set:** 90 test issues give wide confidence intervals (about ±10 points on Acc@5). A small graph effect could exist and still be invisible here.
- **One graph design:** a file-level graph with personalized PageRank seeded from text results. Other designs (function-level nodes, learned edge weights, letting an agent walk the graph) might behave differently.
- **No embedding baseline:** the optional embedding method (B3) was skipped, because it would add a large dependency (PyTorch).

## Credit
All experiments were designed, run and checked by me.

- **Data:** SWE-bench Lite. C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, K. Narasimhan. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR 2024.
- **Libraries:** networkx, rank-bm25, pandas, pyarrow, numpy, matplotlib, PyYAML, requests, pytest.
