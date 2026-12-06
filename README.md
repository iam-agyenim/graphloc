# graphloc

**Does a code dependency graph help find the files a bug fix needs to change?**

A pilot study of file-level bug localization on [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite): 300 real GitHub issues from 12 open-source Python projects.

> **Status (December 2026):** data pipeline, parser and code graph are done and tested. Retrieval baselines and the graph method are in progress. Every number on this page is produced by a script in this repo, and the results section is filled in only as experiments finish. Negative results will be reported as they are.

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

*In progress.* The main table goes here once test-split results exist:

| Method | Acc@1 | Acc@5 | Recall@10 | MRR |
|---|---|---|---|---|
| BM25 (B1) | – | – | – | – |
| BM25 + mentions (B2) | – | – | – | – |
| BM25 + graph (G1) | – | – | – | – |

### Affected tests (RQ2) and error analysis (RQ3)

*In progress.*

## Reproduce

Requires Python 3.11 and git. No GPU needed.

```bash
git clone https://github.com/iam-agyenim/graphloc.git && cd graphloc
make setup   # virtual environment with pinned dependencies
make data    # download SWE-bench Lite (pinned revision) → results/dataset_counts.csv
make index   # clone repos, build one graph per issue → results/graph_stats.csv
make figures # regenerate the charts in results/figures/ from the CSVs
make test    # unit tests for gold labels, parser and graph
```

The dataset is pinned to a fixed Hugging Face revision, and all settings live in [`config.yaml`](config.yaml).

## Repository layout

```
graphloc/
  data.py          load SWE-bench Lite, gold files from patches
  repo.py          read code at base_commit from bare git clones
  parse.py         AST parser: imports, definitions, calls
  graph.py         file-level graph with typed, weighted edges
  build_graphs.py  build and cache a graph per issue, write stats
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

## Credit
All experiments were designed, run and checked by me. Built with help from AI coding assistants.

- **Data:** SWE-bench Lite. C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, K. Narasimhan. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR 2024.
- **Libraries:** networkx, rank-bm25, pandas, pyarrow, numpy, matplotlib, PyYAML, requests, pytest.
