# graphloc

A pilot study of graph-based bug localization: does adding a repository dependency graph to text retrieval help find the files a bug fix changes?

Status: in progress (data loading done). No results yet.

## Setup

```bash
make setup   # creates .venv and installs pinned requirements (Python 3.11)
make data    # downloads SWE-bench Lite (pinned revision) and prints instances per repo
make test    # unit tests
```

## Credit

Built by Richmond Agyenim-Boateng with help from AI coding assistants. All experiments were designed, run and checked by me.

Data: [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) (Jimenez et al., SWE-bench). Libraries: pandas, pyarrow, networkx, rank-bm25, numpy, matplotlib, PyYAML, requests, pytest.
