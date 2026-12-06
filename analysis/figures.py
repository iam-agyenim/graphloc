"""Make the README figures from committed results files.

Run: python -m analysis.figures   (or `make figures`)
Writes PNGs to results/figures/. Every chart reads only from results/*.csv or
cached graphs, so it can be regenerated at any time.

Colors: a fixed categorical palette, checked for colour-blind separation.
Identity never relies on colour alone: every chart has a legend or direct labels.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402

from graphloc.build_graphs import graph_path  # noqa: E402
from graphloc.config import ROOT, load_config  # noqa: E402
from graphloc.data import load_instances  # noqa: E402
from graphloc.graph import load_graph  # noqa: E402

OUT = ROOT / "results" / "figures"

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _clean(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def issues_per_repo() -> None:
    df = pd.read_csv(ROOT / "results" / "dataset_counts.csv").sort_values("instances")
    labels = [r.split("/")[1] + ("  (dev)" if d else "") for r, d in zip(df.repo, df.dev_repo)]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.barh(labels, df.instances, color=BLUE, height=0.62)
    for b, n in zip(bars, df.instances):
        ax.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, str(n),
                va="center", fontsize=9, color=TEXT)
    _clean(ax)
    ax.set_xlabel("Issues")
    ax.set_title(f"SWE-bench Lite: {df.instances.sum()} issues across {len(df)} repositories")
    fig.text(0.01, 0.01, "(dev) = small repos used to build the pipeline. "
             "Source: results/dataset_counts.csv", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "issues_per_repo.png", dpi=200)
    plt.close(fig)


def edge_composition() -> None:
    df = pd.read_csv(ROOT / "results" / "graph_stats.csv")
    med = df.groupby("repo").median(numeric_only=True)
    parts = pd.DataFrame({
        "imports": med.e_imports + med.e_imports_reverse,
        "calls": med.e_calls + med.e_calls_reverse,
        "tests": med.e_tests,
        "same_dir": med.e_same_dir,
    })
    share = parts.div(parts.sum(axis=1), axis=0) * 100
    colors = {"imports": BLUE, "calls": ORANGE, "tests": AQUA, "same_dir": YELLOW}
    ink = {"imports": "white", "calls": "white", "tests": TEXT, "same_dir": TEXT}

    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    names = [r.split("/")[1] for r in share.index]
    left = pd.Series(0.0, index=share.index)
    for col in share.columns:
        ax.barh(names, share[col], left=left, color=colors[col], height=0.5,
                edgecolor=SURFACE, linewidth=2, label=col)
        for i, (v, l) in enumerate(zip(share[col], left)):
            if v >= 7:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        fontsize=9, color=ink[col])
        left += share[col]
    _clean(ax)
    ax.grid(False)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.invert_yaxis()
    ax.set_title("What the code graph is made of (median issue, by edge type)")
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "edge_composition.png", dpi=200)
    plt.close(fig)


def example_graph(instance_id: str = "pallets__flask-5063") -> None:
    """Draw the gold file's neighbourhood in one real graph (same_dir edges hidden)."""
    cfg = load_config()
    inst = load_instances(cfg).query("instance_id == @instance_id").iloc[0]
    g = load_graph(graph_path(cfg, inst.repo, inst.base_commit))
    gold, gold_test = inst.gold_files[0], inst.gold_test_files[0]

    strong = nx.Graph()
    for u, v, d in g.edges(data=True):
        if set(d["types"]) - {"same_dir"}:
            strong.add_edge(u, v)
    nodes = {gold} | set(strong.neighbors(gold))
    sub = strong.subgraph(nodes)
    # Fixed file in the centre, neighbours in a ring: tests on one side, source on the other.
    ring = sorted(set(sub) - {gold}, key=lambda n: (g.nodes[n]["is_test"], n))
    pos = nx.shell_layout(sub, nlist=[[gold], ring], scale=1.0)
    r = max(max(abs(x), abs(y)) for x, y in pos.values())

    def kind(n):
        if n == gold:
            return "gold"
        return "test" if g.nodes[n]["is_test"] else "source"

    style = {"gold": (ORANGE, 520), "source": (BLUE, 170), "test": (AQUA, 170)}
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    nx.draw_networkx_edges(sub, pos, ax=ax, edge_color="#c9c8c2", width=0.8)
    for k, label in [("source", "source file"), ("test", "test file"),
                     ("gold", "file the real fix changed")]:
        ns = [n for n in sub if kind(n) == k]
        color, size = style[k]
        nx.draw_networkx_nodes(sub, pos, nodelist=ns, node_color=color, node_size=size,
                               edgecolors=SURFACE, linewidths=2, ax=ax, label=label)
    for n in sub:
        x, y = pos[n]
        name = n.split("/")[-1]
        if name == "__init__.py" or (name == "app.py" and n.startswith("examples/")):
            name = "/".join(n.split("/")[-2:])
        off = (0, 0) if n == gold else (x / r * 14, y / r * 14)
        ax.annotate(name, (x, y), xytext=(off if n != gold else (0, 15)), textcoords="offset points",
                    ha="center" if abs(x) < 0.3 or n == gold else ("left" if x > 0 else "right"),
                    va="center", fontsize=9, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_axis_off()
    ax.set_xlim(-1.75 * r, 1.75 * r)
    ax.set_ylim(-1.2 * r, 1.2 * r)
    ax.set_title(f"Neighbours of the fixed file in one real issue ({instance_id})")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3,
              fontsize=9, markerscale=0.8)
    fig.text(0.01, 0.01, f"{len(sub) - 1} files linked to {gold} by imports, calls or tests "
             "(same-folder links hidden).", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "example_graph.png", dpi=200)
    plt.close(fig)


def main_results() -> None:
    """Test-split Acc@1, Acc@5 and MRR per method, with 95% bootstrap CIs."""
    path = ROOT / "results" / "main.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    metrics = [("acc@1", "Acc@1"), ("acc@5", "Acc@5"), ("mrr", "MRR")]
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    n_m, width = len(metrics), 0.26
    names = [m.split(" ", 1)[0] + "\n" + m.split(" ", 1)[1] for m in df.method]
    xs = range(len(df))
    for j, ((col, label), color) in enumerate(zip(metrics, colors)):
        pos = [x + (j - 1) * width for x in xs]
        vals = df[col].to_numpy()
        err = [vals - df[f"{col}_lo"].to_numpy(), df[f"{col}_hi"].to_numpy() - vals]
        ax.bar(pos, vals, width - 0.03, color=color, label=label, edgecolor=SURFACE, linewidth=2)
        ax.errorbar(pos, vals, yerr=err, fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2.5)
    _clean(ax, grid_axis="y")
    ax.set_xticks(list(xs), names, fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_title(f"File-level bug localization, held-out test split (n = {int(df.n[0])})")
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=9)
    fig.text(0.01, 0.01, "Bars: mean over test issues. Whiskers: 95% bootstrap CI (1,000 resamples). "
             "Source: results/main.csv", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "main_results.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    issues_per_repo()
    edge_composition()
    example_graph()
    main_results()
    for p in sorted(OUT.glob("*.png")):
        print(f"wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
