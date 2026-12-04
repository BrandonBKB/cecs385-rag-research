"""Week 5 (retrieval half, preliminary): averages, two-way repeated-measures ANOVA,
H1 spread comparison, H2 confidence intervals, and charts for the deck.

Reads results/retrieval_heldout.csv. Answer-correctness analysis (H3) waits on
the answer-generation run.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM

from pipeline import ROOT

RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

CHUNKERS = ["fixed", "breakpoint", "cluster"]
CHUNKER_LABEL = {"fixed": "Fixed-size", "breakpoint": "Breakpoint\nsemantic",
                 "cluster": "Clustering\nsemantic"}
EMBEDDERS = ["minilm", "mpnet", "bge-large"]
EMB_LABEL = {"minilm": "all-MiniLM-L6-v2", "mpnet": "all-mpnet-base-v2",
             "bge-large": "bge-large-en-v1.5"}
# dark-surface categorical slots 1-3 (validated as an all-pairs set)
EMB_COLOR = {"minilm": "#3987e5", "mpnet": "#d95926", "bge-large": "#199e70"}
SURFACE, INK, INK2, GRID = "#0b1730", "#f0efec", "#c3c2b7", "#2a3550"


def anova(df, dv):
    a = AnovaRM(df, depvar=dv, subject="qid", within=["chunker", "embedder"]).fit()
    t = a.anova_table.copy()
    t["partial_eta_sq"] = (t["F Value"] * t["Num DF"]) / (t["F Value"] * t["Num DF"] + t["Den DF"])
    return t


def h2_ci(df, dv="recall"):
    """Fixed minus each semantic chunker, per question averaged over embedders, in points."""
    wide = df.groupby(["qid", "chunker"])[dv].mean().unstack()
    out = {}
    for sem in ("breakpoint", "cluster"):
        d = (wide["fixed"] - wide[sem]) * 100
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        out[sem] = {"mean_diff_pts": round(d.mean(), 2), "ci95": [round(lo, 2), round(hi, 2)],
                    "within_2pts": bool(lo > -2 and hi < 2)}
    return out


def chart(df, path, title):
    m = df.groupby(["chunker", "embedder"]).recall.mean().unstack()[EMBEDDERS].loc[CHUNKERS] * 100
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    x = np.arange(len(CHUNKERS))
    w = 0.26
    for i, e in enumerate(EMBEDDERS):
        bars = ax.bar(x + (i - 1) * w, m[e].values, w * 0.92, color=EMB_COLOR[e],
                      label=EMB_LABEL[e], zorder=3)
        for b, v in zip(bars, m[e].values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center",
                    va="bottom", color=INK, fontsize=11)
    ax.set_xticks(x, [CHUNKER_LABEL[c] for c in CHUNKERS], color=INK, fontsize=13)
    ax.set_ylabel("Evidence recall (%)", color=INK2, fontsize=12)
    ax.tick_params(axis="y", colors=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.set_ylim(0, max(m.values.max() * 1.18, 10))
    leg = ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=3)
    for t in leg.get_texts():
        t.set_color(INK)
    ax.set_title(title, color=INK, fontsize=14, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main():
    df = pd.read_csv(RES / "retrieval_heldout.csv")
    summary = {}

    cells = df.groupby(["chunker", "embedder"]).recall.mean().unstack()[EMBEDDERS].loc[CHUNKERS]
    print("Mean evidence recall, held-out (rows = chunker, cols = embedder)\n", (cells * 100).round(1))
    by_ds = df.groupby(["dataset", "chunker", "embedder"]).recall.mean().unstack()
    print("\nBy dataset\n", (by_ds * 100).round(1))
    (cells * 100).round(2).to_csv(RES / "table_recall_3x3.csv")
    (by_ds * 100).round(2).to_csv(RES / "table_recall_by_dataset.csv")

    emb_means = df.groupby("embedder").recall.mean() * 100
    chk_means = df.groupby("chunker").recall.mean() * 100
    summary["H1"] = {
        "embedder_means": emb_means.round(2).to_dict(),
        "chunker_means": chk_means.round(2).to_dict(),
        "embedder_spread_pts": round(emb_means.max() - emb_means.min(), 2),
        "chunker_spread_pts": round(chk_means.max() - chk_means.min(), 2),
    }
    summary["H1"]["supported"] = summary["H1"]["embedder_spread_pts"] > summary["H1"]["chunker_spread_pts"]
    summary["H2"] = h2_ci(df)

    t = anova(df, "recall")
    print("\nTwo-way repeated-measures ANOVA (recall)\n", t.round(4))
    t.to_csv(RES / "anova_recall.csv")
    summary["anova_recall"] = {k: {"F": round(r["F Value"], 2), "p": float(f"{r['Pr > F']:.3g}"),
                                   "partial_eta_sq": round(r["partial_eta_sq"], 3)}
                               for k, r in t.iterrows()}
    # instructor feedback: report each dataset separately as well as pooled
    for ds in ("legalbench", "financebench"):
        sub = df[df.dataset == ds]
        e = sub.groupby("embedder").recall.mean() * 100
        c = sub.groupby("chunker").recall.mean() * 100
        ta = anova(sub, "recall")
        ta.to_csv(RES / f"anova_recall_{ds}.csv")
        summary[f"H1_{ds}"] = {
            "n_questions": int(sub.qid.nunique()),
            "embedder_means": e.round(2).to_dict(), "chunker_means": c.round(2).to_dict(),
            "embedder_spread_pts": round(e.max() - e.min(), 2),
            "chunker_spread_pts": round(c.max() - c.min(), 2),
            "anova": {k: {"F": round(r["F Value"], 2), "p": float(f"{r['Pr > F']:.3g}"),
                          "partial_eta_sq": round(r["partial_eta_sq"], 3)} for k, r in ta.iterrows()},
            "H2": h2_ci(sub),
        }

    cost_path = RES / "indexing_cost.csv"
    if cost_path.exists():
        cost = pd.read_csv(cost_path)
        summary["indexing_seconds"] = {
            "chunking": cost[cost.stage == "chunking"].groupby("chunker").seconds.sum().round(1).to_dict(),
            "embedding": cost[cost.stage == "embedding"].groupby(["chunker", "embedder"]).seconds.sum()
                         .round(1).unstack().to_dict(),
        }

    (RES / "summary_retrieval.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n", json.dumps({k: v for k, v in summary.items() if k != "anova_recall"}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    chart(df, FIG / "recall_3x3.png", "Evidence recall on 741 held-out questions")
    for ds, name in (("legalbench", "LegalBench-RAG mini"), ("financebench", "FinanceBench")):
        chart(df[df.dataset == ds], FIG / f"recall_3x3_{ds}.png", f"Evidence recall, {name}")
    print("figures written")


if __name__ == "__main__":
    main()
