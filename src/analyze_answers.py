"""Week 5 (answer half): H3 and the retrieval-vs-answer failure breakdown.

Reads results/answers_heldout.jsonl (from run_answers.py), the primary grades
in results/answers_regraded.jsonl (from regrade.py: separate 14B judge), and
results/retrieval_heldout.csv. Uses only questions answered under all 9
setups, so the comparison stays fully crossed.

H3 (restated after proposal feedback): across the 9 setups, the range
(max - min) of mean answer correctness, in points, is smaller than the range
of mean evidence recall. Bootstrap 95% CIs resample questions.

Writes results/summary_answers.json, results/table_answers_3x3.csv and
figures/recall_vs_correct*.png.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.anova import AnovaRM

from pipeline import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"
CHUNKERS = ["fixed", "breakpoint", "cluster"]
EMBEDDERS = ["minilm", "mpnet", "bge-large"]
C_LAB = {"fixed": "Fixed", "breakpoint": "Breakpoint", "cluster": "Cluster"}
E_LAB = {"minilm": "MiniLM", "mpnet": "mpnet", "bge-large": "bge-large"}
B = 5000
RNG = np.random.default_rng(385)


def load():
    a = pd.read_json(RES / "answers_heldout.jsonl", lines=True)
    a = a.rename(columns={"correct": "correct_v1"})
    g = pd.read_json(RES / "answers_regraded.jsonl", lines=True)
    a = a.merge(g[["qid", "chunker", "embedder", "correct_v2"]], on=["qid", "chunker", "embedder"], how="inner")
    a["correct"] = a.correct_v2  # primary: separate 14B judge, reason-then-verdict rubric
    full = a.groupby("qid").size()
    a = a[a.qid.isin(full[full == 9].index)]
    r = pd.read_csv(RES / "retrieval_heldout.csv")
    df = a.merge(r[["qid", "chunker", "embedder", "recall", "doc_hit"]],
                 on=["qid", "chunker", "embedder"], how="left")
    df["correct"] = df.correct.astype(float)
    df["correct_v1"] = df.correct_v1.astype(float)
    df["not_found"] = df.answer.str.contains("Not found in the provided context", case=False)
    return df


def ranges(df):
    """Bootstrap the range across the 9 setups for recall and correctness."""
    qids = df.qid.unique()
    setups = [(c, e) for c in CHUNKERS for e in EMBEDDERS]
    rec = df.pivot_table(index="qid", columns=["chunker", "embedder"], values="recall")[setups].loc[qids].values
    cor = df.pivot_table(index="qid", columns=["chunker", "embedder"], values="correct")[setups].loc[qids].values
    rng_of = lambda m: (m.mean(0).max() - m.mean(0).min()) * 100
    obs = {"recall": rng_of(rec), "correct": rng_of(cor)}
    boots = {"recall": [], "correct": [], "diff": []}
    n = len(qids)
    for _ in range(B):
        i = RNG.integers(0, n, n)
        rr, cc = rng_of(rec[i]), rng_of(cor[i])
        boots["recall"].append(rr)
        boots["correct"].append(cc)
        boots["diff"].append(rr - cc)
    ci = {k: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
          for k, v in boots.items()}
    return {"recall_range_pts": round(obs["recall"], 2), "recall_range_ci95": ci["recall"],
            "correct_range_pts": round(obs["correct"], 2), "correct_range_ci95": ci["correct"],
            "diff_pts": round(obs["recall"] - obs["correct"], 2), "diff_ci95": ci["diff"],
            "share_boot_correct_range_smaller": round(float(np.mean(np.array(boots["diff"]) > 0)), 3),
            "supported": bool(obs["correct"] < obs["recall"]),
            "supported_at_95": bool(ci["diff"][0] > 0)}


def anova(df, dv):
    t = AnovaRM(df, depvar=dv, subject="qid", within=["chunker", "embedder"]).fit().anova_table
    return {k: {"F": round(float(t.loc[k, "F Value"]), 2), "p": float(f"{t.loc[k, 'Pr > F']:.3g}")}
            for k in t.index}


def figure(df, path, dark):
    bg, ink, ink2, grid = (("#0b1730", "#f0efec", "#c3c2b7", "#2a3550") if dark
                           else ("white", "#1a1a1a", "#555555", "#dddddd"))
    rc, cc = ("#3987e5", "#d95926")
    m = df.groupby(["chunker", "embedder"])[["recall", "correct"]].mean() * 100
    labels, rec, cor = [], [], []
    for c in CHUNKERS:
        for e in EMBEDDERS:
            labels.append(f"{C_LAB[c]}\n{E_LAB[e]}")
            rec.append(m.loc[(c, e), "recall"])
            cor.append(m.loc[(c, e), "correct"])
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    x = np.arange(9)
    w = 0.38
    b1 = ax.bar(x - w / 2, rec, w * 0.95, color=rc, label="Evidence recall (%)", zorder=3)
    b2 = ax.bar(x + w / 2, cor, w * 0.95, color=cc, label="Answer correctness (%)", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.0f}",
                    ha="center", va="bottom", color=ink, fontsize=9)
    ax.set_xticks(x, labels, color=ink, fontsize=9)
    ax.set_ylabel("Percent of questions / evidence", color=ink2, fontsize=10)
    ax.tick_params(axis="y", colors=ink2)
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(ink2)
    ax.set_ylim(0, max(max(rec), max(cor)) * 1.2)
    leg = ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=2)
    for t in leg.get_texts():
        t.set_color(ink)
    fig.tight_layout()
    fig.savefig(path, facecolor=bg)
    plt.close(fig)


def main():
    df = load()
    nq = df.qid.nunique()
    out = {"n_questions": int(nq),
           "n_legal": int(df[df.dataset == "legalbench"].qid.nunique()),
           "n_finance": int(df[df.dataset == "financebench"].qid.nunique()),
           "n_rows": int(len(df))}
    tab = df.groupby(["chunker", "embedder"])[["recall", "correct"]].mean().mul(100).round(1)
    tab.to_csv(RES / "table_answers_3x3.csv")
    out["overall_correct_pct"] = round(df.correct.mean() * 100, 1)
    out["overall_recall_pct_same_q"] = round(df.recall.mean() * 100, 1)
    out["not_found_pct"] = round(df.not_found.mean() * 100, 1)
    out["correct_by_dataset"] = (df.groupby("dataset").correct.mean() * 100).round(1).to_dict()
    out["chunker_means_correct"] = (df.groupby("chunker").correct.mean() * 100).round(1).to_dict()
    out["embedder_means_correct"] = (df.groupby("embedder").correct.mean() * 100).round(1).to_dict()
    out["chunker_means_recall"] = (df.groupby("chunker").recall.mean() * 100).round(1).to_dict()
    out["embedder_means_recall"] = (df.groupby("embedder").recall.mean() * 100).round(1).to_dict()
    out["H3"] = ranges(df)
    if out["n_legal"] >= 10:
        out["H3_legalbench"] = ranges(df[df.dataset == "legalbench"])
    if out["n_finance"] >= 10:
        out["H3_financebench"] = ranges(df[df.dataset == "financebench"])
    out["anova_correct"] = anova(df, "correct")
    # sensitivity: the original 7B self-judge (stricter; see regrade.py)
    v1 = df.assign(correct=df.correct_v1)
    out["v1_selfjudge"] = {"overall_correct_pct": round(v1.correct.mean() * 100, 1),
                           "agreement_with_v2_pct": round((df.correct == df.correct_v1).mean() * 100, 1),
                           "H3": ranges(v1)}
    out["v1_selfjudge"]["setup_means"] = {f"{c}|{e}": round(v, 1) for (c, e), v in
                                          (v1.groupby(["chunker", "embedder"]).correct.mean() * 100).items()}
    # how answers depend on retrieval
    bins = pd.cut(df.recall, [-0.001, 0.0, 0.5, 1.0], labels=["recall = 0", "0 < recall <= 50%", "recall > 50%"])
    out["correct_by_recall_bin"] = {str(k): {"n": int(v.size), "correct_pct": round(v.mean() * 100, 1)}
                                    for k, v in df.groupby(bins, observed=True).correct}
    out["point_biserial_r"] = round(float(np.corrcoef(df.recall, df.correct)[0, 1]), 3)
    wrong = df[df.correct == 0]
    out["wrong_answers"] = {
        "n": int(len(wrong)),
        "retrieval_miss_pct (recall=0)": round((wrong.recall == 0).mean() * 100, 1),
        "partial_retrieval_pct (0<recall<=50%)": round(((wrong.recall > 0) & (wrong.recall <= .5)).mean() * 100, 1),
        "answer_miss_pct (recall>50%)": round((wrong.recall > .5).mean() * 100, 1),
        "said_not_found_pct": round(wrong.not_found.mean() * 100, 1),
    }
    right = df[df.correct == 1]
    out["right_answers_with_zero_recall_pct"] = round((right.recall == 0).mean() * 100, 1)
    (RES / "summary_answers.json").write_text(json.dumps(out, indent=2))
    figure(df, FIG / "recall_vs_correct.png", dark=False)
    figure(df, FIG / "recall_vs_correct_dark.png", dark=True)
    print(json.dumps(out, indent=2))
    print(tab)


if __name__ == "__main__":
    main()
