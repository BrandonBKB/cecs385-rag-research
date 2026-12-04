"""Robustness check promised at the progress talk: Friedman tests (nonparametric,
no normality assumption) on per-question recall, for chunker (averaged over
embedders) and embedder (averaged over chunkers). Also recall-by-subset and
the 'right document, wrong section' share for the best setup.
Writes results/robustness.json."""
import json
import pandas as pd
from scipy.stats import friedmanchisquare
from pipeline import ROOT

RES = ROOT / "results"
r = pd.read_csv(RES / "retrieval_heldout.csv")
out = {}
for name, d in [("pooled", r), ("legalbench", r[r.dataset == "legalbench"]),
                ("financebench", r[r.dataset == "financebench"])]:
    res = {}
    for factor in ("chunker", "embedder"):
        w = d.groupby(["qid", factor]).recall.mean().unstack()
        s, p = friedmanchisquare(*[w[c] for c in w.columns])
        res[factor] = {"chi2": round(float(s), 2), "p": float(f"{p:.3g}"), "n": int(len(w))}
    out[name] = res
best = r[(r.chunker == "fixed") & (r.embedder == "mpnet")]
zero = best[best.recall == 0]
out["fixed_mpnet"] = {"zero_recall_pct": round(len(zero) / len(best) * 100, 1),
                      "zero_recall_right_doc_pct": round(zero.doc_hit.mean() * 100, 1),
                      "recall_by_subset": (best.groupby("subset").recall.mean() * 100).round(1).to_dict(),
                      "share_zero_all_setups_pct": round((r.recall == 0).mean() * 100, 1)}
(RES / "robustness.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
