"""Weeks 2-3: pilot on 50 questions, then tune the semantic chunkers on the 20% split.

Pilot  : fixed-size + MiniLM on 50 random tune questions; sanity-checks the scorer
         and prints a few retrievals to eyeball.
Tuning : breakpoint percentile in {80, 90, 95} and clustering lambda in
         {0.3, 0.5, 0.7}, scored by mean evidence recall on the tune split only
         (MiniLM as the tuning embedder, the cheapest of the three).
Output : results/pilot.csv, results/tuning.csv, config/frozen.json
"""

import json
import random
import time

import pandas as pd

from pipeline import ROOT, load_questions, load_split, score_config

RESULTS = ROOT / "results"
CONFIG = ROOT / "config"
RESULTS.mkdir(exist_ok=True)
CONFIG.mkdir(exist_ok=True)

GRID = {
    "fixed": [{}],
    "breakpoint": [{"percentile": p} for p in (80, 90, 95)],
    "cluster": [{"lam": l} for l in (0.3, 0.5, 0.7)],
}
TUNE_EMBEDDER = "minilm"


def run(questions, chunker, params, embedder):
    rows = []
    for ds in ("legalbench", "financebench"):
        rows += score_config(questions, ds, chunker, params, embedder)
    return rows


def main():
    qs = load_questions()
    split = load_split()
    tune = [q for q in qs if q["qid"] in set(split["tune"])]

    # ---- pilot
    pilot = random.Random(50).sample(tune, 50)
    t = time.time()
    rows = run(pilot, "fixed", {}, TUNE_EMBEDDER)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "pilot.csv", index=False)
    print(f"PILOT (50 q, fixed + minilm, {time.time() - t:.0f}s): "
          f"recall {df.recall.mean():.3f}, precision {df.precision.mean():.4f}, "
          f"right document retrieved {df.doc_hit.mean():.2f}")
    print(df.groupby("dataset")[["recall", "doc_hit"]].mean().round(3))

    # ---- tuning grid
    all_rows = []
    for chunker, grid in GRID.items():
        for params in grid:
            t = time.time()
            rows = run(tune, chunker, params, TUNE_EMBEDDER)
            for r in rows:
                r["seconds"] = time.time() - t
            all_rows += rows
            d = pd.DataFrame(rows)
            print(f"{chunker:10s} {json.dumps(params):20s} recall {d.recall.mean():.3f} "
                  f"({time.time() - t:.0f}s)")
    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS / "tuning.csv", index=False)

    summary = df.groupby(["chunker", "params"]).recall.mean().reset_index()
    frozen = {"embedder_for_tuning": TUNE_EMBEDDER, "tune_questions": len(tune), "chunkers": {}}
    for chunker, grid in GRID.items():
        best, best_r = None, -1
        for params in grid:
            tag = chunker + "".join(f"_{k}{v}" for k, v in sorted(params.items()))
            r = summary[summary.params == tag].recall.iloc[0]
            if r > best_r:
                best, best_r = params, r
        frozen["chunkers"][chunker] = {"params": best, "tune_recall": round(float(best_r), 4)}
    frozen["frozen_at"] = time.strftime("%Y-%m-%d %H:%M %Z")
    (CONFIG / "frozen.json").write_text(json.dumps(frozen, indent=2))
    print("FROZEN:", json.dumps(frozen["chunkers"]))


if __name__ == "__main__":
    main()
