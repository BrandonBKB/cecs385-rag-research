"""Week 4 (retrieval half): all 9 chunker x embedder setups on the held-out 80%.

Uses the settings frozen in config/frozen.json. Writes one row per
question x setup to results/retrieval_heldout.csv, and indexing cost
(chunking + embedding seconds) to results/indexing_cost.csv.
"""

import json
import time

import numpy as np
import pandas as pd

from pipeline import (CACHE, CHUNKERS, CHUNKING_EMBEDDER, EMBEDDERS, ROOT, doc_ids,
                      doc_text, doc_units, embed, get_model, load_questions,
                      load_split, score_config)

RESULTS = ROOT / "results"


def time_chunking(dataset, chunker, params):
    t = time.time()
    for d in doc_ids(dataset):
        CHUNKERS[chunker](d, **params)
    return time.time() - t


def time_unit_embedding(dataset):
    """Semantic chunkers must embed every sentence unit first; time that once."""
    get_model(CHUNKING_EMBEDDER)
    t = time.time()
    for d in doc_ids(dataset):
        spans, _ = doc_units(d)
        text = doc_text(d)
        embed(CHUNKING_EMBEDDER, [text[s:e] for s, e in spans], batch_size=256)
    return time.time() - t


def main():
    frozen = json.loads((ROOT / "config" / "frozen.json").read_text())["chunkers"]
    qs = load_questions()
    test = set(load_split()["test"])
    held = [q for q in qs if q["qid"] in test]
    print(f"held-out questions: {len(held)}")

    # re-time MiniLM chunk embeddings too (tuning cached them before timing existed)
    for p in (CACHE / "chunk_emb").glob("*__minilm.npy"):
        p.unlink()

    rows, cost = [], []
    unit_secs = {ds: time_unit_embedding(ds) for ds in ("legalbench", "financebench")}
    for chunker, cfg in frozen.items():
        params = cfg["params"]
        for ds in ("legalbench", "financebench"):
            c_secs = time_chunking(ds, chunker, params)
            if chunker != "fixed":
                c_secs += unit_secs[ds]
            cost.append({"dataset": ds, "chunker": chunker, "stage": "chunking", "seconds": c_secs})
        for emb in EMBEDDERS:
            t = time.time()
            for ds in ("legalbench", "financebench"):
                rows += score_config(held, ds, chunker, params, emb)
            df = pd.DataFrame([r for r in rows if r["chunker"] == chunker and r["embedder"] == emb])
            print(f"{chunker:10s} {emb:10s} recall {df.recall.mean():.3f} "
                  f"(legal {df[df.dataset=='legalbench'].recall.mean():.3f}, "
                  f"finance {df[df.dataset=='financebench'].recall.mean():.3f}) "
                  f"{time.time() - t:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / "retrieval_heldout.csv", index=False)

    timings = json.loads((CACHE / "timings.json").read_text())
    for k, v in timings.items():
        if k.startswith("embed|"):
            _, ds, tag, emb = k.split("|")
            cost.append({"dataset": ds, "chunker": tag.split("_")[0], "embedder": emb,
                         "stage": "embedding", "seconds": v})
    pd.DataFrame(cost).to_csv(RESULTS / "indexing_cost.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
