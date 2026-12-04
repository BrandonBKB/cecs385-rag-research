"""Week 4 (answer half): answer generation + LLM grading for H3.

- Sample: the first 300 held-out questions of one random shuffle (seed 385).
- Questions are processed in that random order, all 9 setups per question,
  so if the run is stopped early the finished part is still a random,
  fully crossed sample (same questions under every setup).
- Context: the same 2,000-token retrieval each setup produced for recall.
- Generator and judge: Qwen2.5-7B-Instruct (4-bit, MLX), greedy decoding,
  run on the laptop, so no document text leaves the device.
- Output: results/answers_heldout.jsonl (one line per question x setup).
  Re-running resumes where it stopped.

Usage: uv run python -u -W ignore src/run_answers.py [N_QUESTIONS]
"""

import json
import random
import re
import sys
import time

from pipeline import (EMBEDDERS, QUERY_PREFIX, ROOT, build_chunks, chunk_embeddings,
                      doc_text, embed, load_questions, load_split, retrieve)

RESULTS = ROOT / "results"
OUT = RESULTS / "answers_heldout.jsonl"
MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
SEED = 385
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300

GEN_SYSTEM = ("You answer questions about legal contracts, privacy policies, and company "
              "financial filings. Use ONLY the context excerpts provided. Be concise: "
              "answer in at most 3 sentences. If the excerpts do not contain the answer, "
              "reply exactly: Not found in the provided context.")

JUDGE_SYSTEM = ("You are grading answers for a research study. Compare the MODEL ANSWER "
                "with the REFERENCE ANSWER written by experts. Reply with one word: "
                "CORRECT or INCORRECT.")

JUDGE_RULES = {
    "legalbench": ("The reference is the exact passage of the document that answers the "
                   "question. The model answer is CORRECT if it states the substance of that "
                   "passage (paraphrase is fine; extra detail is fine if it does not "
                   "contradict the passage). It is INCORRECT if it says the answer was not "
                   "found, cites a different provision, or contradicts the passage."),
    "financebench": ("The model answer is CORRECT if it reaches the same answer as the "
                     "reference. Numbers may differ by rounding or units (for example "
                     "$1,577 million vs $1.58 billion). It is INCORRECT if it says the answer "
                     "was not found, gives a different number or conclusion, or does not "
                     "commit to an answer."),
}


def sample_questions():
    qs = load_questions()
    test = set(load_split()["test"])
    held = sorted((q for q in qs if q["qid"] in test), key=lambda q: q["qid"])
    random.Random(SEED).shuffle(held)  # prefix-stable: first N of one fixed shuffle
    return held[:N]


def setups():
    frozen = json.loads((ROOT / "config" / "frozen.json").read_text())["chunkers"]
    return [(c, cfg["params"], e) for c, cfg in frozen.items() for e in EMBEDDERS]


def doc_label(doc_id):
    name = re.sub(r"^(lb__|fb__)", "", doc_id)
    return re.sub(r"\.(txt|pdf)$", "", name)


def build_contexts(sample):
    """{(qid, chunker, embedder): context string} using the frozen retrieval."""
    out = {}
    for chunker, params, emb in setups():
        for ds in ("legalbench", "financebench"):
            qs = [q for q in sample if q["dataset"] == ds]
            if not qs:
                continue
            chunks, tag = build_chunks(ds, chunker, params)
            C = chunk_embeddings(ds, tag, chunks, emb)
            Q = embed(EMBEDDERS[emb], [QUERY_PREFIX.get(emb, "") + q["question"] for q in qs])
            for q, qe in zip(qs, Q):
                spans = retrieve(qe, C, chunks)
                # merge touching spans of the same doc, keep rank order
                merged = []
                for d, s, e in spans:
                    if merged and merged[-1][0] == d and s <= merged[-1][2] + 2:
                        merged[-1][2] = max(merged[-1][2], e)
                    else:
                        merged.append([d, s, e])
                parts = [f"[Excerpt {i} | {doc_label(d)}]\n{doc_text(d)[s:e].strip()}"
                         for i, (d, s, e) in enumerate(merged, 1)]
                out[(q["qid"], chunker, emb)] = "\n\n".join(parts)
        print(f"contexts built: {chunker} {emb}", flush=True)
    return out


def chat(model, tok, system, user, max_tokens):
    from mlx_lm import generate
    prompt = tok.apply_chat_template([{"role": "system", "content": system},
                                      {"role": "user", "content": user}],
                                     tokenize=False, add_generation_prompt=True)
    return generate(model, tok, prompt=prompt, max_tokens=max_tokens).strip()


def main():
    sample = sample_questions()
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["qid"], r["chunker"], r["embedder"]))
    print(f"sample {len(sample)} questions "
          f"({sum(q['dataset'] == 'legalbench' for q in sample)} legal, "
          f"{sum(q['dataset'] == 'financebench' for q in sample)} finance); "
          f"{len(done)} rows already done", flush=True)

    ctx = build_contexts(sample)

    from mlx_lm import load
    model, tok = load(MODEL)
    t0, n_new = time.time(), 0
    with OUT.open("a") as f:
        for qi, q in enumerate(sample, 1):
            for chunker, _, emb in setups():
                if (q["qid"], chunker, emb) in done:
                    continue
                context = ctx[(q["qid"], chunker, emb)]
                answer = chat(model, tok, GEN_SYSTEM,
                              f"Context excerpts:\n\n{context}\n\nQuestion: {q['question']}",
                              max_tokens=200)
                verdict = chat(model, tok, JUDGE_SYSTEM,
                               f"{JUDGE_RULES[q['dataset']]}\n\nQUESTION: {q['question']}\n\n"
                               f"REFERENCE ANSWER: {q['answer']}\n\nMODEL ANSWER: {answer}\n\n"
                               "Verdict (CORRECT or INCORRECT):",
                               max_tokens=5)
                correct = verdict.upper().startswith("CORRECT")
                f.write(json.dumps({"qid": q["qid"], "dataset": q["dataset"],
                                    "subset": q["subset"], "chunker": chunker,
                                    "embedder": emb, "answer": answer,
                                    "verdict_raw": verdict, "correct": correct}) + "\n")
                f.flush()
                n_new += 1
            el = time.time() - t0
            print(f"q {qi}/{len(sample)}  {n_new} rows in {el / 60:.1f} min  "
                  f"({el / max(n_new, 1):.1f} s/row)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
