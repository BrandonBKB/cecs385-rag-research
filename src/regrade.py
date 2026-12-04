"""Re-grade generated answers with a separate, larger judge (Qwen2.5-14B-Instruct) and a revised rubric (v2).

Why: reading the first legal grades by hand during the run showed the v1
7B self-judge marked clearly correct legal answers INCORRECT (for example, answers
restating the license grant in cuad_114), even with a revised rubric. A larger
judge that did not write the answers also removes self-grading. v2 asks whether the answer gives
the same answer to the question as the reference, and gives the judge the
question type. Original v1 verdicts are kept in answers_heldout.jsonl;
v2 verdicts go to results/answers_regraded.jsonl.

Usage: uv run python -u -W ignore src/regrade.py [--test]
"""
import json
import os
import sys
import time

from pipeline import ROOT, load_questions

RES = ROOT / "results"
MODEL = os.environ.get("JUDGE", "mlx-community/Qwen2.5-14B-Instruct-4bit")
SYSTEM = ("You grade answers for a research study. Decide whether the MODEL ANSWER gives "
          "the same answer to the QUESTION as the REFERENCE. First write ONE short sentence naming "
          "the main point of the reference and whether the model answer states it. Then write "
          "'VERDICT: CORRECT' or 'VERDICT: INCORRECT'.")
RULES = {
    "legalbench": (
        "The REFERENCE is the passage of the contract or policy that answers the question. "
        "Judge ONLY the main point: does the model answer give the same answer to the question "
        "(the same provision, the same yes/no, the same right or obligation, in the same direction "
        "between the parties)? Do NOT penalize missing details, shorter wording, or extra details "
        "the reference does not mention; references are long passages and answers are short "
        "summaries. Mark INCORRECT only if the model answer says the information was not found, "
        "describes a different provision, reverses who grants or owes what, or contradicts the passage."),
    "financebench": (
        "Judge ONLY the main point: mark CORRECT if the model answer reaches the same number or "
        "conclusion as the reference (rounding and units may differ, e.g. $1,577 million vs "
        "$1.58 billion; extra explanation is fine). Mark INCORRECT if it says the answer was not "
        "found, gives a different number or conclusion, or does not commit to an answer."),
}


# Hand-read check cases (read during the run): expected verdicts.
TRUTH = {("maud_014", "fixed", "mpnet"): True, ("cuad_114", "fixed", "mpnet"): True,
         ("cuad_114", "fixed", "bge-large"): True, ("cuad_189", "fixed", "mpnet"): True,
         ("contractnli_150", "breakpoint", "minilm"): True,
         ("cuad_114", "fixed", "minilm"): False,       # describes a different license
         ("cuad_114", "breakpoint", "minilm"): False,  # reverses who grants the license
         ("cuad_189", "fixed", "minilm"): False}       # says "No" third-party beneficiaries


def main():
    from mlx_lm import generate, load
    model, tok = load(MODEL)
    qs = {q["qid"]: q for q in load_questions()}
    rows = [json.loads(l) for l in (RES / "answers_heldout.jsonl").read_text().splitlines()]
    test = "--test" in sys.argv
    if test:
        rows = [r for r in rows if (r["qid"], r["chunker"], r["embedder"]) in TRUTH]
    out = RES / ("answers_regrade_test.jsonl" if test else "answers_regraded.jsonl")
    done = set()
    if out.exists() and not test:
        done = {(d["qid"], d["chunker"], d["embedder"]) for d in map(json.loads, out.read_text().splitlines())}
    t0 = time.time()
    with out.open("w" if test else "a") as f:
        for i, r in enumerate(rows, 1):
            if (r["qid"], r["chunker"], r["embedder"]) in done:
                continue
            q = qs[r["qid"]]
            if "not found in the provided context" in r["answer"].lower():
                v = "INCORRECT"  # the generator declined to answer
            else:
                user = (f"{RULES[q['dataset']]}\n\nQUESTION: {q['question']}\n\nREFERENCE: {q['answer']}\n\n"
                        f"MODEL ANSWER: {r['answer']}")
                prompt = tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": user}],
                                                 tokenize=False, add_generation_prompt=True)
                raw = generate(model, tok, prompt=prompt, max_tokens=90).strip()
                tail = raw.upper().split("VERDICT:")[-1] if "VERDICT:" in raw.upper() else raw.upper()[-20:]
                v = "INCORRECT" if "INCORRECT" in tail else ("CORRECT" if "CORRECT" in tail else "UNPARSED: " + raw[-60:])
            f.write(json.dumps({"qid": r["qid"], "chunker": r["chunker"], "embedder": r["embedder"],
                                "judge": MODEL, "verdict_v2_raw": v, "correct_v2": v.upper().startswith("CORRECT")}) + "\n")
            f.flush()
            if test:
                exp = TRUTH[(r["qid"], r["chunker"], r["embedder"])]
                print(r["qid"], r["chunker"], r["embedder"], "expected:", exp, "v1:", r["correct"], "v2:", v,
                      "OK" if exp == v.upper().startswith("CORRECT") else "MISS")
            elif i % 50 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
