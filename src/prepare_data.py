"""Week 1 (Setup): build the question set and the document corpus.

Outputs
  data/questions.jsonl   one row per question with evidence as char spans
  data/corpus/<id>.txt   one plain-text file per document
  data/split.json        random 20% tune / 80% held-out split (seed 385)

LegalBench-RAG-mini is rebuilt exactly the way the benchmark's own
benchmark.py builds it (194 questions per sub-dataset, sorted by a
file-path-seeded random key so the questions share few documents).
FinanceBench: the 150-question open sample; PDFs are parsed with PyMuPDF
and each evidence passage is located in the parsed text.
"""

import json
import random
import re
from pathlib import Path

import fitz  # PyMuPDF
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LB = DATA / "legalbench"
FB = DATA / "financebench"
CORPUS = DATA / "corpus"
PDFS = FB / "pdfs"

LB_SETS = ["privacy_qa", "contractnli", "maud", "cuad"]
MAX_TESTS = 194
FB_PDF_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{}.pdf"


def safe_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def legalbench_mini():
    questions, docs = [], {}
    for name in LB_SETS:
        tests = json.loads((LB / "benchmarks" / f"{name}.json").read_text())["tests"]
        if len(tests) > MAX_TESTS:
            # identical to legalbenchrag/benchmark.py with SORT_BY_DOCUMENT=True
            tests = sorted(
                tests,
                key=lambda t: (random.seed(t["snippets"][0]["file_path"]), random.random())[1],
            )
            tests = tests[:MAX_TESTS]
        for i, t in enumerate(tests):
            spans = []
            for s in t["snippets"]:
                doc_id = "lb__" + safe_id(s["file_path"])
                if doc_id not in docs:
                    docs[doc_id] = (LB / "corpus" / s["file_path"]).read_text()
                spans.append({"doc_id": doc_id, "start": s["span"][0], "end": s["span"][1]})
            questions.append({
                "qid": f"{name}_{i:03d}",
                "dataset": "legalbench",
                "subset": name,
                "question": t["query"],
                "answer": " ".join(s.get("answer", "") for s in t["snippets"]).strip(),
                "evidence": spans,
            })
    return questions, docs


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def locate(evidence: str, text: str):
    """Find evidence text inside the parsed document; return (start, end) or None.

    PDF table extraction scatters spaces and newlines differently from the
    benchmark's own extraction, so both sides are reduced to letters and
    digits only, matched, then mapped back to raw character offsets.
    """
    idx_map = [i for i, ch in enumerate(text) if ch.isalnum()]
    ntext = "".join(text[i] for i in idx_map)
    nev = "".join(ch for ch in evidence if ch.isalnum())
    if not nev:
        return None
    pos = ntext.find(nev)
    if pos >= 0:
        return idx_map[pos], idx_map[pos + len(nev) - 1] + 1
    return None


def financebench():
    PDFS.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (FB / "financebench_open_source.jsonl").read_text().splitlines()]
    docs, page_offsets = {}, {}
    for doc_name in sorted({r["doc_name"] for r in rows}):
        pdf = PDFS / f"{doc_name}.pdf"
        if not pdf.exists():
            r = requests.get(FB_PDF_URL.format(doc_name), timeout=120)
            r.raise_for_status()
            pdf.write_bytes(r.content)
        d = fitz.open(pdf)
        parts, offs, pos = [], [], 0
        for page in d:
            t = page.get_text() + "\n"
            offs.append(pos)
            parts.append(t)
            pos += len(t)
        doc_id = "fb__" + safe_id(doc_name)
        docs[doc_id] = "".join(parts)
        page_offsets[doc_id] = offs + [pos]

    questions, located, page_fallback = [], 0, 0
    for r in rows:
        doc_id = "fb__" + safe_id(r["doc_name"])
        text, offs = docs[doc_id], page_offsets[doc_id]
        spans = []
        for ev in r["evidence"]:
            hit = locate(ev["evidence_text"], text)
            if hit:
                located += 1
                spans.append({"doc_id": doc_id, "start": hit[0], "end": hit[1], "how": "text"})
            else:
                # fall back to the whole evidence page (0-indexed page number)
                p = ev.get("evidence_page_num")
                if p is not None and p < len(offs) - 1:
                    page_fallback += 1
                    spans.append({"doc_id": doc_id, "start": offs[p], "end": offs[p + 1], "how": "page"})
        questions.append({
            "qid": r["financebench_id"],
            "dataset": "financebench",
            "subset": r["question_type"],
            "question": r["question"],
            "answer": r["answer"],
            "evidence": spans,
        })
    print(f"FinanceBench evidence: {located} located by text, {page_fallback} by page fallback")
    return questions, docs


def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    lq, ld = legalbench_mini()
    fq, fd = financebench()
    for doc_id, text in {**ld, **fd}.items():
        (CORPUS / f"{doc_id}.txt").write_text(text)
    questions = [q for q in lq + fq if q["evidence"]]
    dropped = len(lq) + len(fq) - len(questions)
    with open(DATA / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")

    rng = random.Random(385)
    qids = [q["qid"] for q in questions]
    rng.shuffle(qids)
    n_tune = round(0.2 * len(qids))
    split = {"tune": sorted(qids[:n_tune]), "test": sorted(qids[n_tune:])}
    (DATA / "split.json").write_text(json.dumps(split, indent=1))

    print(f"LegalBench-RAG-mini: {len(lq)} questions over {len(ld)} documents "
          f"({sum(len(t) for t in ld.values()):,} chars)")
    print(f"FinanceBench open: {len(fq)} questions over {len(fd)} documents "
          f"({sum(len(t) for t in fd.values()):,} chars)")
    print(f"Dropped (no evidence span): {dropped}")
    print(f"Split: {len(split['tune'])} tune / {len(split['test'])} held-out")


if __name__ == "__main__":
    main()
