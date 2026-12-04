"""Shared pipeline: sentence units, three chunkers, embedders, exact retrieval, scoring.

Design notes (decisions made while building, Week 2)
- All three chunkers work on the same "units" (sentence-like spans), so the only
  thing that differs between them is where chunk boundaries fall.
- Token counts use the embedders' own WordPiece tokenizer (all-MiniLM-L6-v2's,
  which bge-large shares). Every chunk is AT MOST 254 tokens (+2 special tokens =
  256), the input limit of the smallest model, so no embedder truncates a chunk.
  This replaces the proposal's 512 after instructor feedback: MiniLM (256) and
  mpnet (384) cannot read 512 tokens. Chunk size is a maximum, not a fixed size.
- Both semantic chunkers decide boundaries with all-MiniLM-L6-v2 sentence
  embeddings, for every embedder. That keeps the chunk sets identical across
  embedders, so chunker and embedder stay fully crossed (a clean 3 x 3).
- Retrieval is exact cosine search over every chunk of the benchmark's corpus
  (numpy matrix product, no approximate index). Ranked chunks are added until
  2,000 tokens; the last chunk is cut at a unit boundary to fit the budget.
- Embedders run in float16 on the Mac GPU (MPS): 3-4x faster, and cosine
  agreement with float32 vectors was >= 0.9995 on a 128-chunk check.
- Evidence recall = share of expert-marked evidence characters that fall inside
  the retrieved text.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

MAX_CHUNK_TOKENS = 254
BUDGET_TOKENS = 2000
UNIT_MAX_TOKENS = 96
UNIT_MIN_TOKENS = 8
CHUNKING_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDERS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bge-large": "BAAI/bge-large-en-v1.5",
}
# bge models are trained with this instruction on the query side only
QUERY_PREFIX = {"bge-large": "Represent this sentence for searching relevant passages: "}

_TOK = None


def ntok(texts):
    """WordPiece token counts (no special tokens)."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(CHUNKING_EMBEDDER)
    out = []
    for i in range(0, len(texts), 4096):
        enc = _TOK(texts[i:i + 4096], add_special_tokens=False, truncation=False)["input_ids"]
        out.extend(len(x) for x in enc)
    return out


# ---------------------------------------------------------------- data

def load_questions():
    return [json.loads(l) for l in open(DATA / "questions.jsonl")]


def load_split():
    return json.loads((DATA / "split.json").read_text())


@lru_cache(maxsize=None)
def doc_text(doc_id):
    return (CORPUS / f"{doc_id}.txt").read_text()


def doc_ids(dataset):
    prefix = {"legalbench": "lb__", "financebench": "fb__"}[dataset]
    return sorted(p.stem for p in CORPUS.glob(f"{prefix}*.txt"))


# ---------------------------------------------------------------- units

_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n\s*\n")


def make_units(text):
    """Split text into sentence-like units: list of (start, end) char spans.

    Splits on sentence punctuation and blank lines; any piece over 96 tokens
    is split at line breaks, then at whitespace (about 4 chars per token);
    pieces under 8 tokens are merged into the previous unit.
    """
    pieces, last = [], 0
    for m in _SPLIT.finditer(text):
        if m.start() > last:
            pieces.append((last, m.start()))
        last = m.end()
    if last < len(text):
        pieces.append((last, len(text)))
    pieces = [(s, e) for s, e in pieces if text[s:e].strip()]

    toks = ntok([text[s:e] for s, e in pieces])
    out = []
    for (s, e), n in zip(pieces, toks):
        if n <= UNIT_MAX_TOKENS:
            out.append((s, e))
        else:
            out.extend(_split_long(text, s, e))

    # hard cap: halve any unit still over the chunk maximum (dense numbers can
    # pack more than 3 characters per token)
    while True:
        toks = ntok([text[s:e] for s, e in out])
        if max(toks, default=0) <= UNIT_MAX_TOKENS * 2:
            break
        nxt = []
        for (s, e), n in zip(out, toks):
            if n > UNIT_MAX_TOKENS * 2:
                mid = text.rfind(" ", s, s + (e - s) // 2)
                mid = mid if mid > s else s + (e - s) // 2
                nxt += [(s, mid), (mid, e)]
            else:
                nxt.append((s, e))
        out = nxt
    merged, mtok = [], []
    for (s, e), n in zip(out, toks):
        if merged and (n < UNIT_MIN_TOKENS or mtok[-1] < UNIT_MIN_TOKENS) \
                and mtok[-1] + n <= UNIT_MAX_TOKENS:
            merged[-1] = (merged[-1][0], e)
            mtok[-1] += n
        else:
            merged.append((s, e))
            mtok.append(n)
    return merged, mtok


def _split_long(text, s, e, max_chars=UNIT_MAX_TOKENS * 3):
    spans, cur = [], s
    while e - cur > max_chars:
        window = text[cur:cur + max_chars]
        cut = window.rfind("\n")
        if cut < max_chars // 3:
            cut = window.rfind(" ")
        if cut < max_chars // 3:
            cut = max_chars
        spans.append((cur, cur + cut))
        cur += cut
    spans.append((cur, e))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def doc_units(doc_id):
    """Units + token counts for a document (cached on disk)."""
    path = CACHE / "units" / f"{doc_id}.json"
    if path.exists():
        d = json.loads(path.read_text())
        return [tuple(x) for x in d["spans"]], d["tokens"]
    path.parent.mkdir(parents=True, exist_ok=True)
    spans, toks = make_units(doc_text(doc_id))
    path.write_text(json.dumps({"spans": spans, "tokens": toks}))
    return spans, toks


# ---------------------------------------------------------------- embedders

_MODELS = {}


def get_model(name):
    from sentence_transformers import SentenceTransformer
    if name not in _MODELS:
        import torch
        _MODELS[name] = SentenceTransformer(name, device="mps",
                                            model_kwargs={"torch_dtype": torch.float16})
    return _MODELS[name]


def embed(model_name, texts, batch_size=64):
    m = get_model(model_name)
    return m.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def log_time(key, seconds):
    """Indexing cost log (seconds), written once when a cache entry is first built."""
    path = CACHE / "timings.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = round(seconds, 2)
    path.write_text(json.dumps(d, indent=1))


def unit_embeddings(doc_id):
    """MiniLM embeddings of a document's units (used only for chunk boundaries)."""
    path = CACHE / "unit_emb" / f"{doc_id}.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spans, _ = doc_units(doc_id)
    text = doc_text(doc_id)
    E = embed(CHUNKING_EMBEDDER, [text[s:e] for s, e in spans], batch_size=256)
    np.save(path, E)
    return E


# ---------------------------------------------------------------- chunkers
# Every chunker returns a list of chunks; a chunk is a list of unit indices.

def _pack(indices, toks, limit=MAX_CHUNK_TOKENS):
    """Greedily pack unit indices (in the given order) into <=limit-token chunks."""
    chunks, cur, n = [], [], 0
    for i in indices:
        if cur and n + toks[i] > limit:
            chunks.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += toks[i]
    if cur:
        chunks.append(cur)
    return chunks


def chunk_fixed(doc_id, **_):
    """Fixed-size: consecutive units packed up to the 254-token maximum."""
    _, toks = doc_units(doc_id)
    return _pack(range(len(toks)), toks)


def chunk_breakpoint(doc_id, percentile=90, **_):
    """Breakpoint semantic: cut where the distance between neighbouring units
    is above the document's `percentile`-th distance; oversize pieces are packed."""
    _, toks = doc_units(doc_id)
    if len(toks) < 3:
        return [list(range(len(toks)))]
    E = unit_embeddings(doc_id)
    dist = 1.0 - np.sum(E[:-1] * E[1:], axis=1)
    thr = np.percentile(dist, percentile)
    chunks, start = [], 0
    for i, d in enumerate(dist):
        if d > thr:
            chunks.extend(_pack(range(start, i + 1), toks))
            start = i + 1
    chunks.extend(_pack(range(start, len(toks)), toks))
    return chunks


def chunk_cluster(doc_id, lam=0.5, block=256, **_):
    """Clustering semantic (after Qu et al.): agglomerative clustering of units on
    lam * semantic distance + (1 - lam) * positional distance. Clusters may be
    non-contiguous. Run in blocks of 256 units to bound memory on long filings;
    the number of clusters per block targets the same average size as fixed-size."""
    from sklearn.cluster import AgglomerativeClustering
    _, toks = doc_units(doc_id)
    E = unit_embeddings(doc_id)
    chunks = []
    for b0 in range(0, len(toks), block):
        idx = np.arange(b0, min(b0 + block, len(toks)))
        btoks = [toks[i] for i in idx]
        n_fixed = len(_pack(range(len(idx)), btoks))
        if len(idx) < 3 or n_fixed <= 1:
            chunks.extend(_pack(idx.tolist(), toks))
            continue
        Eb = E[idx]
        sem = np.clip(1.0 - Eb @ Eb.T, 0, 2) / 2
        pos = np.abs(idx[:, None] - idx[None, :]) / len(idx)
        D = lam * sem + (1 - lam) * pos
        labels = AgglomerativeClustering(
            n_clusters=n_fixed, metric="precomputed", linkage="average"
        ).fit_predict(D)
        for lab in np.unique(labels):
            members = idx[labels == lab].tolist()  # already in document order
            chunks.extend(_pack(members, toks))
    return chunks


CHUNKERS = {"fixed": chunk_fixed, "breakpoint": chunk_breakpoint, "cluster": chunk_cluster}


def build_chunks(dataset, chunker, params):
    """All chunks for a benchmark corpus: list of (doc_id, [unit indices]). Cached."""
    tag = chunker + "".join(f"_{k}{v}" for k, v in sorted(params.items()))
    path = CACHE / "chunks" / f"{dataset}__{tag}.json"
    if path.exists():
        return [tuple(c) for c in json.loads(path.read_text())], tag
    path.parent.mkdir(parents=True, exist_ok=True)
    import time
    t = time.time()
    out = []
    for d in doc_ids(dataset):
        for c in CHUNKERS[chunker](d, **params):
            out.append((d, c))
    log_time(f"chunk|{dataset}|{tag}", time.time() - t)
    path.write_text(json.dumps(out))
    return out, tag


def chunk_text(doc_id, units):
    spans, _ = doc_units(doc_id)
    text = doc_text(doc_id)
    return "\n".join(text[spans[i][0]:spans[i][1]] for i in units)


def chunk_embeddings(dataset, tag, chunks, embedder):
    path = CACHE / "chunk_emb" / f"{dataset}__{tag}__{embedder}.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    texts = [chunk_text(d, u) for d, u in chunks]
    bs = 16 if embedder == "bge-large" else 64
    import time
    get_model(EMBEDDERS[embedder])
    t = time.time()
    E = embed(EMBEDDERS[embedder], texts, batch_size=bs)
    log_time(f"embed|{dataset}|{tag}|{embedder}", time.time() - t)
    np.save(path, E)
    return E


# ---------------------------------------------------------------- retrieval + scoring

def retrieve(q_emb, chunk_emb, chunks, budget=BUDGET_TOKENS):
    """Exact cosine ranking; take chunks in order until the token budget is used.
    Returns a list of (doc_id, start, end) char spans of retrieved text."""
    order = np.argsort(-(chunk_emb @ q_emb))
    spans_out, used = [], 0
    for ci in order:
        doc_id, units = chunks[ci]
        spans, toks = doc_units(doc_id)
        for u in units:
            if used >= budget:
                return spans_out
            take = min(toks[u], budget - used)
            s, e = spans[u]
            if take < toks[u]:  # partial last unit, cut proportionally
                e = s + int((e - s) * take / toks[u])
            spans_out.append((doc_id, s, e))
            used += take
    return spans_out


def _merge(intervals):
    intervals = sorted(intervals)
    out = []
    for s, e in intervals:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def evidence_scores(retrieved, evidence):
    """Character-level evidence recall and precision for one question."""
    by_doc_r, by_doc_e = {}, {}
    for d, s, e in retrieved:
        by_doc_r.setdefault(d, []).append((s, e))
    for ev in evidence:
        by_doc_e.setdefault(ev["doc_id"], []).append((ev["start"], ev["end"]))
    ev_total = ret_total = overlap = 0
    for d, iv in by_doc_e.items():
        ev_m = _merge(iv)
        ev_total += sum(e - s for s, e in ev_m)
        r_m = _merge(by_doc_r.get(d, []))
        for es, ee in ev_m:
            for rs, re_ in r_m:
                overlap += max(0, min(ee, re_) - max(es, rs))
    for d, iv in by_doc_r.items():
        ret_total += sum(e - s for s, e in _merge(iv))
    recall = overlap / ev_total if ev_total else 0.0
    precision = overlap / ret_total if ret_total else 0.0
    return recall, precision


def score_config(questions, dataset, chunker, params, embedder):
    """Evidence recall/precision for every question of one dataset under one setup."""
    qs = [q for q in questions if q["dataset"] == dataset]
    if not qs:
        return []
    chunks, tag = build_chunks(dataset, chunker, params)
    C = chunk_embeddings(dataset, tag, chunks, embedder)
    prefix = QUERY_PREFIX.get(embedder, "")
    Q = embed(EMBEDDERS[embedder], [prefix + q["question"] for q in qs])
    rows = []
    for q, qe in zip(qs, Q):
        ret = retrieve(qe, C, chunks)
        r, p = evidence_scores(ret, q["evidence"])
        rows.append({"qid": q["qid"], "dataset": dataset, "subset": q["subset"],
                     "chunker": chunker, "params": tag, "embedder": embedder,
                     "recall": r, "precision": p,
                     "doc_hit": any(d == q["evidence"][0]["doc_id"] for d, _, _ in ret)})
    return rows


def truncation_rate(chunks, embedder, sample=3000, seed=0):
    """Share of chunks longer than the embedder's input limit (would be cut off)."""
    import random
    m = get_model(EMBEDDERS[embedder])
    idx = random.Random(seed).sample(range(len(chunks)), min(sample, len(chunks)))
    texts = [chunk_text(*chunks[i]) for i in idx]
    lens = [len(x) for x in m.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]]
    return sum(l > m.max_seq_length for l in lens) / len(lens)
