# CECS 385 — Chunking Strategy vs. Embedding Model Choice

Individual research project, CECS 385 (Transdisciplinary Research Methods), Fall 2026. Brandon Burkart.

**Research question:** for question answering over long corporate documents, which matters more for retrieval and answer accuracy, the chunking strategy or the embedding model?

The study extends Qu et al. (NAACL 2025), who compared chunkers and embedders on general QA benchmarks, to contracts and financial filings. It is a fully crossed 3 × 3 design: fixed-size / breakpoint-semantic / clustering-semantic chunkers × all-MiniLM-L6-v2 / all-mpnet-base-v2 / bge-large-en-v1.5 embedders, on LegalBench-RAG-mini (776 questions) and FinanceBench (150 questions).

## Files

```
src/prepare_data.py     Build data/questions.jsonl, data/corpus/, and the 20/80 tune/held-out split (seed 385)
src/pipeline.py         Shared code: sentence units, the 3 chunkers, the 3 embedders, exact search, evidence recall
src/tune.py             50-question pilot + tuning of the semantic chunkers on the 185 tune questions -> config/frozen.json
src/run_retrieval.py    All 9 setups on the 741 held-out questions -> results/retrieval_heldout.csv
src/analyze.py          3x3 recall tables, repeated-measures ANOVA, H1 spreads, H2 confidence intervals, recall charts
src/robustness.py       Friedman tests, zero-recall / right-document breakdown, recall by sub-dataset
src/run_answers.py      Answer generation + grading (Qwen2.5-7B-Instruct, local) -> results/answers_heldout.jsonl
src/regrade.py          Primary grading with a separate judge (Qwen2.5-14B-Instruct, reason then verdict) -> results/answers_regraded.jsonl
src/analyze_answers.py  H3 (range of correctness vs range of recall, bootstrap CIs), failure breakdown, H3 chart
config/frozen.json      Tuned chunker settings, frozen before any held-out question was scored
results/                All outputs: per-question scores, summary JSON files with every test statistic, logs
figures/                All charts used in the report and slides
notes/decisions_and_deviations.md   Every change from the proposal and the instructor feedback each one answers
final/                  Report (report.md -> PDF), slides (slides.html -> PDF), speaker notes, build script
```

The data dictionary for the result files is Appendix A of the report.

## Data sources

- LegalBench-RAG: the benchmark's Dropbox release, linked from github.com/zeroentropy-ai/legalbenchrag. `prepare_data.py` rebuilds the "mini" subset exactly as the benchmark's own script does (194 questions per sub-dataset).
- FinanceBench: questions (JSONL) and PDFs from github.com/patronus-ai/financebench (open-source 150-question set).

Both are public and contain no personal data. `data/` and `cache/` are rebuilt by the scripts and are not included in the materials bundle because of their size (about 49 million characters of document text plus embeddings).

## Software

macOS 27 on an Apple M5 (24 GB). Python 3.12.13 managed with uv. Key packages: torch 2.15.0, sentence-transformers 6.3.0, transformers 5.23.0, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, matplotlib 3.11.2, pymupdf 2.1, mlx 0.32.5, mlx-lm 0.32.2, markdown 3.11.4. Exact versions are pinned in `uv.lock`. Models download from Hugging Face on first use: sentence-transformers/all-MiniLM-L6-v2, sentence-transformers/all-mpnet-base-v2, BAAI/bge-large-en-v1.5, mlx-community/Qwen2.5-7B-Instruct-4bit, mlx-community/Qwen2.5-14B-Instruct-4bit.

## Steps to reproduce

```
uv sync
uv run python -W ignore src/prepare_data.py
uv run python -u -W ignore src/tune.py
uv run python -u -W ignore src/run_retrieval.py
uv run python -W ignore src/analyze.py
uv run python -W ignore src/robustness.py
uv run python -u -W ignore src/run_answers.py 300     # resumable; stop any time, the finished part is a random crossed sample
uv run python -u -W ignore src/regrade.py
uv run python -W ignore src/analyze_answers.py
uv run python -W ignore final/build_report.py
```

Embeddings run in float16 on the Mac GPU (MPS). Retrieval for all nine setups takes minutes. Answer generation takes about 9 seconds per question × setup.
