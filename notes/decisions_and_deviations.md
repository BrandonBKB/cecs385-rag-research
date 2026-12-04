# Decisions made while building, and changes from the proposal

Logged as they happened (Nov 15, 2026). These go in the methods section of the final report.

## Instructor feedback and how each item was handled

Proposal feedback (Dr. Cuhadar, Oct 12):

| Feedback | Response |
|---|---|
| MiniLM and mpnet accept fewer than 512 tokens. Use a chunk size every model can encode, or report truncation rates. | **Changed the max chunk to 254 WordPiece tokens (256 with special tokens), the smallest model's limit.** Truncation measured on 3,000 sampled chunks: 0% for all three models at 254. At the old 512 max it would have been 99.6% for MiniLM, 99.4% for mpnet, and 4.8% for bge-large. |
| Is 512 a target, a maximum, or fixed? What does the 20% split tune? | 254 is a **maximum**. Fixed-size packs whole sentences up to it, so chunks fall just under it. The tune split chooses only the breakpoint percentile {80, 90, 95} and the clustering lambda {0.3, 0.5, 0.7}. |
| Report each dataset separately as well as pooled. | Every table, ANOVA, and H2 interval is run three ways: legal, finance, and pooled. |
| Make H3 measurable. | H3 is restated: across the 9 setups, the **range (max minus min) of mean answer correctness, in points, is smaller than the range of mean evidence recall.** Both ranges get bootstrap 95% CIs, resampling questions. |
| Address hosted storage (Supabase). | **Supabase dropped.** Vectors stay on the laptop as NumPy arrays, and search is exact cosine over every chunk, which gives the same rankings. |

Milestone 1 presentation feedback (Nov 2):

| Feedback | Response |
|---|---|
| Observations are not independent, so standard two-way ANOVA is not appropriate. | **Two-way repeated-measures ANOVA** (statsmodels AnovaRM; subject = question; within factors = chunker and embedder). |
| Will legal and finance be analyzed together or separately? | **Separately as the primary analysis**, because they differ in size (about 620 vs 120 held-out questions) and document type. Pooled is reported as a secondary result. |
| Frame the study as extending Qu et al. | The recap now reads: "Qu et al. compared chunkers and embedders on general QA benchmarks; this study extends that comparison to contracts and financial filings." |

## Other changes from the proposal

| Proposal said | What was done | Why |
|---|---|---|
| FinanceBench evidence = "an evidence passage" | Evidence is located in the parsed PDF by matching letters and digits only, then mapped back to character offsets. 189 of 189 passages were located. | PDF table extraction spaces text differently from the benchmark's own extraction. Matching with whitespace normalised found only 135 of 189. |
| About 900 questions | 926 questions: 776 LegalBench-RAG-mini + 150 FinanceBench | These are the exact counts. The split (seed 385) is 185 tune and 741 held-out. |

## Design decisions not spelled out in the proposal

- **LegalBench-RAG-mini is rebuilt exactly the way the benchmark's own `benchmark.py` builds it**: 194 questions per sub-dataset, sorted by a file-path-seeded key. That gives 72 documents and 8.7M characters.
- **The retrieval pool is each benchmark's whole corpus** (72 legal docs, 84 filings), not just the question's own document. This is how LegalBench-RAG is scored, and it is the harder, more realistic setting.
- **Shared sentence "units."** All three chunkers group the same sentence-like units. Units are split on . ! ? ; and blank lines, up to 96 tokens, with a hard cap of 192. The only difference between chunkers is therefore where the boundaries fall.
- **Retrieval budget is 2,000 WordPiece tokens for every setup.** The last retrieved chunk is cut at a unit boundary to fit the budget.
- **Semantic boundaries are always decided with MiniLM.** Both semantic chunkers place boundaries using all-MiniLM-L6-v2 sentence embeddings, whichever embedder does the retrieval. The chunk sets are therefore identical across embedders, and the 3 x 3 stays fully crossed.
- **Clustering chunker**: agglomerative (average-linkage) clustering on lambda x semantic distance + (1 - lambda) x position distance, after Qu et al. It runs in blocks of 256 units so that 300-page filings fit in memory. Clusters can be non-contiguous.
- **bge-large gets its query instruction** ("Represent this sentence for searching relevant passages: ") on queries only, as its model card specifies.
- **Embeddings run in float16 on the Mac GPU.** This is 3-4x faster, and cosine agreement with float32 was at least 0.9995 on a 128-chunk check.
- **The tuning embedder is MiniLM**, the cheapest of the three.
