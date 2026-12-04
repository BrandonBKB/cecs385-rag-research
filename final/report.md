<div class="title-page">
<h1 class="title">Chunking Strategy or Embedding Model?<br>A Controlled Comparison for Retrieval over Long Contracts and Financial Filings</h1>
<p class="author">Brandon Burkart</p>
<p class="meta">CECS 385: Transdisciplinary Research Methods for Emerging Technologies<br>Dr. Aysegul Cuhadar<br>University of Tennessee, Knoxville<br>December 3, 2026</p>
</div>

## Abstract

Retrieval-augmented generation (RAG) systems answer questions about long documents by splitting them into chunks, embedding each chunk as a vector, and passing the best matches to a language model. Teams must choose a chunking strategy and an embedding model, but there is little evidence about which matters more for contracts and financial filings. This study extends Qu et al.'s comparison of chunkers and embedders from general question-answering benchmarks to that setting. I ran a fully crossed 3 × 3 experiment: three chunkers (fixed-size, breakpoint-based semantic, and clustering-based semantic) by three open-source embedding models (all-MiniLM-L6-v2, all-mpnet-base-v2, and bge-large-en-v1.5). The data were 926 expert-annotated questions over 156 documents from LegalBench-RAG-mini and FinanceBench. After tuning on 185 questions, all nine setups were scored on 741 held-out questions by evidence recall: the share of expert-marked evidence found within a 2,000-token budget. The best setup, fixed-size chunking with mpnet, found 40.9% of the evidence. Changing the embedder moved recall by 6.7 points and changing the chunker by 6.3 points. Both effects were significant in a repeated-measures ANOVA (p < .001) and did not interact (p = .76). Fixed-size chunking was best with every embedder. Clustering trailed it by 6.3 points (95% CI 4.2 to 8.3) and breakpoint by 1.6 (CI −0.1 to 3.3). For 60 sampled questions, a local model answered from each setup's retrieved text and a second local model graded the answers. Answer correctness varied across setups by 11.7 points, less than the 17.9-point range of recall on the same questions. This supports H3 in direction, but the 95% bootstrap interval for the difference (−10.5 to 13.8) includes zero. For corporate documents, both choices matter about equally. Practitioners should start with fixed-size chunks and invest in the embedding model and retrieval quality.

## 1. Introduction

Large language models (LLMs) are increasingly used to answer questions about documents that organizations already hold: contracts, privacy policies, merger agreements, and annual reports. These documents are too long to give to a model whole, so most systems use retrieval-augmented generation (RAG) [1]. The system splits each document into chunks, converts every chunk into a vector with an embedding model, and, for each question, retrieves the chunks whose vectors are closest to the question's vector. Only those chunks reach the language model. If the passage that holds the answer is split badly or is not retrieved, the model never sees it, and nothing later in the pipeline can recover it. Barnett et al. list "missed the top-ranked documents" and "not in context" among the main failure points of real RAG systems [2].

Two of the earliest design choices are therefore the **chunking strategy** and the **embedding model**. Both are usually set once and rarely revisited. Semantic chunkers, which place chunk boundaries where the topic changes, are widely promoted but cost extra computation. Larger embedding models cost more to run. The people affected by this choice are the engineers who build document-question systems, the organizations that pay for the computation, and the lawyers, analysts, and compliance staff who rely on the answers. A wrong answer about a contract clause or a revenue figure has real consequences.

**Research question.** For question answering over long corporate documents, which matters more for retrieving the right evidence and for answering correctly: the chunking strategy or the embedding model?

**Hypotheses.** These were fixed in the proposal and restated after instructor feedback:

- **H1:** Changing the embedding model will change mean evidence recall more than changing the chunking strategy (embedder spread > chunker spread, in points).
- **H2:** Each semantic chunker will be within ±2 points of fixed-size chunking in mean evidence recall (the 95% confidence interval of the difference must lie inside ±2).
- **H3:** Across the nine setups, the range (maximum minus minimum) of mean answer correctness will be smaller than the range of mean evidence recall. In other words, differences in retrieval will shrink by the time they reach the final answers.

## 2. Literature and context

**RAG and where it fails.** Lewis et al. introduced RAG as a way to ground a generator in retrieved text [1]. Later engineering studies found that most failures happen before generation. Barnett et al.'s case studies identify missed retrieval and lost context as two of seven recurring failure points [2]. Cuconasu et al. show that what the retriever passes to the model, including irrelevant passages, changes answer accuracy substantially [3]. Together these studies motivate measuring retrieval directly, not only final answers.

**Chunking versus embedding.** Wang et al. searched for best practices across the RAG pipeline, evaluating options stage by stage, including chunking and embedding choices, on general benchmarks [4]. A stage-by-stage search identifies a good configuration but does not compare the size of one stage's effect with another's on the same questions. Qu et al. ran the closest prior comparison. Across document retrieval, evidence retrieval, and answer generation on general question-answering data, semantic chunking rarely beat fixed-size chunking by enough to justify its cost [5]. Their documents were mostly short or stitched together from short passages. That leaves open whether the result holds for long, single-source documents with dense legal or financial language, where topic boundaries may matter more.

**Benchmarks for corporate documents.** LegalBench-RAG supplies questions over contracts, non-disclosure agreements, merger agreements, and privacy policies, with expert-marked character spans as evidence. Its authors report low retrieval precision and recall even for strong setups [6]. FinanceBench supplies questions over 10-K and 10-Q filings with evidence pages and reference answers, and showed that general-purpose RAG setups answered many of them incorrectly [7]. Neither benchmark paper isolated the chunker and the embedder as crossed factors.

**Evaluation.** Evidence recall can be computed exactly when evidence spans are marked. Answer correctness needs a judgment. RAGAS proposed reference-free LLM-based metrics for RAG [8], and Zheng et al. showed that a strong LLM judge agrees with human preferences at rates close to human-human agreement, while documenting position, verbosity, and self-enhancement biases [9].

**The gap.** No prior study crosses chunker and embedder in a single repeated-measures design, on long legal and financial documents, with exact evidence-level scoring. This study fills that gap by extending Qu et al.'s comparison [5] to these documents, with both factors varied together on the same questions.

## 3. Research design and methods

**Design.** The study is a within-subjects 3 × 3 factorial experiment. Every question is run under every combination of chunker and embedder, so the question is the unit of repeated measurement. The study is quantitative and computational, and no human participants were involved.

**Data.** LegalBench-RAG-mini was rebuilt exactly as the benchmark's own script builds it: 194 questions from each of four sub-datasets (ContractNLI, CUAD, MAUD, PrivacyQA), 776 questions over 72 documents [6]. FinanceBench's 150 open-source questions cover 84 public filings [7]. The FinanceBench evidence passages had to be located inside text extracted from the PDFs. Matching on letters and digits only, then mapping back to character offsets, located all 189 of 189 passages. A whitespace-normalised match found only 135. In total there are 926 questions, 156 documents, and about 49 million characters. A fixed random split (seed 385) set aside 185 questions (20%) for tuning and 741 (80%) for the held-out test: 626 legal and 115 finance (Table 1).

<p class="cap">Table 1. Data used in the study.</p>

| Benchmark | Documents | Questions | Held-out | Evidence | Reference answer |
|---|---|---|---|---|---|
| LegalBench-RAG-mini | 72 (contracts, NDAs, M&A, privacy) | 776 | 626 | Expert character spans | The evidence passage |
| FinanceBench (open set) | 84 (10-K, 10-Q, 8-K filings) | 150 | 115 | Evidence pages, located in text | Short analyst answer |

**Independent variables.**

- *Chunker* (3 levels). All three chunkers group the same sentence-like units (279,000 units, split on sentence punctuation and blank lines), so they differ only in where boundaries fall. **Fixed-size** packs consecutive units up to the maximum. **Breakpoint semantic** starts a new chunk where the cosine distance between neighbouring sentence embeddings exceeds a percentile threshold. **Clustering semantic** groups units by agglomerative clustering on λ × semantic distance + (1 − λ) × positional distance, after Qu et al. [5]. Clusters may be non-contiguous. Every chunk is at most 254 WordPiece tokens. Both semantic chunkers place boundaries with MiniLM sentence embeddings regardless of the retrieval embedder, so all three embedders search identical chunk sets and the design stays fully crossed.
- *Embedder* (3 levels): all-MiniLM-L6-v2 (22M parameters, 384 dimensions), all-mpnet-base-v2 (110M, 768) [10], and bge-large-en-v1.5 (335M, 1,024) [11], all from Hugging Face. bge-large receives its recommended query instruction on queries only.

**Retrieval.** Search is exact cosine similarity over every chunk in the benchmark's whole corpus (72 or 84 documents), not only the question's own document. This is how LegalBench-RAG is scored, and it is the harder, more realistic setting. Ranked chunks are added until a budget of 2,000 tokens is reached, so every setup gives the reader the same amount of text.

**Dependent variables.**

- *Evidence recall* (primary): the share of expert-marked evidence characters that fall inside the retrieved text, averaged over questions (0–100%).
- *Answer correctness* (H3): whether the generated answer is correct (1) or not (0), averaged to a percentage. A local open-source model, Qwen2.5-7B-Instruct (4-bit, run with MLX) [12], answered each question using only the retrieved text, with greedy decoding and at most 200 output tokens. It was told to reply "Not found in the provided context" if the excerpts did not contain the answer. A separate, larger model, Qwen2.5-14B-Instruct (4-bit) [12], graded each answer against the benchmark's reference answer. It wrote one sentence naming the reference's main point and whether the answer states it, then gave a verdict of CORRECT or INCORRECT. For legal questions the rubric asks whether the answer gives the same answer to the question (the same provision, yes/no, or obligation, in the same direction between the parties), without penalizing missing or extra details. For finance questions it asks whether the answer reaches the same number or conclusion, allowing for rounding and units. Answers of "Not found" were scored incorrect without grading. The 7B model's own grades (a one-word verdict, the original plan) are reported as a sensitivity check.

**Procedure.** (1) Build questions, documents, and the split. (2) Build chunkers and embedders, and run a 50-question pilot. (3) Tune on the 185 tuning questions only, using MiniLM: breakpoint percentile ∈ {80, 90, 95} and clustering λ ∈ {0.3, 0.5, 0.7}. The chosen values (percentile 90, λ 0.7) were frozen in a configuration file before any held-out question was scored. (4) Score all nine setups on the 741 held-out questions. (5) Generate and grade answers for a random sample of held-out questions under all nine setups. (6) Analyse.

**Analysis.** Following instructor feedback, legal and finance are analysed separately as the primary analysis and pooled as a secondary one. Main effects and the interaction are tested with a two-way repeated-measures ANOVA (subject = question; within factors = chunker and embedder; statsmodels AnovaRM). Because recall is bounded and has many zeros, Friedman tests are reported as a nonparametric check. H1 compares the spread (maximum minus minimum) of the three embedder means with the spread of the three chunker means. H2 uses 95% t-intervals on per-question differences (fixed minus each semantic chunker, averaged over embedders). H3 compares the ranges of correctness and recall across the nine setups, with 95% bootstrap confidence intervals from 5,000 resamples of questions.

**Tools.** Python 3.12 (uv), sentence-transformers 6.3, PyTorch 2.15 in float16 on an Apple M5 GPU (cosine agreement with float32 ≥ 0.9995 on a 128-chunk check), NumPy, pandas, SciPy, statsmodels, matplotlib, and mlx-lm 0.32. Everything ran on one laptop. No document text, question, or answer was sent to an outside service.

**Changes since the proposal, and why.** (a) The maximum chunk size changed from 512 to 254 tokens, because at 512, MiniLM would have cut off 99.6% of chunks and mpnet 99.4%. At 254 no model truncates any chunk. (b) Hosted vector storage (Supabase) was dropped. Exact search over local arrays gives the same rankings with no outside storage. (c) Standard two-way ANOVA was replaced by repeated-measures ANOVA, because the same questions appear in every setup. (d) Legal and finance are analysed separately. (e) H3 was restated as a measurable comparison of ranges. (f) Answer generation was planned for 300 held-out questions. Only 60 questions (540 answer–grade pairs) were completed in the time available, about 9 seconds per pair on the laptop. Questions were processed in a fixed random order with all nine setups per question, so the completed set is still a random, fully crossed sample. (g) The grader changed during the run. The plan was for the 7B generator to grade its own answers with a one-word verdict. Hand-reading the first legal grades showed that it marked clearly correct answers wrong. For example, an answer that restated a contract's license grant almost word for word was marked INCORRECT. On 8 hand-labelled cases the original grader agreed with the hand label 4 times. A revised one-word rubric and a larger model without reasoning did no better. The separate 14B grader with a one-sentence reason agreed 6 times out of 8, and it also removes self-grading, so it became the primary grader. All of its errors on those cases, like the original grader's, marked correct answers wrong. Both sets of grades are reported. (h) The planned RAGAS faithfulness score and a 50-item human check of grades were not completed, and this is a limitation (Section 6).

## 4. Results

**Evidence recall (all 741 held-out questions).** Table 2 and Figure 1 show mean recall for every setup. Fixed-size chunking was the best chunker with every embedder, and fixed-size with mpnet was the best setup (40.9%). MiniLM trailed the two larger models by about 6 points, and bge-large (335M parameters) was no better than mpnet (110M). Recall on finance was about half of legal recall, and fixed-size was best on both.

<p class="cap">Table 2. Mean evidence recall (%) by setup, held-out questions.</p>

| Chunker | MiniLM | mpnet | bge-large | | Legal (n = 626): MiniLM / mpnet / bge | Finance (n = 115): MiniLM / mpnet / bge |
|---|---|---|---|---|---|---|
| Fixed-size | 34.9 | **40.9** | 40.2 | | 37.7 / 44.3 / 43.6 | 19.6 / 22.2 / 21.9 |
| Breakpoint | 33.1 | 39.4 | 38.8 | | 36.1 / 43.0 / 42.2 | 16.2 / 19.7 / 20.1 |
| Clustering | 27.7 | 35.4 | 34.2 | | 30.5 / 38.9 / 37.5 | 12.3 / 16.6 / 16.2 |

<figure><img src="../figures/recall_3x3_light.png"><figcaption>Figure 1. Mean evidence recall (%) for the nine setups on the 741 held-out questions. Bars are grouped by chunker and coloured by embedding model. Fixed-size chunking is highest with every embedder, and MiniLM is lowest with every chunker.</figcaption></figure>

**H1 (embedder matters more than chunker).** Pooled, the embedder spread was 6.7 points (MiniLM 31.9%, mpnet 38.6%, bge-large 37.7%) and the chunker spread was 6.3 points (fixed 38.7%, breakpoint 37.1%, clustering 32.4%). H1 is supported only by a margin of 0.4 points, which is effectively a tie. The datasets disagree. On legal documents the embedder spread was larger (7.3 vs 6.3). On finance it reversed (3.5 vs 6.2), and the embedder effect was not significant in the ANOVA (Table 3).

<p class="cap">Table 3. Two-way repeated-measures ANOVA and Friedman tests on evidence recall.</p>

| Analysis | Chunker | Embedder | Chunker × embedder |
|---|---|---|---|
| Pooled (n = 741) | F = 22.1, p < .001, η²p = .029 | F = 26.7, p < .001, η²p = .035 | F = 0.46, p = .76 |
| Legal (n = 626) | F = 17.5, p < .001 | F = 24.6, p < .001 | F = 0.39, p = .82 |
| Finance (n = 115) | F = 6.0, p = .003 | F = 2.1, p = .12 | F = 0.13, p = .97 |
| Friedman χ², pooled / legal / finance | 37.4 / 26.1 / 12.6 (all p ≤ .002) | 46.8 / 39.0 / 7.8 (p < .001 / < .001 / .02) | – |

Both main effects were significant pooled and on legal documents, and the interaction was not significant anywhere. The best chunker does not depend on the embedder. Effect sizes were small (partial η² of .03 to .05). On finance the nonparametric Friedman test did find an embedder effect (p = .02) that the ANOVA did not (p = .12), so the finance embedder result should be read as weak rather than absent.

**H2 (semantic chunkers within ±2 points of fixed-size).** Breakpoint chunking trailed fixed-size by 1.6 points, with a 95% CI of −0.1 to 3.3. The point estimate is inside ±2, but the interval is not, so H2 is not supported for breakpoint. Clustering trailed by 6.3 points (CI 4.2 to 8.3), so H2 fails for clustering. Neither semantic chunker beat fixed-size in any embedder or dataset.

**How retrieval fails.** Results were mostly all-or-nothing. Across all setups, 52% of question-setup runs found none of the evidence. For fixed-size with mpnet, 47% of questions had zero recall. Yet 88% of those zero-recall questions still retrieved text from the correct document, so the typical failure is the wrong section of the right document, not the wrong document. Recall varied widely by sub-dataset, from 69.2% (PrivacyQA) and 49.3% (ContractNLI) down to 13.1% (MAUD merger agreements) and 18–30% on FinanceBench.

**H3 (differences shrink from retrieval to answers; 60 questions × 9 setups = 540 answers).** Table 4 and Figure 2 compare recall and answer correctness for the same 60 questions (47 legal, 13 finance). Overall, 25.2% of answers were graded correct, and 54.6% of answers said the information was not found. Across the nine setups, correctness ranged from 21.7% to 33.3%, a range of **11.7 points**. Recall ranged from 24.3% to 42.2%, a range of **17.9 points**. The correctness range was 6.2 points smaller, which is the direction H3 predicts. However, the 95% bootstrap interval for that difference is −10.5 to 13.8 points, and the correctness range was smaller in only 59% of the 5,000 resamples. **H3 is therefore supported in direction but not confirmed statistically.** The legal subset (5.5 points smaller, CI −12.2 to 17.8) and the finance subset (3.9 points smaller, CI −20.1 to 19.0) agree in direction. The original 7B self-grader gave the same ranges (11.7 against 17.9 points, CI −9.2 to 14.8), although it rated fewer answers correct (19.6% against 25.2%), and the two graders agreed on 91.5% of answers. A repeated-measures ANOVA on correctness found no significant chunker effect (F = 1.64, p = .20), embedder effect (F = 0.47, p = .63), or interaction (p = .15). Fixed-size with mpnet was again the best setup, at 33.3% correct.

<p class="cap">Table 4. Evidence recall and answer correctness (%) on the same 60 sampled questions.</p>

| Chunker | MiniLM recall / correct | mpnet recall / correct | bge-large recall / correct |
|---|---|---|---|
| Fixed-size | 35.8 / 30.0 | **42.2 / 33.3** | 37.9 / 21.7 |
| Breakpoint | 31.9 / 21.7 | 34.1 / 21.7 | 35.5 / 28.3 |
| Clustering | 24.3 / 21.7 | 33.1 / 26.7 | 29.3 / 21.7 |

<figure><img src="../figures/recall_vs_correct.png"><figcaption>Figure 2. Evidence recall (blue) and answer correctness (orange), in percent, for each setup on the 60 sampled questions. Correctness varies less across setups than recall does, but the difference in ranges is not statistically reliable at this sample size.</figcaption></figure>

**Answers depend on retrieval.** When a setup retrieved none of the evidence, 12.6% of answers were still graded correct (n = 285). This rose to 25.6% with partial recall (n = 78) and to 45.2% when more than half the evidence was retrieved (n = 177), a point-biserial correlation of r = .37. Of the 404 wrong answers, 61.6% came from runs that retrieved none of the evidence (retrieval misses) and 24.0% from runs that retrieved more than half of it (answer misses). Most wrong answers (73.0%) were the model saying the information was not found.

## 5. Discussion

**What the results mean for the research question.** For long corporate documents, neither choice clearly dominates. The embedder mattered slightly more overall and on legal text, the chunker mattered more on financial filings, and the two did not interact. A practical reading is that the two choices can be made independently. The best chunker (fixed-size) does not change when the embedder changes, so a team can fix the chunker and then compare embedders, or the reverse, without testing every combination.

**Comparison with earlier work.** The chunker result agrees with Qu et al. [5]. Semantic chunking cost more (it requires embedding every sentence first) and never beat fixed-size chunking. Clustering, which can join non-adjacent sentences, did worst. One likely reason is that legal and financial evidence depends on surrounding context, such as a defined term in one sentence and its condition in the next, which fixed-size chunks keep together. The embedder result adds a cost finding. The 335M-parameter bge-large did no better than the 110M-parameter mpnet, so model size alone did not buy retrieval quality here. The low absolute recall agrees with the LegalBench-RAG authors' own baselines [6].

**From evidence to answers.** The answer results point the same way as H3: setups differed less in correct answers than in evidence found. Two things likely shrink the differences. First, the answer model often declined to answer even with good evidence ("not found" in many runs with high recall), which caps correctness for every setup. Second, about one correct answer in four came from a run with zero measured recall. For finance, the same figure often appears in several places in a filing, so an answer can be right without the marked evidence. Answers are therefore not a simple function of recall. With 60 questions the interval is too wide to confirm H3, so this is preliminary evidence. The retrieval-versus-answer split also matters for practice. About three in five wrong answers were retrieval misses, so improving retrieval remains the larger lever, consistent with Barnett et al.'s failure points [2].

**What the results do not show.** These are associations under one controlled configuration. They do not show that fixed-size chunking is best at other chunk sizes, budgets, or rerankers, or with commercial embedding models. They also do not show that the same ranking holds for other document types.

## 6. Limitations

- **Answer sample size and judge.** Answers were generated for 60 questions, not the planned 300, and graded by a 14-billion-parameter local model. That grader was checked against only 8 hand-labelled answers, where it agreed on 6. Both of its errors marked a correct answer wrong, so the absolute correctness figures are probably underestimates. LLM judges have known biases [9]. Because the same judge grades every setup, a consistent bias would largely cancel in comparisons between setups, but the absolute correctness level is less certain than the recall results.
- **Legal reference answers are passages.** LegalBench-RAG's "answers" are the evidence text itself, so correctness on legal questions partly measures whether the answer restates the passage.
- **Tuning.** Semantic chunkers were tuned with MiniLM only, and the best clustering λ (0.7) was at the edge of the tested grid, with tuning recall still rising (31.3, 32.5, 34.3). A larger λ might narrow, but on the tuning trend would not close, the 6-point gap.
- **One chunk size and one budget.** All results use a 254-token maximum and a 2,000-token budget. Other settings could change the ranking.
- **Finance subset is small.** With 115 held-out finance questions, the finance effects have wide intervals.
- **Statistics.** Recall is bounded and zero-heavy, so ANOVA is an approximation. The Friedman tests agree on every effect except the finance embedder effect.

## 7. Ethical, social and disciplinary considerations

**Privacy and data.** All data are public benchmarks of published contracts, policies, and SEC filings, and they contain no personal records. No human participants were involved, so no consent was needed. The original plan used a hosted vector database. I dropped it so that no document text left the laptop, and I used a local model for both generating and grading answers. This also shows that the method can be repeated by an organization whose documents cannot be sent to a cloud service, which is the realistic case for contracts and filings.

**Bias and fairness.** The embedding models and the answer model were trained mainly on English web text, and they may represent legal and financial language unevenly. The large recall differences across sub-datasets (69% on privacy policies against 13% on merger agreements) mean that a system tuned on one kind of document can quietly fail on another. That risk falls on whoever relies on the answers, such as a small business reading a contract without a lawyer. Using an LLM as the grader adds its own biases [9]. I reduced that risk by using a fixed rubric, greedy decoding, and the same judge for every setup, and I report it as a limitation.

**Social effects.** RAG tools are marketed as making contracts and filings easy to query. This study's best setup found less than half of the expert-marked evidence. That finding argues for showing users the retrieved passages and for not presenting generated answers about legal or financial documents as authoritative.

**Disciplinary considerations.** The project combines information retrieval, natural-language processing, and statistics with legal and financial domain knowledge. Legal evidence is spread across defined terms and cross-references, and financial evidence often sits in tables. Both shaped the design, through the evidence-matching fix for PDF tables and the choice to score against expert spans.

**Environmental cost.** All runs used one laptop GPU, and the finding that a mid-size embedder and simple chunking match larger alternatives also points to lower computation.

## 8. Conclusions and recommendations

**Answer to the research question.** For retrieval over long contracts and financial filings, the embedding model and the chunking strategy matter about equally: 6.7 against 6.3 points of evidence recall, with no interaction. The embedder mattered slightly more on legal documents and the chunker more on financial filings. Simple fixed-size chunking was never beaten. At the answer stage, the differences between setups narrowed (11.7 against 17.9 points), as H3 predicted, but a 60-question sample cannot confirm this statistically.

**Recommendations.**

1. Start with fixed-size chunks that fit the embedder's input limit. Semantic chunkers added cost and lowered recall.
2. Compare embedders on your own documents, but do not assume a bigger model is better. mpnet matched bge-large at one-third the size.
3. Because most misses retrieve the right document but the wrong section, put effort into within-document ranking, for example a reranker or document-level filtering, before changing chunkers.
4. Measure retrieval directly, not only final answers. Final-answer scores hid much of the retrieval difference here, so a team that tests only answers may wrongly conclude that the retrieval setup does not matter.
5. Keep chunk length within every model's input limit. At 512 tokens, two of the three models would have silently truncated almost every chunk.

## 9. Personal reflection

Before this class, I didn't really do research. I thought of it as looking things up online. Getting to choose my own project, on something I actually use in my daily work, made it a lot more interesting. I build RAG systems for clients, but usually with modern AI models where many of the decisions are already made for me. This project made me go down to the basic level, look at each decision myself with limited resources, and understand what is actually going on.

The biggest surprise was that fixed-size chunking beat the "smart" semantic chunkers. You would think splitting by meaning would work better, but the data said otherwise. The AI grader being wrong was a surprise too. The hardest part for me was the statistics: understanding them well enough to really know what I'm talking about. Dr. Cuhadar's feedback on chunk size helped the most. Without it, two of my three models would have been cutting off most of every chunk.

Two of my hypotheses did not clearly hold, and I feel good about reporting that. It's good to be wrong and learn why you were wrong. Expecting something doesn't make it accurate, and data is how you find out.

I used Claude for the code and the drafting. That let me spend my time learning the results and how to explain them, which matters most in industry: nobody asks you to walk through the code, but you do have to explain the concept. Without it, I would have chosen a much simpler and less interesting project. On the communication side, the progress presentation taught me that simpler is better. It's better to explain things as plainly as possible than to over-explain terms. In my own work I will probably keep letting strong AI models make most of these build decisions, but now I understand what those decisions are. Looking back, I would keep the same question and design, but I would start the answer generation much earlier. It was the slowest step by far, and it is why I only got through 60 questions instead of 300. I would also check a sample of the AI grader's grades by hand before trusting it, instead of finding out partway through the run that it was too strict.

## References

[1] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Advances in Neural Information Processing Systems 33 (NeurIPS)*, 2020, pp. 9459–9474.

[2] S. Barnett, S. Kurniawan, S. Thudumu, Z. Brannelly, and M. Abdelrazek, "Seven failure points when engineering a retrieval augmented generation system," in *Proc. IEEE/ACM 3rd Int. Conf. AI Engineering – Software Engineering for AI (CAIN)*, 2024, pp. 194–199, doi: 10.1145/3644815.3644945.

[3] F. Cuconasu et al., "The power of noise: Redefining retrieval for RAG systems," in *Proc. 47th Int. ACM SIGIR Conf. Research and Development in Information Retrieval*, 2024, pp. 719–729, doi: 10.1145/3626772.3657834.

[4] X. Wang et al., "Searching for best practices in retrieval-augmented generation," in *Proc. 2024 Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2024, pp. 17716–17736, doi: 10.18653/v1/2024.emnlp-main.981.

[5] R. Qu, R. Tu, and F. S. Bao, "Is semantic chunking worth the computational cost?" in *Findings of the Association for Computational Linguistics: NAACL 2025*, 2025, pp. 2155–2177, doi: 10.18653/v1/2025.findings-naacl.114.

[6] N. Pipitone and G. Houir Alami, "LegalBench-RAG: A benchmark for retrieval-augmented generation in the legal domain," arXiv:2408.10343, 2024.

[7] P. Islam, A. Kannappan, D. Kiela, R. Qian, N. Scherrer, and B. Vidgen, "FinanceBench: A new benchmark for financial question answering," arXiv:2311.11944, 2023.

[8] S. Es, J. James, L. Espinosa-Anke, and S. Schockaert, "RAGAS: Automated evaluation of retrieval augmented generation," in *Proc. 18th Conf. European Chapter of the Association for Computational Linguistics: System Demonstrations (EACL)*, 2024, pp. 150–158.

[9] L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," in *Advances in Neural Information Processing Systems 36 (NeurIPS), Datasets and Benchmarks Track*, 2023.

[10] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. 2019 Conf. Empirical Methods in Natural Language Processing and 9th Int. Joint Conf. Natural Language Processing (EMNLP-IJCNLP)*, 2019, pp. 3982–3992, doi: 10.18653/v1/D19-1410.

[11] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie, "C-Pack: Packed resources for general Chinese embeddings," in *Proc. 47th Int. ACM SIGIR Conf. Research and Development in Information Retrieval*, 2024, pp. 641–649, doi: 10.1145/3626772.3657878.

[12] Qwen Team (A. Yang et al.), "Qwen2.5 technical report," arXiv:2412.15115, 2024.

<div class="appendix" markdown="1">

## Appendix A. Data dictionary

The main output files are in `results/`. Sources: LegalBench-RAG (benchmark's Dropbox release, see its GitHub README) and FinanceBench (github.com/patronus-ai/financebench). Neither contains personal data.

<p class="cap">Table A1. retrieval_heldout.csv (one row per held-out question × setup; 6,669 rows).</p>

| Variable | Meaning | Type / units |
|---|---|---|
| qid | Question identifier (sub-dataset + number) | string |
| dataset | legalbench or financebench | category |
| subset | contractnli, cuad, maud, privacy_qa, or a FinanceBench question type | category |
| chunker | fixed, breakpoint, or cluster | category (independent variable) |
| params | Frozen chunker setting (e.g., breakpoint_percentile90, cluster_lam0.7) | string |
| embedder | minilm, mpnet, or bge-large | category (independent variable) |
| recall | Share of expert evidence characters inside the 2,000 retrieved tokens | proportion 0–1 |
| precision | Share of retrieved characters that are evidence | proportion 0–1 |
| doc_hit | Any retrieved text came from the evidence document | boolean |

<p class="cap">Table A2. answers_heldout.jsonl (one record per sampled question × setup).</p>

| Variable | Meaning | Type / units |
|---|---|---|
| qid, dataset, subset, chunker, embedder | As in Table A1 | string / category |
| answer | Answer generated by Qwen2.5-7B-Instruct from the retrieved text | text |
| verdict_raw | Raw output of the original 7B self-judge (sensitivity check) | text |
| correct | Original 7B self-judge said CORRECT | boolean (0/1) |
| (answers_regraded.jsonl) judge, verdict_v2_raw, correct_v2 | Primary grade from Qwen2.5-14B-Instruct (reason, then verdict); keyed by qid, chunker, embedder | string / boolean (0/1) |

Other files: `data/questions.jsonl` (question, reference answer, evidence spans with document id and character offsets), `data/split.json` (tune/held-out ids), `config/frozen.json` (tuned settings), `results/tuning.csv` (tuning-grid scores), `results/summary_retrieval.json`, `results/robustness.json`, `results/summary_answers.json` (all test statistics), and `figures/` (all charts).

## Appendix B. Extra tables

<p class="cap">Table B1. Tuning results (185 tuning questions, MiniLM, mean recall %).</p>

| Chunker | Setting | Recall |
|---|---|---|
| Fixed-size | – | 39.4 |
| Breakpoint | percentile 80 / **90** / 95 | 34.6 / **36.3** / 35.6 |
| Clustering | λ 0.3 / 0.5 / **0.7** | 31.3 / 32.5 / **34.3** |

<p class="cap">Table B2. Recall by sub-dataset, fixed-size + mpnet (held-out).</p>

| PrivacyQA | ContractNLI | CUAD | MAUD | FB novel | FB metrics | FB domain |
|---|---|---|---|---|---|---|
| 69.2 | 49.3 | 48.1 | 13.1 | 30.0 | 19.4 | 18.0 |

<p class="cap">Table B3. Answer outcomes by retrieval (540 answers, 14B grader).</p>

| Recall of the run | Answers | Graded correct |
|---|---|---|
| 0 (no evidence retrieved) | 285 | 12.6% |
| More than 0, up to 50% | 78 | 25.6% |
| More than 50% | 177 | 45.2% |

<p class="cap">Table B4. H3 range test, all graders and subsets (points; 95% bootstrap CI of recall range minus correctness range).</p>

| Analysis | Recall range | Correctness range | Difference (CI) |
|---|---|---|---|
| Pooled, 14B grader (primary) | 17.9 | 11.7 | 6.2 (−10.5 to 13.8) |
| Legal, 14B grader (n = 47) | 22.6 | 17.0 | 5.5 (−12.2 to 17.8) |
| Finance, 14B grader (n = 13) | 27.0 | 23.1 | 3.9 (−20.1 to 19.0) |
| Pooled, original 7B self-grader | 17.9 | 11.7 | 6.2 (−9.2 to 14.8) |

## Appendix C. Code excerpts

Retrieval with a fixed token budget (`src/pipeline.py`):

```python
def retrieve(q_emb, chunk_emb, chunks, budget=BUDGET_TOKENS):
    """Exact cosine ranking; take chunks in order until the token budget is used."""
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
```

The H3 range test with bootstrap intervals (`src/analyze_answers.py`, abridged):

```python
rng_of = lambda m: (m.mean(0).max() - m.mean(0).min()) * 100   # range across 9 setups, points
for _ in range(5000):
    i = RNG.integers(0, n, n)                                    # resample questions
    boots["diff"].append(rng_of(rec[i]) - rng_of(cor[i]))        # recall range - correctness range
```

The full code, run order, and software versions are in the submitted materials (README.md).

## Appendix D. AI Use Statement

**1. Tools used.** (a) Claude (Anthropic), used through Claude Code, an AI coding and writing assistant. (b) Qwen2.5-7B-Instruct and Qwen2.5-14B-Instruct, open-source language models run locally. They are part of the study's method (they generated and graded the answers for H3, Section 3), not writing aids. (c) Claude was also used to search the web to confirm reference details.

**2. What each was used for, and where.**

- *Code (all of `src/`):* Claude wrote the Python code for data preparation, the three chunkers, retrieval and scoring, tuning, answer generation and grading, and all statistical analysis and charts, following the design in my proposal and the instructor's feedback.
- *Running the study:* Claude ran the scripts on my laptop, including tuning, retrieval, and the answer-generation run on December 3.
- *Analysis:* Claude computed the statistics and made the figures. All numbers in this report come from those scripts' output files (`results/`).
- *Writing:* Claude drafted the text of this report, the slides, speaker notes, and README. The personal reflection was written by Claude from my own written answers to reflection questions, keeping my wording and opinions. The research question, hypotheses, datasets, and the design changes made in response to instructor feedback were decided earlier in the project and recorded in `notes/decisions_and_deviations.md`.
- *Literature:* the seven sources from my proposal and progress update were kept. Claude added five (Lewis et al., Zheng et al., Reimers and Gurevych, Xiao et al., Qwen Team) to cite the methods and models used.

**3. What I did with the output.** I directed the work, chose among options, and reviewed the results, slides, and report. I used the code as generated after checking its outputs, for example the pilot's evidence-recall numbers and the 0% truncation check. The text was edited to match what the results actually show.

**4. AI-generated or AI-edited parts of the submitted files.** All code, all figures, and the first draft of all text in this report, the slides, and the README were generated by an AI tool (Claude) and then reviewed. The data are public benchmarks, and the results were produced by running that code. The answers in `answers_heldout.jsonl` were produced by Qwen2.5-7B-Instruct, and the grades in `answers_regraded.jsonl` by Qwen2.5-14B-Instruct, as part of the method.

**5. How the output was checked.** Every number in the report was copied from the scripts' output files and checked against them. The tuned settings were frozen before any test question was scored. During the answer run, Claude read the first legal answers and grades and found the original grader too strict. Claude labelled 8 check cases by reading the answer against the reference passage, and those cases were used to choose the final grader (Section 3). This is an AI-assisted check, not an independent human one, and the planned 50-item human check of grades was not completed (Section 6). Every reference was checked to confirm that it exists and that the bibliographic details are correct, using the ACM Digital Library, ACL Anthology, NeurIPS proceedings, and arXiv pages, and the claims attributed to each source were checked against its abstract or text. No source, data, quotation, or result was invented.

</div>
