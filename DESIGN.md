# DESIGN.md — Section 2 RAG Pipeline

This document explains the architectural choices behind the legal-documents RAG pipeline in `section2_rag/`.

---

## Problem framing

The corpus is 500+ PDF contracts and policy documents, English, ~40 pages each. Queries are precise and entity-anchored ("notice period in the NDA with Vendor X", "contracts with limitation of liability above ₹1 crore"). Answers must cite document and page. Hallucination is unacceptable.

Three things about this problem shape every design choice below.

1. **Queries are entity-heavy.** Vendor names, monetary thresholds, clause names. Pure semantic embedding models are poor at exact matches on rare entities, especially numbers and proper nouns.
2. **Documents have structure.** Legal documents are organised into clauses, sections, and sub-sections. Cross-clause context matters ("the limitation of liability above" only makes sense if you also have the clause it modifies).
3. **The cost of a wrong answer is high.** Returning "the notice period is 90 days" when the contract says 30 days is worse than refusing to answer.

---

## Chunking strategy

**Choice.** Hierarchical chunking: structural split first (on section/clause headers), then token-bounded fallback within long sections (800 tokens per chunk, 100-token overlap).

**Why not naive 512-token sliding window.** This is the default for general RAG, but it splits clauses arbitrarily. A 512-token window starting in the middle of a "Termination" clause and ending in the middle of "Confidentiality" produces a chunk where the dominant signal is two unrelated half-clauses. Retrieval becomes noisy and citations become misleading.

**Why structural split first.** I detect common legal section markers using regex: numbered headers (`1.`, `1.1`, `Section 1.`, `Article I`), all-caps headings (`TERMINATION`, `LIMITATION OF LIABILITY`), and explicit `Clause N:` patterns. Each detected section becomes a chunk boundary. This keeps the unit of retrieval semantically coherent.

**Why 800-token overlap fallback.** Some legal sections are pages long (e.g., "Definitions"). A pure structural chunker would create a single 5,000-token chunk, which would (a) exceed embedding model context, (b) dilute retrieval relevance, (c) waste generation tokens. The fallback re-chunks long sections to 800 tokens with 100-token overlap so context near boundaries survives.

**Trade-off accepted.** Some clauses with non-standard headers will be missed and chunked by length only. I accept this rather than building a learned section detector, which would need labelled legal data.

**Page numbers preserved.** Every chunk carries the page number from the source PDF (using `pymupdf`'s page iteration). This is what makes citation possible.

---

## Embedding model choice

**Choice.** `BAAI/bge-small-en-v1.5` (384-dim, ~33M params, ~133MB, MIT license).

**Alternatives considered.**

| Model | Dim | Why not |
|---|---|---|
| `text-embedding-3-small` (OpenAI) | 1536 | Requires API call per chunk at index time, rate-limited, costs money, non-deterministic over time as model updates |
| `all-MiniLM-L6-v2` | 384 | Faster but lower MTEB scores; bge-small dominates it on legal-style English |
| `BAAI/bge-base-en-v1.5` | 768 | Better quality but 3x the memory and 2x the latency for marginal MTEB improvement; not worth it at this scale |
| `BAAI/bge-large-en-v1.5` | 1024 | Overkill for the corpus size; would only matter at 50K+ docs |

**Why bge-small.** It runs locally on CPU at ~50 chunks/second, is deterministic, costs nothing per query, and ranks in the top tier of MTEB for retrieval despite its size. For 3 sample documents the choice is largely cosmetic, but it generalises to the target 500-document scale without changes.

---

## Vector store choice

**Choice.** FAISS `IndexFlatIP` (inner product, exact search).

**Why FAISS over Chroma / Pinecone / Weaviate.**

- **Chroma.** Adds a sqlite/duckdb dependency for what amounts to vector storage. No latency or quality benefit at this scale. Fine for prototyping but more moving parts.
- **Pinecone / Weaviate / Qdrant.** Managed or server-based vector DBs. Useful at scale or when you need filtering/multi-tenancy. Overhead of a running service is not worth it for a 500-doc corpus.
- **FAISS Flat.** No service. Single in-memory index serialised to disk. Exact search means no ANN approximation error. At ~60K chunks (500 docs × 40 pages × ~3 chunks/page) Flat is still fast (~10ms per query on CPU).

**When this changes.** At 50K+ documents (~6M chunks), Flat becomes too slow and memory-hungry. The migration path is `IndexIVFFlat` or `IndexHNSWFlat` — both supported by FAISS without rewriting the surrounding code. Discussed in the scaling section below.

---

## Retrieval strategy

**Choice.** Hybrid retrieval: BM25 (lexical) + dense (semantic), combined via Reciprocal Rank Fusion (RRF). No re-ranker in the v1, with a documented path to add one.

**Why hybrid, not dense-only.**

Dense retrieval is good at semantic matching ("notice period" matching "notification window"). It is bad at exact-entity matching: "Vendor X" or "₹1 crore" will not necessarily come back as the top result if the document phrases it slightly differently or if there are many semantically-similar mentions. BM25 is the opposite: very strong on exact matches, weak on paraphrasing.

Legal queries demand both. "What is the notice period in the NDA with Vendor X?" needs to match the exact entity (Vendor X) AND the concept (notice period, which may be phrased as "termination notice" or "notification window").

**Why RRF over weighted sum or learned fusion.** Reciprocal Rank Fusion is parameter-light: no need to calibrate the relative weights of BM25 and dense scores, which live on different scales. The formula `score(d) = sum_i 1 / (k + rank_i(d))` is robust across query types and is the default fusion method in production search at multiple companies for good reason.

**Top-k.** RRF over BM25 top-20 and dense top-20, returning top-5. The system passes top-3 to the LLM after a final re-rank by RRF score.

**Why no re-ranker in v1.** A cross-encoder re-ranker (`BAAI/bge-reranker-base`) would meaningfully improve precision at the cost of ~200ms per query on CPU. For 3 sample documents the precision gain is small. For the 500-doc target, the re-ranker is the single highest-leverage addition. I have left the hook for it in `retriever.py` and noted it as the v2 priority.

---

## Hallucination mitigation

Three layers, applied in order.

**Layer 1: Refusal on dense cosine similarity.** If the best retrieved chunk has a dense cosine similarity below 0.50, the pipeline refuses with `"I cannot answer this from the provided documents."` The user is told what was searched. This catches off-topic queries before generation.

A note on calibration: my first implementation used the top RRF (Reciprocal Rank Fusion) score as the refusal signal. Running the eval set exposed the problem. RRF scores are bounded at ~`2/(k+0)` when both retrievers return the same top chunk, so with `k=60` the RRF top-1 sits at ~0.033 for almost every query that returns any result. On-topic and off-topic queries ended up scoring indistinguishably: both in the 0.032-0.033 band. The refusal threshold never fired.

Switching to raw dense cosine similarity as the refusal signal fixed this because cosine similarity has a much wider dynamic range on the bge-small embedding space. Empirically, on the sample corpus: on-topic queries score 0.55-0.80, off-topic queries score 0.25-0.45. A threshold of 0.50 separates the two populations cleanly. RRF remains the fusion method for ranking within the retrieved set, which is what it is actually good at; it just is not a useful "is this relevant at all" signal.

**Layer 2: Strict grounding prompt.** The system prompt says:

```
You are answering questions about legal documents. Answer ONLY using the
provided context. If the answer is not in the context, respond exactly:
"I cannot answer this from the provided documents."

Cite every factual claim using [doc_name:page] notation. If you cannot
cite a claim from the context, do not include it in your answer.
```

This is paired with `temperature=0` and `gpt-4o-mini` to keep generation conservative.

**Layer 3: Citation verification (post-generation).** After the LLM responds, I parse all `[doc:page]` citations from the answer and verify each one against the actually-retrieved chunks. If the answer cites a document/page that was not in the retrieved set, the confidence score is reduced and the answer is flagged. This catches the case where the model invents a plausible-looking citation.

**Confidence scoring.** Combines: (a) top-k RRF score, (b) fraction of cited [doc:page] tags that are valid, (c) presence of the refusal string (which sets confidence to 1.0 because the refusal itself is a confident outcome).

**Why these three and not a learned faithfulness model.** I considered using an NLI-based faithfulness scorer (e.g., `AlignScore`) as a fourth layer. It catches subtle hallucinations the citation-check misses (e.g., correct citation but misrepresented content). Left out for v1 to keep the pipeline lean and CPU-fast. Would add it for production.

---

## Scaling to 50,000 documents

The corpus growing 100x changes which components become bottlenecks. Concrete remedies, ordered by which I would tackle first.

**1. Vector index becomes the latency bottleneck.** `IndexFlatIP` over ~6M chunks is too slow (seconds per query) and too memory-heavy. Migration: `IndexHNSWFlat` for in-memory low-latency, or `IndexIVFPQ` for memory-constrained deployment (PQ compresses vectors at the cost of recall). Add a `nprobe` tuning step against a held-out eval set. Expected query latency: <50ms even at 6M chunks with HNSW.

**2. Ingestion throughput becomes the wall-clock bottleneck.** Ingesting 50K PDFs sequentially with PyMuPDF and bge-small at 50 chunks/sec would take days. Remedies: (a) parallelise PDF parsing with `multiprocessing`, (b) batch embeddings on GPU if available (one A100 can embed at ~5,000 chunks/sec for bge-small), (c) move embedding to a dedicated worker pool with a queue. The ingestion service becomes a real service with its own infrastructure.

**3. Re-ranker becomes essential.** At 50K docs, retrieval will surface more near-misses. The cross-encoder re-ranker on top of RRF top-50 → top-5 becomes a precision multiplier. `bge-reranker-base` on CPU adds ~200ms; on GPU, ~30ms. For latency-sensitive deployments, re-ranker is on a separate GPU node with its own throughput characteristics.

**4. Metadata filtering becomes cheaper than search.** Most legal queries can be narrowed by metadata before hitting the vector index: contract type, vendor, date range, jurisdiction. Add structured metadata extraction at ingest time (using a small NER model on each document), store metadata alongside vectors, and apply pre-filtering in FAISS or move to a vector DB that supports filtered search natively (Qdrant, Weaviate).

**5. Eval set must scale with corpus.** A 10-question eval set is fine for 3 documents. For 50K documents covering many contract types, the eval set needs at least 200 questions stratified by document type, query type (lookup vs. comparison vs. aggregation), and difficulty. Build it incrementally from real user queries plus annotator-written hard cases.

**6. Caching layer.** At scale, query patterns are heavy-tailed: a few questions get asked many times. Add a semantic cache (cache by query embedding similarity, not literal string) with a short TTL to absorb repeated queries cheaply.

**7. Move generation off the critical path for batch queries.** "Which contracts contain a limitation of liability clause above ₹1 crore?" is an aggregation query that should not be answered by an LLM iterating over thousands of chunks. At scale, this needs a different architecture: structured extraction at ingest time (extract liability clause amounts to a SQL column) plus SQL-style query routing. The LLM only handles narrative questions.

The pattern overall: at 100x scale, the same logical pipeline holds, but each component crosses a complexity threshold. The biggest single change is splitting the monolithic `pipeline.py` into ingest-service / index-service / query-service so each can be scaled independently.
