# Artikate ML Engineer Assessment

Submission for the Artikate Studio AI/ML/LLM Engineer technical assessment.

**Author:** Sadhika Singh
**Contact:** sadhikasingh26@gmail.com

---

**Live System Walkthrough for section 2 :** https://drive.google.com/file/d/139X_9_D83ibAsdT3Mqv5OBClazme2-6x/view?usp=sharing

## What's in this repo

| Path | Section | Purpose |
|---|---|---|
| `ANSWERS.md` | 1, 3, 4 | Diagnosis log, model selection justification, written answers |
| `DESIGN.md` | 2 | RAG architecture and trade-off reasoning |
| `section2_rag/` | 2 | RAG pipeline implementation + eval harness |
| `section3_classifier/` | 3 | DistilBERT classifier + latency test |
| `data/sample_pdfs/` | 2 | Three sample legal PDFs for testing |
| `tests/` | 3 | Latency assertion test |

---

## Quick start

### 1. Environment

```bash
git clone <this-repo>
cd artikate-ml-task
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. API key

Copy `.env.example` to `.env` and add your OpenAI key:

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
```

The RAG pipeline uses `gpt-4o-mini` for generation (cheap, fast, good enough for legal QA at this scale). The classifier in Section 3 uses no API — it runs locally on a fine-tuned DistilBERT.

### 3. Run Section 2 (RAG)

```bash
# One-time: build the index from sample PDFs (~30s)
python -m section2_rag.ingest

# Interactive query
python -m section2_rag.pipeline

# Run the eval harness (precision@3 over 10 hand-written Q&A pairs)
python -m section2_rag.evaluate
```

### 4. Run Section 3 (Classifier)

```bash
# Train DistilBERT on the included synthetic dataset (~10–15 min on CPU)
python -m section3_classifier.train

# Evaluate on the held-out manually-verified test set
python -m section3_classifier.evaluate

# Run the latency assertion test (asserts <500ms per ticket)
pytest tests/test_latency.py -v
```

### 5. Read the written answers

`ANSWERS.md` covers Sections 1, 3 (model justification + confusion analysis), and 4 (questions A and B chosen).

---

## Trade-offs at a glance

| Decision | Choice | Why |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` | Strong on MTEB, 384-d, fast on CPU, no API needed |
| Vector store | FAISS `IndexFlatIP` | At ~3 sample docs, exact search wins; switch to IVF/HNSW at 50K docs |
| Retrieval | Hybrid BM25 + dense, RRF fusion | Legal queries mix exact entities ("Vendor X", "₹1 crore") with semantic concepts ("notice period") |
| Generation | `gpt-4o-mini`, temp=0 | Sufficient for grounded extraction; deterministic for eval |
| Classifier | Fine-tuned DistilBERT | ~80ms CPU latency vs. ~1s+ for API; comfortably under 500ms budget |

Detailed reasoning in `DESIGN.md` and `ANSWERS.md`.

---
