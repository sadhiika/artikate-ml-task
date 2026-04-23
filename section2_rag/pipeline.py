"""
Main RAG pipeline. Wraps retrieval + generation + confidence scoring
behind the assignment's required interface:

    result = pipeline.query(question='...')
    # result is a dict with keys: answer, sources, confidence
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from .retriever import HybridRetriever, RetrievedChunk
from .generator import generate, REFUSAL_TEXT


load_dotenv()


# Refusal threshold on top-1 DENSE cosine similarity.
#
# Why not RRF score: RRF scores are bounded near 1/(k+0) + 1/(k+0) = ~0.033
# for k=60 whenever both retrievers return the chunk, so they cluster tightly
# and do not distinguish on-topic from off-topic queries. Observed on the eval
# set: on-topic and off-topic queries both score ~0.032-0.033.
#
# Dense cosine similarity (inner product on normalized bge-small embeddings)
# has a much wider dynamic range. Calibrated on the 3-PDF sample corpus:
#   on-topic queries:    top-1 cosine ~ 0.55 - 0.80
#   off-topic queries:   top-1 cosine ~ 0.25 - 0.45
# Threshold at 0.50 separates these cleanly on the eval set. Tune upward for
# stricter refusal, downward for more permissive answering.
REFUSAL_DENSE_THRESHOLD = 0.60


class RAGPipeline:
    """Public interface for the legal-doc RAG system."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm_model: str = "gpt-4o-mini",
        top_k: int = 3,
        refusal_dense_threshold: float = REFUSAL_DENSE_THRESHOLD,
    ):
        self.retriever = retriever or HybridRetriever()
        self.llm_model = llm_model
        self.top_k = top_k
        self.refusal_dense_threshold = refusal_dense_threshold
        self._llm_client = OpenAI() if os.getenv("OPENAI_API_KEY") else None

    def query(self, question: str) -> dict[str, Any]:
        """
        Required interface from the assignment.

        Returns:
            {
                'answer': str,
                'sources': [{'document': str, 'page': int, 'chunk': str}, ...],
                'confidence': float in [0, 1]
            }
        """
        chunks = self.retriever.retrieve(question, top_k=self.top_k)

        # Layer 1: refusal based on dense cosine similarity of the best match
        # across the retrieved set. Dense score is a better "is this relevant"
        # signal than the bounded RRF fusion score.
        best_dense = max((c.dense_score for c in chunks), default=0.0) if chunks else 0.0
        if not chunks or best_dense < self.refusal_dense_threshold:
            return {
                "answer": (
                    f"{REFUSAL_TEXT} The most relevant content I found does not "
                    f"appear to address your question."
                ),
                "sources": [self._chunk_to_source(c) for c in chunks[:self.top_k]],
                "confidence": 1.0,  # confident refusal
            }

        # Layers 2 + 3: grounded prompt + post-generation citation check
        if self._llm_client is None:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Add it to .env or export it."
            )
        gen = generate(question, chunks, model=self.llm_model, client=self._llm_client)

        confidence = self._compute_confidence(
            best_dense=best_dense,
            n_cited=len(gen.cited_pairs),
            n_valid=len(gen.valid_citations),
            is_refusal=gen.is_refusal,
        )

        return {
            "answer": gen.answer,
            "sources": [self._chunk_to_source(c) for c in chunks],
            "confidence": confidence,
        }

    @staticmethod
    def _chunk_to_source(c: RetrievedChunk) -> dict:
        return {"document": c.document, "page": c.page, "chunk": c.text}

    @staticmethod
    def _compute_confidence(
        best_dense: float,
        n_cited: int,
        n_valid: int,
        is_refusal: bool,
    ) -> float:
        """
        Confidence in [0, 1] combining:
          - best dense cosine similarity in the retrieved set (wide dynamic range)
          - fraction of valid citations (catches hallucinated citations)
          - refusals are 'confidently uncertain' = 1.0
        """
        if is_refusal:
            return 1.0

        # Map dense cosine to [0, 1]. On this corpus, 0.50 is borderline
        # and 0.80+ is a strong semantic match.
        retrieval_conf = max(0.0, min(1.0, (best_dense - 0.30) / 0.50))

        if n_cited == 0:
            citation_conf = 0.3
        else:
            citation_conf = n_valid / n_cited

        # Citation validity is the stronger signal for factual correctness
        return round(0.4 * retrieval_conf + 0.6 * citation_conf, 3)


def _interactive():
    pipeline = RAGPipeline()
    print("Legal RAG Pipeline. Type a question, or 'quit' to exit.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        result = pipeline.query(q)
        print(f"\nAnswer: {result['answer']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Sources ({len(result['sources'])}):")
        for s in result["sources"]:
            preview = s["chunk"][:120].replace("\n", " ")
            print(f"  - {s['document']} p.{s['page']}: {preview}...")
        print()


if __name__ == "__main__":
    _interactive()
