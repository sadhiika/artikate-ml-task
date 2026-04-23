"""
Hybrid retriever: BM25 (lexical) + dense embeddings (semantic),
combined via Reciprocal Rank Fusion.

Why hybrid:
- Legal queries are entity-heavy ("Vendor X", "₹1 crore"). Dense embeddings
  underperform on rare exact strings.
- BM25 alone misses paraphrasing ("notice period" vs "notification window").
- RRF fuses ranked lists without needing to calibrate score scales.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = REPO_ROOT / "section2_rag" / "index"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


@dataclass
class RetrievedChunk:
    chunk_id: int
    document: str
    page: int
    section_header: str
    text: str
    rrf_score: float
    dense_score: float = 0.0       # raw cosine similarity from the dense retriever
    dense_rank: int | None = None
    bm25_rank: int | None = None


def _simple_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9₹$€£.]+", text.lower())


class HybridRetriever:
    """Loads a pre-built index and serves hybrid retrieval queries."""

    def __init__(self, index_dir: Path = INDEX_DIR, embed_model_name: str = EMBED_MODEL_NAME):
        if not index_dir.exists():
            raise FileNotFoundError(
                f"Index not found at {index_dir}. Run `python -m section2_rag.ingest` first."
            )

        # Load FAISS
        self.index = faiss.read_index(str(index_dir / "faiss.index"))

        # Load chunks
        self.chunks: List[dict] = []
        with open(index_dir / "chunks.jsonl") as f:
            for line in f:
                self.chunks.append(json.loads(line))

        # Load BM25
        with open(index_dir / "bm25.pkl", "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]

        # Load embedding model
        self.embed_model = SentenceTransformer(embed_model_name)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        candidate_pool: int = 20,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        """
        Hybrid retrieval with Reciprocal Rank Fusion.

        Args:
            query: user question
            top_k: number of chunks to return after fusion
            candidate_pool: number of candidates pulled from each retriever
                            before fusion. 20 is a reasonable default.
            rrf_k: the RRF dampening constant (Cormack et al., 2009).
                   60 is the canonical value.
        """
        # Dense retrieval
        q_emb = self.embed_model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        dense_scores, dense_indices = self.index.search(q_emb, candidate_pool)
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_indices[0]) if idx >= 0}
        # Map chunk_id -> raw cosine similarity (inner product on normalized vectors)
        dense_sim = {
            int(idx): float(score)
            for idx, score in zip(dense_indices[0], dense_scores[0])
            if idx >= 0
        }

        # BM25 retrieval
        tokenized_query = _simple_tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top = np.argsort(bm25_scores)[::-1][:candidate_pool]
        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_top)}

        # Reciprocal Rank Fusion
        # score(d) = sum over retrievers of 1 / (k + rank_in_retriever(d))
        all_ids = set(dense_ranks) | set(bm25_ranks)
        fused = {}
        for chunk_id in all_ids:
            score = 0.0
            if chunk_id in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[chunk_id])
            if chunk_id in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[chunk_id])
            fused[chunk_id] = score

        # Sort and pick top-k
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for chunk_id, rrf_score in ranked:
            chunk = self.chunks[chunk_id]
            results.append(RetrievedChunk(
                chunk_id=chunk_id,
                document=chunk["document"],
                page=chunk["page"],
                section_header=chunk["section_header"],
                text=chunk["text"],
                rrf_score=rrf_score,
                dense_score=dense_sim.get(chunk_id, 0.0),
                dense_rank=dense_ranks.get(chunk_id),
                bm25_rank=bm25_ranks.get(chunk_id),
            ))
        return results
