"""
Document ingestion: PDF parsing, structural chunking, embedding, and indexing.

Builds an index from PDFs in data/sample_pdfs/ and writes to section2_rag/index/.
"""
from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List

import faiss
import fitz  # PyMuPDF
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = REPO_ROOT / "data" / "sample_pdfs"
INDEX_DIR = REPO_ROOT / "section2_rag" / "index"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Chunking config
MAX_CHUNK_TOKENS = 800           # bge-small handles up to 512 input tokens; we leave headroom
CHUNK_OVERLAP_TOKENS = 100
APPROX_CHARS_PER_TOKEN = 4       # rough heuristic for byte-pair tokenizers on English


@dataclass
class Chunk:
    """A retrievable unit of text with provenance metadata."""
    chunk_id: int
    document: str           # filename
    page: int               # 1-indexed page number
    section_header: str     # nearest detected section header, or ""
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


# Regex patterns for legal document section headers.
# All require the matched line to contain NO lowercase letters in the header
# portion, which reliably distinguishes "3. TERM AND TERMINATION" (a header)
# from "3.1 This Agreement shall commence..." (a body paragraph).
SECTION_HEADER_PATTERNS = [
    # ARTICLE I. NAME or ARTICLE II
    re.compile(r"^\s*(ARTICLE\s+[IVXLC]+\.?(?:\s+[A-Z][A-Z\s,&]+)?)\s*$", re.MULTILINE),
    # SECTION 1. NAME or SECTION 1.2 NAME
    re.compile(r"^\s*(SECTION\s+\d+(?:\.\d+)?\.?(?:\s+[A-Z][A-Z\s,&]+)?)\s*$", re.MULTILINE),
    # 1. DEFINITIONS  (numbered with all-caps title)
    re.compile(r"^\s*(\d+(?:\.\d+){0,2}\.\s+[A-Z][A-Z\s,&]{2,})\s*$", re.MULTILINE),
    # All-caps standalone (e.g., DEFINITIONS, LIMITATION OF LIABILITY)
    re.compile(r"^\s*([A-Z][A-Z\s,&]{4,})\s*$", re.MULTILINE),
]

MAX_HEADER_LEN = 80


def detect_sections(text: str) -> List[tuple[int, str]]:
    """
    Find section header positions in text.
    Returns list of (char_offset, header_text), sorted by offset.
    """
    matches = []
    for pattern in SECTION_HEADER_PATTERNS:
        for m in pattern.finditer(text):
            header = m.group(1).strip()
            # Length sanity check
            if len(header) > MAX_HEADER_LEN:
                continue
            # Reject anything with lowercase letters: real headers in our
            # corpus are all-caps. This is the single most effective filter
            # against PyMuPDF flattening body paragraphs onto one "line".
            if any(c.islower() for c in header):
                continue
            matches.append((m.start(), header))
    # Deduplicate overlapping matches at same position; keep first
    matches.sort(key=lambda x: x[0])
    deduped = []
    last_offset = -1
    for offset, header in matches:
        if offset != last_offset:
            deduped.append((offset, header))
            last_offset = offset
    return deduped


def split_long_text(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """Token-bounded fallback splitter for long sections, with overlap."""
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # Try to break at a sentence boundary near the end
        if end < len(text):
            for break_char in [". ", "\n", " "]:
                idx = text.rfind(break_char, start + max_chars // 2, end)
                if idx != -1:
                    end = idx + len(break_char)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap_chars
    return [c for c in chunks if c.strip()]


def parse_pdf_to_pages(pdf_path: Path) -> List[tuple[int, str]]:
    """Return list of (page_number_1_indexed, page_text)."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        pages.append((i + 1, text))
    doc.close()
    return pages


def chunk_document(pdf_path: Path, start_chunk_id: int) -> List[Chunk]:
    """
    Hierarchical chunking strategy:
    1. Split each page on detected section headers.
    2. If a section is too long, fall back to token-bounded sub-splits with overlap.
    """
    pages = parse_pdf_to_pages(pdf_path)
    chunks: List[Chunk] = []
    chunk_id = start_chunk_id
    max_chars = MAX_CHUNK_TOKENS * APPROX_CHARS_PER_TOKEN
    overlap_chars = CHUNK_OVERLAP_TOKENS * APPROX_CHARS_PER_TOKEN

    for page_num, page_text in pages:
        if not page_text.strip():
            continue

        # Find section boundaries on this page
        sections = detect_sections(page_text)

        if not sections:
            # No detected headers; fallback chunk by length
            for sub in split_long_text(page_text, max_chars, overlap_chars):
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    document=pdf_path.name,
                    page=page_num,
                    section_header="",
                    text=sub,
                ))
                chunk_id += 1
            continue

        # Capture preamble before first detected header on the page.
        # Append FIRST (in correct narrative order), then add sections.
        preamble = page_text[:sections[0][0]].strip()
        if preamble:
            for sub in split_long_text(preamble, max_chars, overlap_chars):
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    document=pdf_path.name,
                    page=page_num,
                    section_header="",
                    text=sub,
                ))
                chunk_id += 1

        # Build (start, end, header) tuples covering the page
        for i, (offset, header) in enumerate(sections):
            section_start = offset
            section_end = sections[i + 1][0] if i + 1 < len(sections) else len(page_text)
            section_text = page_text[section_start:section_end].strip()
            if not section_text:
                continue
            for sub in split_long_text(section_text, max_chars, overlap_chars):
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    document=pdf_path.name,
                    page=page_num,
                    section_header=header,
                    text=sub,
                ))
                chunk_id += 1

    return chunks


def build_index(verbose: bool = True) -> None:
    """Run end-to-end ingestion and persist all artifacts."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDFs found in {PDF_DIR}. Add at least 3 PDFs and re-run."
        )

    if verbose:
        print(f"Found {len(pdf_paths)} PDFs in {PDF_DIR}")

    # 1. Chunk all documents
    all_chunks: List[Chunk] = []
    next_id = 0
    for path in pdf_paths:
        if verbose:
            print(f"  Chunking {path.name}...")
        chunks = chunk_document(path, start_chunk_id=next_id)
        all_chunks.extend(chunks)
        next_id += len(chunks)

    if verbose:
        print(f"Total chunks: {len(all_chunks)}")

    # 2. Embed
    if verbose:
        print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [c.text for c in all_chunks]
    if verbose:
        print("Encoding chunks...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=verbose,
        normalize_embeddings=True,  # critical for inner product = cosine similarity
        convert_to_numpy=True,
    ).astype("float32")

    # 3. Build FAISS index (inner product = cosine on normalized vectors)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))

    # 4. Build BM25 index over the same chunks
    tokenized_corpus = [_simple_tokenize(c.text) for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    # 5. Persist chunks and BM25
    with open(INDEX_DIR / "chunks.jsonl", "w") as f:
        for c in all_chunks:
            f.write(json.dumps(c.to_dict()) + "\n")
    with open(INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized": tokenized_corpus}, f)

    if verbose:
        print(f"Index built. {len(all_chunks)} chunks indexed at {INDEX_DIR}")


def _simple_tokenize(text: str) -> list[str]:
    """Lowercase + alphanumeric tokenization for BM25.
    Keeps numbers and currency symbols which matter for legal queries.
    """
    return re.findall(r"[a-z0-9₹$€£.]+", text.lower())


if __name__ == "__main__":
    build_index()
