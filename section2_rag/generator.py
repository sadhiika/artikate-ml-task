"""
Generator: builds the grounded prompt, calls the LLM, parses citations,
and verifies them against the retrieved chunks.

Hallucination mitigation strategies applied here:
1. Strict system prompt with explicit refusal pattern
2. temperature=0 for deterministic, conservative generation
3. Post-generation citation verification against the retrieved set
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List

from openai import OpenAI

from .retriever import RetrievedChunk


REFUSAL_TEXT = "I cannot answer this from the provided documents."

SYSTEM_PROMPT = f"""You are answering questions about legal documents. Answer ONLY using the provided context. If the answer is not in the context, respond exactly with this sentence and nothing else:

"{REFUSAL_TEXT}"

When you do answer:
- Cite every factual claim using the notation [document_name:page_number].
- Quote specific numbers, dates, and named entities directly from the context.
- Do not make up citations. If you cannot cite a claim from the context, do not include the claim.
- Be concise. Two to four sentences is usually sufficient.
"""


def build_user_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    context_blocks = []
    for c in chunks:
        header = f"[{c.document}:{c.page}]"
        if c.section_header:
            header += f" — {c.section_header}"
        context_blocks.append(f"{header}\n{c.text}")
    context_text = "\n\n---\n\n".join(context_blocks)

    return f"""Context:
{context_text}

Question: {question}

Answer using only the context above. Cite sources as [document_name:page_number]."""


@dataclass
class GenerationResult:
    answer: str
    cited_pairs: list[tuple[str, int]]   # parsed [doc:page] citations
    valid_citations: list[tuple[str, int]]
    invalid_citations: list[tuple[str, int]]
    is_refusal: bool


CITATION_PATTERN = re.compile(r"\[([^\[\]:]+\.pdf):(\d+)\]")


def parse_citations(answer: str) -> list[tuple[str, int]]:
    """Extract [doc.pdf:page] citations from the answer."""
    return [(m.group(1).strip(), int(m.group(2))) for m in CITATION_PATTERN.finditer(answer)]


def verify_citations(
    cited_pairs: list[tuple[str, int]],
    retrieved_chunks: List[RetrievedChunk],
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Split cited pairs into (valid, invalid) based on the retrieved set."""
    retrieved_pairs = {(c.document, c.page) for c in retrieved_chunks}
    valid, invalid = [], []
    for pair in cited_pairs:
        if pair in retrieved_pairs:
            valid.append(pair)
        else:
            invalid.append(pair)
    return valid, invalid


def generate(
    question: str,
    chunks: List[RetrievedChunk],
    model: str = "gpt-4o-mini",
    client: OpenAI | None = None,
) -> GenerationResult:
    if client is None:
        client = OpenAI()  # picks up OPENAI_API_KEY from env

    user_prompt = build_user_prompt(question, chunks)

    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = response.choices[0].message.content.strip()

    is_refusal = REFUSAL_TEXT in answer
    cited_pairs = parse_citations(answer)
    valid, invalid = verify_citations(cited_pairs, chunks)

    return GenerationResult(
        answer=answer,
        cited_pairs=cited_pairs,
        valid_citations=valid,
        invalid_citations=invalid,
        is_refusal=is_refusal,
    )
