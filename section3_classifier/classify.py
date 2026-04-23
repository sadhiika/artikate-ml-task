"""
Inference for the fine-tuned ticket classifier.

Provides:
    classify(text: str) -> str            # returns label
    classify_batch(texts: list[str]) -> list[str]
    TicketClassifier                      # explicit class for repeated calls

The TicketClassifier loads the model once at construction time. Repeated
single-ticket calls reuse the same model and tokenizer, avoiding per-call
load overhead. This is what the latency test measures.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "section3_classifier" / "checkpoints" / "best"

VALID_LABELS = {"billing", "technical_issue", "feature_request", "complaint", "other"}


class TicketClassifier:
    """Loaded once, called many times."""

    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        if not model_dir.exists():
            raise FileNotFoundError(
                f"No trained model at {model_dir}. "
                f"Run `python -m section3_classifier.train` first."
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.to(self.device)
        self.model.eval()

        with open(model_dir / "labels.json") as f:
            mapping = json.load(f)
        # JSON dumps integer keys as strings; convert back
        self.id2label = {int(k): v for k, v in mapping["id2label"].items()}

    @torch.inference_mode()
    def classify(self, text: str) -> str:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128
        ).to(self.device)
        logits = self.model(**inputs).logits
        pred_id = int(torch.argmax(logits, dim=-1).item())
        return self.id2label[pred_id]

    @torch.inference_mode()
    def classify_batch(self, texts: list[str]) -> list[str]:
        inputs = self.tokenizer(
            texts, return_tensors="pt", truncation=True, max_length=128, padding=True
        ).to(self.device)
        logits = self.model(**inputs).logits
        pred_ids = torch.argmax(logits, dim=-1).tolist()
        return [self.id2label[i] for i in pred_ids]


@lru_cache(maxsize=1)
def _default_classifier() -> TicketClassifier:
    return TicketClassifier()


def classify(text: str) -> str:
    """Module-level convenience function. Loads model on first call only."""
    return _default_classifier().classify(text)


def classify_batch(texts: list[str]) -> list[str]:
    return _default_classifier().classify_batch(texts)
