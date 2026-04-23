"""
Section 3 evaluation: accuracy, per-class F1, confusion matrix on the
manually-verified test set (data/test.csv).

"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .classify import TicketClassifier


REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = REPO_ROOT / "section3_classifier" / "data" / "test.csv"
LABELS = ["billing", "technical_issue", "feature_request", "complaint", "other"]


def _format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    """Pretty-print a confusion matrix with row/column headers."""
    col_w = max(max(len(l) for l in labels), 6) + 2
    lines = []
    header = " " * (col_w + 1) + "".join(f"{l[:col_w-1]:>{col_w}}" for l in labels)
    lines.append(header)
    lines.append(" " * (col_w + 1) + "-" * (col_w * len(labels)))
    for i, label in enumerate(labels):
        row = f"{label:>{col_w}} |" + "".join(f"{cm[i][j]:>{col_w}d}" for j in range(len(labels)))
        lines.append(row)
    lines.append("")
    lines.append("(rows = true label, columns = predicted label)")
    return "\n".join(lines)


def _top_confusion_pairs(cm: np.ndarray, labels: list[str], top_n: int = 3) -> list[tuple[str, str, int]]:
    """Return the top N most-confused (true, predicted) pairs (off-diagonal)."""
    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i][j] > 0:
                pairs.append((labels[i], labels[j], int(cm[i][j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_n]


def evaluate():
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test set missing at {TEST_PATH}")

    df = pd.read_csv(TEST_PATH)
    df = df.dropna(subset=["text", "label"])
    print(f"Loaded {len(df)} test examples")

    print("Loading classifier...")
    classifier = TicketClassifier()

    # Batch predict for speed; sklearn metrics consume aligned lists
    print("Predicting...")
    preds = classifier.classify_batch(df["text"].tolist())
    truth = df["label"].tolist()

    acc = accuracy_score(truth, preds)
    f1_macro = f1_score(truth, preds, labels=LABELS, average="macro")
    f1_weighted = f1_score(truth, preds, labels=LABELS, average="weighted")

    print(f"\n{'='*70}")
    print(f"  Section 3 Evaluation — {len(df)} held-out test examples")
    print(f"{'='*70}")
    print(f"\nOverall accuracy: {acc:.4f}")
    print(f"Macro F1:         {f1_macro:.4f}")
    print(f"Weighted F1:      {f1_weighted:.4f}")

    print("\nPer-class report:")
    print(classification_report(truth, preds, labels=LABELS, digits=3))

    cm = confusion_matrix(truth, preds, labels=LABELS)
    print("Confusion matrix:")
    print(_format_confusion_matrix(cm, LABELS))

    print("\nTop confusion pairs:")
    for true_label, pred_label, count in _top_confusion_pairs(cm, LABELS, top_n=5):
        print(f"  {true_label:>16} -> {pred_label:<16}  {count} cases")

    # Surface the misclassified examples for the most-confused pair
    pairs = _top_confusion_pairs(cm, LABELS, top_n=1)
    if pairs:
        true_label, pred_label, _ = pairs[0]
        print(f"\nExamples where true='{true_label}' but predicted='{pred_label}':")
        wrong = [
            (t, p, txt)
            for t, p, txt in zip(truth, preds, df["text"].tolist())
            if t == true_label and p == pred_label
        ]
        for _, _, txt in wrong[:5]:
            print(f"  - {txt[:120]}")

    print(f"\n{'='*70}\n")

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    evaluate()
