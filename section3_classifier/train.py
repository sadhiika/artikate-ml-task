"""
Fine-tune DistilBERT on the 5-class ticket classification task.

Training time: ~10-15 minutes on CPU for the included starter dataset (~120 examples).
                ~30-45 minutes on CPU for the full 1000-example dataset.

Why DistilBERT over BERT-base:
- 40% smaller, 60% faster, 97% of BERT's performance
- ~80ms inference per ticket on CPU vs. ~150ms for BERT-base
- Comfortably under the 500ms per-ticket SLA with 5x margin

Why fine-tune from distilbert-base-uncased rather than a sentence-transformer:
- Classification head benefits from being trained on the actual task labels
- The pre-trained encoder is competitive with anything else in this size class
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "section3_classifier" / "data"
CHECKPOINT_DIR = REPO_ROOT / "section3_classifier" / "checkpoints"

MODEL_NAME = "distilbert-base-uncased"
LABELS = ["billing", "technical_issue", "feature_request", "complaint", "other"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Hyperparameters tuned for CPU training on small-to-medium dataset
NUM_EPOCHS = 4
BATCH_SIZE = 16
LEARNING_RATE = 5e-5
MAX_LENGTH = 128         # ticket texts are short; 128 covers >99% without truncation
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1


def load_data(train_path: Path) -> tuple[Dataset, Dataset]:
    """Load train.csv and split off a small validation set for early stopping."""
    df = pd.read_csv(train_path)
    df = df.dropna(subset=["text", "label"])
    df["label_id"] = df["label"].map(LABEL2ID)
    if df["label_id"].isna().any():
        bad = df[df["label_id"].isna()]["label"].unique()
        raise ValueError(f"Unknown labels in train set: {bad}")

    train_df, val_df = train_test_split(
        df, test_size=0.1, stratify=df["label_id"], random_state=42
    )
    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df[["text", "label_id"]].reset_index(drop=True))
    return train_ds, val_ds


def tokenize_function(examples, tokenizer):
    return tokenizer(
        examples["text"], truncation=True, max_length=MAX_LENGTH, padding=False
    )


def compute_metrics(eval_pred):
    """Accuracy + macro F1 for early stopping signal."""
    from sklearn.metrics import accuracy_score, f1_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main():
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} missing. The repo includes a starter set; "
            f"run `python -m section3_classifier.generate_training_data` to expand."
        )

    print(f"Loading data from {train_path}")
    train_ds, val_ds = load_data(train_path)
    print(f"  train: {len(train_ds)}, val: {len(val_ds)}")

    print(f"Loading tokenizer + model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = train_ds.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"],
    ).rename_column("label_id", "labels")
    val_ds = val_ds.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"],
    ).rename_column("label_id", "labels")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR / "trainer_runs"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=10,
        save_total_limit=1,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\nTraining...\n")
    trainer.train()

    final_dir = CHECKPOINT_DIR / "best"
    print(f"\nSaving best model to {final_dir}")
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    # Persist label mapping for the inference module
    with open(final_dir / "labels.json", "w") as f:
        json.dump({"id2label": ID2LABEL, "label2id": LABEL2ID}, f, indent=2)

    print("\nFinal validation metrics:")
    val_metrics = trainer.evaluate()
    for k, v in val_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    print("\nDone. Run `python -m section3_classifier.evaluate` to score on the held-out test set.")


if __name__ == "__main__":
    main()
