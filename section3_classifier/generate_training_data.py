"""
Generates synthetic training data for the 5-class ticket classifier.

The assignment allows LLM-generated training data, but requires:
  - documenting how the data was generated (this file is the documentation)
  - the EVALUATION set must be manually written or verified (see data/test.csv)

This calls the OpenAI API and produces section3_classifier/data/train.csv.

If you don't want to run this (or don't have an API key), the repo ships
with a pre-generated train.csv produced by exactly this script.

DESIGN NOTES
------------
1. Why generate per class, not in one shot?
   Mixing classes in a single prompt biases the model toward producing
   "balanced" examples that are too clean. Per-class prompts let me ask
   for diversity within the class (different tones, lengths, contexts)
   without the model trying to make them mutually exclusive.

2. Why include adversarial examples?
   The hardest tickets to classify are the borderline ones (e.g., a
   complaint that's also a technical issue). I explicitly request these
   in each prompt so the training set contains ambiguity the model has
   to learn to resolve.

3. Why temperature=0.9?
   I want diversity. At temp=0 the model produces near-duplicate examples.
   At temp=0.9 the variation is high enough to give the classifier real
   signal but low enough to stay coherent.
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["billing", "technical_issue", "feature_request", "complaint", "other"]
N_PER_CLASS = 200
BATCH_SIZE = 20  # tickets generated per API call
MODEL = "gpt-4o-mini"

# The prompt is the most important artifact here. Documented in full so a
# reader can audit how the training data came into being.
PROMPT_TEMPLATE = """Generate {n} realistic customer support tickets in the category: {category}.

Definition of "{category}":
{definition}

Diversity requirements:
- Vary tone (frustrated, neutral, polite, urgent, formal, casual)
- Vary length (some 1 sentence, some 3-5 sentences)
- Vary the user persona (consumer, enterprise admin, free-tier user, paying customer)
- Include 3-4 BORDERLINE examples that could plausibly be classified as a different category but are most accurately "{category}". These are the hard cases the model needs to learn.
- Do not include placeholder tokens like [name] or [date]. Use realistic but generic specifics.
- Do not start every example the same way.
- Do not include the category label inside the ticket text.

Return a JSON array of strings. Just the array, no markdown, no commentary.
Example format: ["ticket 1 text", "ticket 2 text", ...]"""

DEFINITIONS = {
    "billing": (
        "Anything to do with money: charges, invoices, refunds, subscriptions, "
        "payment failures, pricing questions, plan changes, currency, tax."
    ),
    "technical_issue": (
        "Something is broken or behaving unexpectedly: errors, crashes, bugs, "
        "features not working, login problems, integration failures, performance issues, "
        "data not appearing correctly."
    ),
    "feature_request": (
        "The user is asking for new functionality, an improvement, an integration "
        "with another tool, a configuration option, or an API endpoint that doesn't exist yet."
    ),
    "complaint": (
        "The user is expressing strong dissatisfaction or frustration about the product, "
        "service, or company, without primarily reporting a bug. Includes negative feedback "
        "about UX, support quality, perceived unfairness, or general experience."
    ),
    "other": (
        "Tickets that don't clearly fit billing, technical_issue, feature_request, or "
        "complaint. Includes: general questions about the product, account info requests, "
        "documentation pointers, partnerships, careers, press, security disclosures."
    ),
}


def generate_class(client: OpenAI, category: str, n_total: int) -> list[str]:
    """Generate n_total examples for one class via batched API calls."""
    examples = []
    while len(examples) < n_total:
        batch_n = min(BATCH_SIZE, n_total - len(examples))
        prompt = PROMPT_TEMPLATE.format(
            n=batch_n, category=category, definition=DEFINITIONS[category]
        )
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0.9,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            # The model sometimes wraps the array in a key; handle both shapes
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                # find the first list value
                tickets = next((v for v in parsed.values() if isinstance(v, list)), [])
            elif isinstance(parsed, list):
                tickets = parsed
            else:
                tickets = []

            for t in tickets:
                if isinstance(t, str) and 5 < len(t) < 800:
                    examples.append(t.strip())

            print(f"  {category}: {len(examples)}/{n_total}")
        except Exception as e:
            print(f"  ! batch failed for {category}: {e}")
            time.sleep(2)
    return examples[:n_total]


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set. Add it to .env.")

    client = OpenAI()
    rows = []
    for cls in CLASSES:
        print(f"Generating {N_PER_CLASS} examples for class: {cls}")
        examples = generate_class(client, cls, N_PER_CLASS)
        for ex in examples:
            rows.append({"text": ex, "label": cls})

    random.Random(42).shuffle(rows)

    out_path = DATA_DIR / "train.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} training examples to {out_path}")


if __name__ == "__main__":
    main()
