"""
Section 3 latency assertion test.

Asserts that the trained classifier:
  1. Returns a valid label (one of 5) for each input
  2. Completes inference in under 500ms per ticket

Run as:
    pytest tests/test_latency.py -v

Why this matters:
The assignment specifies a 500ms-per-ticket SLA on a CPU server. This
test runs against the actual inference path (TicketClassifier.classify),
not a synthetic benchmark, so it catches regressions from real model
size, tokenizer overhead, and PyTorch warmup.
"""
from __future__ import annotations

import time

import pytest


VALID_LABELS = {"billing", "technical_issue", "feature_request", "complaint", "other"}
LATENCY_BUDGET_MS = 500

# 20 raw ticket strings spanning all five classes plus borderline cases.
# Deliberately not the same as the eval set, so this isn't measuring memorisation.
TWENTY_TICKETS = [
    "Charged twice for the same month, please refund the duplicate.",
    "Your billing dashboard shows the wrong currency for my account.",
    "I need an invoice with my company GSTIN added.",
    "Why am I being charged a setup fee that wasn't mentioned at signup?",
    "The export button does nothing on Chrome on Windows 11.",
    "Login fails with 500 error after the latest deployment.",
    "API requests are returning 401 even with a fresh token.",
    "Mobile app crashes immediately on launch since this morning.",
    "Please add a Slack integration for notifications.",
    "Could you support exporting data as Parquet in addition to CSV?",
    "It would be great to have keyboard shortcuts for the most common actions.",
    "Any chance of adding SAML SSO to the Pro plan?",
    "Your support response times have become unacceptable.",
    "Latest UI redesign is significantly worse than the previous version.",
    "I've raised this issue four times and still have no resolution.",
    "Three years a customer and you treat us like we don't matter.",
    "Where can I find your SOC 2 report for our security review?",
    "Do you offer non-profit pricing?",
    "Looking for the API rate-limit documentation.",
    # Borderline: technical issue described emotionally — could be classified as complaint
    "Your app crashes constantly and I am losing hours of work every day.",
]


@pytest.fixture(scope="module")
def classifier():
    """Load the classifier once for the whole test module."""
    from section3_classifier.classify import TicketClassifier
    clf = TicketClassifier()
    # Warmup pass: first inference includes graph compilation and is not
    # representative. This matches how a production server would behave.
    clf.classify("warmup ticket")
    return clf


def test_outputs_are_valid_labels(classifier):
    """Every prediction must be one of the five declared classes."""
    for ticket in TWENTY_TICKETS:
        pred = classifier.classify(ticket)
        assert pred in VALID_LABELS, (
            f"Got invalid label {pred!r} for ticket: {ticket!r}"
        )


def test_per_ticket_latency_under_500ms(classifier):
    """Each individual classification must complete in under 500ms."""
    timings_ms = []
    over_budget = []
    for ticket in TWENTY_TICKETS:
        start = time.perf_counter()
        pred = classifier.classify(ticket)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings_ms.append(elapsed_ms)
        if elapsed_ms >= LATENCY_BUDGET_MS:
            over_budget.append((elapsed_ms, ticket))

    p50 = sorted(timings_ms)[len(timings_ms) // 2]
    p95 = sorted(timings_ms)[int(len(timings_ms) * 0.95)]
    print(
        f"\n  Latency: min={min(timings_ms):.1f}ms  "
        f"p50={p50:.1f}ms  p95={p95:.1f}ms  max={max(timings_ms):.1f}ms"
    )

    assert not over_budget, (
        f"{len(over_budget)} of {len(TWENTY_TICKETS)} tickets exceeded "
        f"the {LATENCY_BUDGET_MS}ms budget. Slowest: "
        f"{max(over_budget)[0]:.1f}ms"
    )
