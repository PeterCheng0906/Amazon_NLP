"""Tests for processed split creation."""

import pandas as pd

from src.split_data import (
    assert_no_split_leakage,
    create_intent_splits,
    filter_valid_rows,
)


def make_labeled_data() -> pd.DataFrame:
    """Create a small controlled labeled dataset with enough rows to split."""
    rows = []
    labels = ["refund_return", "delivery_issue", "product_quality", "other"]
    for label in labels:
        for idx in range(8):
            rows.append(
                {
                    "combined_text": f"{label} review text {idx}",
                    "sentiment_label": "negative" if label != "other" else "neutral",
                    "intent_label": label,
                    "urgency_label": "medium",
                }
            )
    rows.append(
        {
            "combined_text": "refund_return review text 0",
            "sentiment_label": "negative",
            "intent_label": "refund_return",
            "urgency_label": "medium",
        }
    )
    return pd.DataFrame(rows)


def test_filter_valid_rows_preserves_other_for_full_processed_data() -> None:
    """The general processed dataset should preserve the other intent."""
    full_data = filter_valid_rows(make_labeled_data())

    assert "other" in set(full_data["intent_label"])


def test_create_intent_splits_excludes_other() -> None:
    """Intent classifier splits should exclude the other label."""
    full_data = filter_valid_rows(make_labeled_data())

    train, val, test = create_intent_splits(full_data, random_state=42, test_size=0.25, val_size=0.25)

    split_labels = set(train["intent_label"]) | set(val["intent_label"]) | set(test["intent_label"])
    assert "other" not in split_labels


def test_create_intent_splits_have_no_duplicate_text_leakage() -> None:
    """Duplicate review text should not leak across train, validation, and test."""
    full_data = filter_valid_rows(make_labeled_data())

    train, val, test = create_intent_splits(full_data, random_state=42, test_size=0.25, val_size=0.25)

    assert_no_split_leakage(train, val, test, "intent")
    assert set(train["combined_text"]).isdisjoint(val["combined_text"])
    assert set(train["combined_text"]).isdisjoint(test["combined_text"])
    assert set(val["combined_text"]).isdisjoint(test["combined_text"])
