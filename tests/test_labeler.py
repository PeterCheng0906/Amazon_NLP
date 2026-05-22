"""Tests for weak review labeling behavior."""

import pytest

from src.labeler import classify_intent, detect_urgency, label_review, sentiment_from_rating


@pytest.mark.parametrize(
    ("rating", "expected"),
    [
        (1, "negative"),
        (2, "negative"),
        (3, "neutral"),
        (4, "positive"),
        (5, "positive"),
    ],
)
def test_sentiment_from_rating(rating: int, expected: str) -> None:
    """Ratings should map to the expected weak sentiment labels."""
    assert sentiment_from_rating(rating) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I want a refund and need to return this.", "refund_return"),
        ("The package never arrived and tracking is missing.", "delivery_issue"),
        ("The product is broken, damaged, and cheaply made.", "product_quality"),
        ("What size is this and is it compatible?", "product_inquiry"),
        ("This was terrible and not worth the money.", "general_complaint"),
        ("I love this excellent product and highly recommend it.", "positive_feedback"),
        ("This review has no matching support keywords.", "other"),
    ],
)
def test_classify_intent_keywords(text: str, expected: str) -> None:
    """Intent keyword rules should map representative messages to intents."""
    assert classify_intent(text) == expected


def test_refund_return_priority_beats_product_quality() -> None:
    """Refund intent should win when refund and product quality terms both appear."""
    assert classify_intent("The item is broken and I want a refund.") == "refund_return"


def test_delivery_issue_priority_beats_general_complaint() -> None:
    """Delivery intent should win when delivery and complaint terms both appear."""
    assert classify_intent("The package arrived late and this is terrible.") == "delivery_issue"


@pytest.mark.parametrize(
    "text",
    [
        "This arrived broken.",
        "The item is damaged.",
        "I need a refund.",
        "This creates a safety issue.",
        "The package never arrived.",
    ],
)
def test_detect_urgency_high_keywords(text: str) -> None:
    """High urgency terms should produce high urgency."""
    assert detect_urgency(text, "neutral", "other") == "high"


def test_detect_urgency_medium_for_negative_sentiment() -> None:
    """Negative sentiment should produce medium urgency without high keywords."""
    assert detect_urgency("I am unhappy with this purchase.", "negative", "other") == "medium"


@pytest.mark.parametrize("intent", ["refund_return", "delivery_issue", "product_quality"])
def test_detect_urgency_medium_for_priority_intents(intent: str) -> None:
    """Support-critical intents should produce medium urgency without high keywords."""
    assert detect_urgency("I need help with this item.", "neutral", intent) == "medium"


def test_detect_urgency_low_otherwise() -> None:
    """Neutral messages with non-critical intent should produce low urgency."""
    assert detect_urgency("Can you answer a product question?", "neutral", "product_inquiry") == "low"


def test_label_review_returns_expected_keys() -> None:
    """The combined labeler should return all required label keys."""
    labels = label_review("Delivery was late and I need help", rating=1)
    assert set(labels) == {"sentiment_label", "intent_label", "urgency_label"}
