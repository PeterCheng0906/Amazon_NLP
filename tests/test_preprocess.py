"""Tests for review preprocessing helpers."""

import pandas as pd

from src.preprocess import clean_text, combine_title_and_text, preprocess_review, preprocess_reviews


def test_clean_text_normalizes_whitespace() -> None:
    """Whitespace should collapse to single spaces."""
    assert clean_text("  Great     useful\n\nproduct\t ") == "Great useful product"


def test_clean_text_strips_html_artifacts() -> None:
    """HTML tags and entities should be cleaned where possible."""
    assert clean_text("Good<br />&#34;value&#34; &amp; useful") == 'Good "value" & useful'


def test_clean_text_handles_none() -> None:
    """Missing text should be converted to an empty string."""
    assert clean_text(None) == ""


def test_preprocess_review_uses_clean_text_pipeline() -> None:
    """The public preprocessing function should return cleaned text."""
    assert preprocess_review("  Late   Delivery ") == "Late Delivery"


def test_combine_title_and_text_with_title() -> None:
    """Combined text should include a cleaned title and body."""
    assert combine_title_and_text("Great item", "Works well for my setup") == (
        "Great item. Works well for my setup"
    )


def test_combine_title_and_text_handles_missing_title() -> None:
    """Combined text should safely use only body text when title is missing."""
    assert combine_title_and_text(None, "Useful product with enough detail") == (
        "Useful product with enough detail"
    )


def test_preprocess_reviews_filters_missing_and_short_rows() -> None:
    """Preprocessing should remove missing and short review bodies."""
    data = pd.DataFrame(
        {
            "rating": [5, 1, 3],
            "title": ["Good", "Missing", "Short"],
            "text": ["Works well for my setup", None, "Too short"],
        }
    )

    cleaned = preprocess_reviews(data)

    assert cleaned.shape[0] == 1
    assert cleaned.loc[0, "combined_text"] == "Good. Works well for my setup"


def test_preprocess_reviews_removes_duplicate_combined_text() -> None:
    """Duplicate combined review text should be removed."""
    data = pd.DataFrame(
        {
            "rating": [5, 5],
            "title": ["Good", "Good"],
            "text": ["Works well for my setup", "Works well for my setup"],
            "ignored": ["x", "y"],
        }
    )

    cleaned = preprocess_reviews(data)

    assert cleaned.shape[0] == 1
    assert "ignored" not in cleaned.columns
