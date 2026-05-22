"""Weak labeling utilities for sentiment, intent, and urgency."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import INTERIM_DATA_DIR


DEFAULT_CLEANED_INPUT_PATH = INTERIM_DATA_DIR / "amazon_reviews_cleaned.csv"
DEFAULT_LABELED_OUTPUT_PATH = INTERIM_DATA_DIR / "amazon_reviews_labeled.csv"

INTENT_KEYWORDS = {
    "refund_return": [
        "refund",
        "return",
        "returned",
        "returning",
        "replacement",
        "replace",
        "exchange",
        "money back",
        "sent back",
        "refund request",
        "want my money",
    ],
    "delivery_issue": [
        "shipping",
        "delivery",
        "package",
        "arrived late",
        "late delivery",
        "never arrived",
        "lost",
        "missing package",
        "delayed",
        "tracking",
        "delivered to wrong address",
    ],
    "product_quality": [
        "broken",
        "damaged",
        "defective",
        "poor quality",
        "stopped working",
        "fell apart",
        "cracked",
        "scratched",
        "unusable",
        "malfunction",
        "not durable",
        "cheaply made",
    ],
    "product_inquiry": [
        "size",
        "sizing",
        "fit",
        "compatible",
        "compatibility",
        "question",
        "does it work",
        "how to",
        "instruction",
        "instructions",
        "manual",
        "dimensions",
        "measurement",
    ],
    "general_complaint": [
        "disappointed",
        "terrible",
        "awful",
        "horrible",
        "waste",
        "bad",
        "not worth",
        "regret",
        "useless",
        "worst",
        "unhappy",
        "dissatisfied",
    ],
    "positive_feedback": [
        "love",
        "loved",
        "great",
        "excellent",
        "perfect",
        "amazing",
        "awesome",
        "works great",
        "good quality",
        "highly recommend",
        "satisfied",
        "happy",
    ],
}
INTENT_PRIORITY = [
    "refund_return",
    "delivery_issue",
    "product_quality",
    "product_inquiry",
    "general_complaint",
    "positive_feedback",
]
HIGH_URGENCY_TERMS = [
    "refund",
    "money back",
    "broken",
    "damaged",
    "defective",
    "dangerous",
    "safety",
    "unsafe",
    "never arrived",
    "missing package",
    "stopped working",
    "unusable",
]
MEDIUM_URGENCY_INTENTS = {"refund_return", "delivery_issue", "product_quality"}

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def contains_any(text: str, keywords: Iterable[str]) -> bool:
    """Return True when text contains any keyword."""
    normalized = str(text).lower()
    return any(keyword in normalized for keyword in keywords)


def sentiment_from_rating(rating: object) -> str:
    """Create a sentiment label from a numeric rating."""
    try:
        numeric_rating = float(rating)
    except (TypeError, ValueError):
        return "unknown"

    if numeric_rating <= 2:
        return "negative"
    if numeric_rating == 3:
        return "neutral"
    if numeric_rating >= 4:
        return "positive"
    return "unknown"


def classify_intent(text: object) -> str:
    """Assign a weak intent label using prioritized keyword rules."""
    normalized = str(text).lower()
    for intent in INTENT_PRIORITY:
        if contains_any(normalized, INTENT_KEYWORDS[intent]):
            return intent
    return "other"


def detect_urgency(text: object, sentiment_label: str, intent_label: str) -> str:
    """Assign an urgency label from text, sentiment, and intent."""
    if contains_any(str(text), HIGH_URGENCY_TERMS):
        return "high"
    if sentiment_label == "negative" or intent_label in MEDIUM_URGENCY_INTENTS:
        return "medium"
    return "low"


def detect_sentiment(text: object | None = None, rating: object | None = None) -> str:
    """Return sentiment from rating; text is accepted for compatibility."""
    _ = text
    return sentiment_from_rating(rating)


def label_review(text: object, rating: object | None = None) -> dict[str, str]:
    """Return weak labels for a single review."""
    sentiment_label = sentiment_from_rating(rating)
    intent_label = classify_intent(text)
    urgency_label = detect_urgency(text, sentiment_label, intent_label)
    return {
        "sentiment_label": sentiment_label,
        "intent_label": intent_label,
        "urgency_label": urgency_label,
    }


def load_cleaned_reviews(input_path: str | Path) -> pd.DataFrame:
    """Load cleaned review data from an interim CSV."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    logger.info("Loading cleaned reviews from %s", path)
    return pd.read_csv(path)


def add_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment, intent, and urgency labels to cleaned reviews."""
    if "combined_text" not in data.columns:
        raise ValueError("Input data must contain combined_text")

    labeled = data.copy()
    rating_values = (
        labeled["rating"]
        if "rating" in labeled.columns
        else pd.Series([None] * len(labeled), index=labeled.index)
    )
    labeled["sentiment_label"] = rating_values.apply(sentiment_from_rating)
    labeled["intent_label"] = labeled["combined_text"].apply(classify_intent)
    labeled["urgency_label"] = labeled.apply(
        lambda row: detect_urgency(
            row["combined_text"],
            row["sentiment_label"],
            row["intent_label"],
        ),
        axis=1,
    )
    return labeled


def save_labeled_reviews(data: pd.DataFrame, output_path: str | Path) -> Path:
    """Save labeled reviews to the interim data directory."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing labeled reviews to %s", path)
    data.to_csv(path, index=False)
    return path


def print_distribution(name: str, series: pd.Series) -> None:
    """Print a sorted value-count distribution."""
    print(f"{name}:")
    for value, count in series.value_counts(dropna=False).sort_index().items():
        print(f"{value}: {count}")


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse labeler CLI arguments."""
    parser = argparse.ArgumentParser(description="Add weak labels to cleaned Amazon reviews.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_CLEANED_INPUT_PATH,
        help="Cleaned interim CSV input path.",
    )
    parser.add_argument(
        "--labeled-output-path",
        type=Path,
        default=DEFAULT_LABELED_OUTPUT_PATH,
        help="CSV path for labeled interim reviews.",
    )
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run the weak-labeling CLI."""
    configure_logging()
    parsed_args = parse_args(args)

    try:
        cleaned_data = load_cleaned_reviews(parsed_args.input_path)
        labeled_data = add_labels(cleaned_data)
        save_labeled_reviews(labeled_data, parsed_args.labeled_output_path)
    except Exception:
        logger.exception("Failed to label reviews")
        return 1

    print(f"Selected input file: {parsed_args.input_path}")
    print(f"Labeled shape: {labeled_data.shape}")
    if "rating" in labeled_data.columns:
        print_distribution("Rating distribution", labeled_data["rating"])
    print_distribution("Sentiment distribution", labeled_data["sentiment_label"])
    print_distribution("Intent distribution", labeled_data["intent_label"])
    print_distribution("Urgency distribution", labeled_data["urgency_label"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
