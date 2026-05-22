"""Preprocessing utilities for Amazon customer review data."""

from __future__ import annotations

import argparse
import html
import logging
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import INTERIM_DATA_DIR, RAW_DATA_DIR


BALANCED_RAW_PATH = RAW_DATA_DIR / "amazon_reviews_sample_balanced.csv"
DEFAULT_RAW_PATH = RAW_DATA_DIR / "amazon_reviews_sample.csv"
DEFAULT_CLEANED_OUTPUT_PATH = INTERIM_DATA_DIR / "amazon_reviews_cleaned.csv"
USEFUL_COLUMNS = [
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "timestamp",
    "helpful_vote",
    "verified_purchase",
]

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def resolve_default_input_path() -> Path:
    """Return the preferred raw input path, favoring the balanced sample."""
    if BALANCED_RAW_PATH.exists():
        return BALANCED_RAW_PATH
    return DEFAULT_RAW_PATH


def load_raw_reviews(input_path: str | Path) -> pd.DataFrame:
    """Load a raw review CSV without modifying files in data/raw."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    logger.info("Loading raw reviews from %s", path)
    return pd.read_csv(path)


def keep_useful_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Keep useful review columns that are present in the input data."""
    columns = [column for column in USEFUL_COLUMNS if column in data.columns]
    if "text" not in columns:
        raise ValueError("Input data must contain a text column")
    return data.loc[:, columns].copy()


def clean_text(text: object) -> str:
    """Strip HTML artifacts and normalize whitespace in text."""
    if pd.isna(text):
        return ""
    cleaned = html.unescape(str(text))
    cleaned = re.sub(r"<br\s*/?>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def preprocess_review(text: object) -> str:
    """Apply the project text-cleaning pipeline to one review."""
    return clean_text(text)


def combine_title_and_text(title: object, text: object) -> str:
    """Create combined review text from an optional title and review body."""
    clean_title = clean_text(title)
    clean_body = clean_text(text)
    if clean_title:
        return f"{clean_title.rstrip('.')}. {clean_body}".strip()
    return clean_body


def preprocess_reviews(data: pd.DataFrame) -> pd.DataFrame:
    """Clean raw reviews and create a deduplicated combined_text column."""
    cleaned = keep_useful_columns(data)
    cleaned["text"] = cleaned["text"].apply(clean_text)

    if "title" in cleaned.columns:
        cleaned["title"] = cleaned["title"].apply(clean_text)
    else:
        cleaned["title"] = ""

    cleaned = cleaned[cleaned["text"].str.len() > 0].copy()
    cleaned = cleaned[cleaned["text"].str.len() >= 20].copy()
    cleaned["combined_text"] = cleaned.apply(
        lambda row: combine_title_and_text(row.get("title"), row.get("text")),
        axis=1,
    )
    cleaned = cleaned.drop_duplicates(subset=["combined_text"]).reset_index(drop=True)
    return cleaned


def save_cleaned_reviews(data: pd.DataFrame, output_path: str | Path) -> Path:
    """Save cleaned reviews to the interim data directory."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing cleaned reviews to %s", path)
    data.to_csv(path, index=False)
    return path


def print_distribution(name: str, series: pd.Series) -> None:
    """Print a sorted value-count distribution."""
    print(f"{name}:")
    for value, count in series.value_counts(dropna=False).sort_index().items():
        print(f"{value}: {count}")


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse preprocessing CLI arguments."""
    parser = argparse.ArgumentParser(description="Clean raw Amazon review data.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Raw CSV input path. Defaults to balanced raw sample when available.",
    )
    parser.add_argument(
        "--cleaned-output-path",
        type=Path,
        default=DEFAULT_CLEANED_OUTPUT_PATH,
        help="CSV path for cleaned interim reviews.",
    )
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run the preprocessing CLI."""
    configure_logging()
    parsed_args = parse_args(args)
    input_path = parsed_args.input_path or resolve_default_input_path()

    try:
        raw_data = load_raw_reviews(input_path)
        cleaned_data = preprocess_reviews(raw_data)
        save_cleaned_reviews(cleaned_data, parsed_args.cleaned_output_path)
    except Exception:
        logger.exception("Failed to preprocess reviews")
        return 1

    print(f"Selected input file: {input_path}")
    print(f"Cleaned shape: {cleaned_data.shape}")
    if "rating" in cleaned_data.columns:
        print_distribution("Rating distribution", cleaned_data["rating"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
