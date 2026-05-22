"""Data loading utilities for Amazon customer review datasets.

The main CLI streams a sample from HuggingFace and saves a raw CSV copy.
Raw files are never overwritten unless the caller explicitly passes
``--force``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd
from datasets import load_dataset

from src.config import RAW_DATA_DIR


DATASET_NAME = "kevykibbz/Amazon_Customer_Review_2023"
DEFAULT_SAMPLE_SIZE = 50_000
DEFAULT_PER_RATING = 10_000
DEFAULT_OUTPUT_PATH = RAW_DATA_DIR / "amazon_reviews_sample.csv"
DEFAULT_BALANCED_OUTPUT_PATH = RAW_DATA_DIR / "amazon_reviews_sample_balanced.csv"
TARGET_RATINGS = {1, 2, 3, 4, 5}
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
    """Configure simple console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_reviews(path: str | Path) -> pd.DataFrame:
    """Load customer reviews from a CSV file into a DataFrame."""
    return pd.read_csv(path)


def validate_review_columns(data: pd.DataFrame, text_column: str = "text") -> None:
    """Validate that the expected review text column exists."""
    if text_column not in data.columns:
        raise ValueError(f"Missing required text column: {text_column}")


def keep_available_columns(row: dict) -> dict:
    """Return only useful review columns that are available in a dataset row."""
    return {column: row.get(column) for column in USEFUL_COLUMNS if column in row}


def normalize_rating(value: object) -> int | None:
    """Normalize a rating value to an integer from 1 through 5 when possible."""
    try:
        rating = int(float(value))
    except (TypeError, ValueError):
        return None
    if rating in TARGET_RATINGS:
        return rating
    return None


def sample_streaming_reviews(sample_size: int = DEFAULT_SAMPLE_SIZE) -> pd.DataFrame:
    """Stream and sample review rows from the HuggingFace dataset."""
    if sample_size <= 0:
        raise ValueError("sample_size must be greater than zero")

    logger.info("Streaming dataset %s", DATASET_NAME)
    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)

    rows = []
    for row in dataset.take(sample_size):
        rows.append(keep_available_columns(row))

    if not rows:
        raise ValueError("No rows were loaded from the dataset stream")

    data = pd.DataFrame(rows)
    logger.info("Sampled %s rows with %s columns", len(data), len(data.columns))
    return data


def sample_balanced_streaming_reviews(per_rating: int = DEFAULT_PER_RATING) -> pd.DataFrame:
    """Stream reviews until each rating bucket has the requested row count."""
    if per_rating <= 0:
        raise ValueError("per_rating must be greater than zero")

    logger.info(
        "Streaming balanced sample from %s with %s rows per rating",
        DATASET_NAME,
        per_rating,
    )
    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)

    rows = []
    counts = {rating: 0 for rating in sorted(TARGET_RATINGS)}
    scanned_rows = 0
    target_total = per_rating * len(TARGET_RATINGS)

    for row in dataset:
        scanned_rows += 1
        rating = normalize_rating(row.get("rating"))
        if rating is None or counts[rating] >= per_rating:
            continue

        kept_row = keep_available_columns(row)
        kept_row["rating"] = rating
        rows.append(kept_row)
        counts[rating] += 1

        accepted_rows = len(rows)
        if accepted_rows % 5_000 == 0:
            logger.info(
                "Accepted %s rows after scanning %s rows. Rating counts: %s",
                accepted_rows,
                scanned_rows,
                counts,
            )

        if all(count >= per_rating for count in counts.values()):
            break

    logger.info("Scanned %s streamed rows", scanned_rows)
    if len(rows) < target_total:
        logger.warning(
            "Balanced target was not fully reached. Accepted %s of %s rows. Rating counts: %s",
            len(rows),
            target_total,
            counts,
        )

    if not rows:
        raise ValueError("No rows were loaded from the dataset stream")

    data = pd.DataFrame(rows)
    logger.info("Sampled %s balanced rows with %s columns", len(data), len(data.columns))
    return data


def save_raw_sample(data: pd.DataFrame, output_path: str | Path, force: bool = False) -> Path:
    """Save a raw sample CSV, protecting existing raw files by default."""
    path = Path(output_path)
    ensure_can_write(path, force=force)

    logger.info("Writing raw sample to %s", path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    logger.info("Saved raw sample to %s", path)
    return path


def ensure_can_write(output_path: str | Path, force: bool = False) -> None:
    """Raise when an output path exists and overwrite was not requested."""
    path = Path(output_path)
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists. Pass --force to overwrite this raw sample."
        )


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the data loader."""
    parser = argparse.ArgumentParser(description="Stream and sample Amazon reviews.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Number of streamed rows to sample.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="CSV path for the sampled raw reviews. Defaults depend on sampling mode.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output CSV if it already exists.",
    )
    parser.add_argument(
        "--balanced-by-rating",
        action="store_true",
        help="Collect an equal number of rows for ratings 1 through 5.",
    )
    parser.add_argument(
        "--per-rating",
        type=int,
        default=DEFAULT_PER_RATING,
        help="Rows to collect per rating when --balanced-by-rating is used.",
    )
    return parser.parse_args(args)


def resolve_output_path(parsed_args: argparse.Namespace) -> Path:
    """Resolve the output path for balanced or non-balanced sampling."""
    if parsed_args.output_path is not None:
        return parsed_args.output_path
    if parsed_args.balanced_by_rating:
        return DEFAULT_BALANCED_OUTPUT_PATH
    return DEFAULT_OUTPUT_PATH


def print_sample_summary(data: pd.DataFrame) -> None:
    """Print final sample metadata expected by CLI users."""
    print(f"Shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    if "rating" in data.columns:
        distribution = data["rating"].value_counts().sort_index()
        print("Rating distribution:")
        for rating, count in distribution.items():
            print(f"{rating}: {count}")


def main(args: Iterable[str] | None = None) -> int:
    """Run the streaming data loader CLI."""
    configure_logging()
    parsed_args = parse_args(args)

    try:
        output_path = resolve_output_path(parsed_args)
        logger.info("Resolved output file: %s", output_path)
        ensure_can_write(output_path, force=parsed_args.force)
        if parsed_args.balanced_by_rating:
            data = sample_balanced_streaming_reviews(per_rating=parsed_args.per_rating)
        else:
            data = sample_streaming_reviews(sample_size=parsed_args.sample_size)
        save_raw_sample(data, output_path=output_path, force=parsed_args.force)
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.exception("Failed to load and save the review sample")
        return 1

    print_sample_summary(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
