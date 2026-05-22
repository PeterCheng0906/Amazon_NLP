"""Create processed datasets and train/validation/test splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TEST_SIZE, VALIDATION_SIZE


DEFAULT_INPUT_PATH = INTERIM_DATA_DIR / "amazon_reviews_labeled.csv"
FULL_PROCESSED_FILENAME = "full_processed.csv"
REQUIRED_COLUMNS = ["combined_text", "sentiment_label", "intent_label"]

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_labeled_reviews(input_path: str | Path) -> pd.DataFrame:
    """Load labeled reviews from an interim CSV."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    logger.info("Loading labeled reviews from %s", path)
    return pd.read_csv(path)


def validate_required_columns(data: pd.DataFrame) -> None:
    """Ensure the labeled data has columns required for splitting."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def filter_valid_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Remove rows missing required labels or review text."""
    validate_required_columns(data)
    valid = data.dropna(subset=REQUIRED_COLUMNS).copy()
    valid["combined_text"] = valid["combined_text"].astype(str).str.strip()
    valid = valid[valid["combined_text"].str.len() > 0].copy()
    return valid.reset_index(drop=True)


def save_csv(data: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a DataFrame to CSV, creating parent folders as needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing %s rows to %s", len(data), path)
    data.to_csv(path, index=False)
    return path


def stratify_labels_when_feasible(data: pd.DataFrame, label_column: str) -> pd.Series | None:
    """Return stratification labels when each class has enough examples."""
    counts = data[label_column].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        logger.warning("Skipping stratification for %s because class counts are too small", label_column)
        return None
    return data[label_column]


def split_train_val_test(
    data: pd.DataFrame,
    label_column: str,
    random_state: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
    val_size: float = VALIDATION_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leakage-safe 70/15/15 train, validation, and test splits."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size must be less than 1")

    deduped = data.drop_duplicates(subset=["combined_text"]).reset_index(drop=True)
    stratify = stratify_labels_when_feasible(deduped, label_column)
    train_val, test = train_test_split(
        deduped,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    adjusted_val_size = val_size / (1 - test_size)
    train_val = train_val.reset_index(drop=True)
    stratify_train_val = stratify_labels_when_feasible(train_val, label_column)
    train, val = train_test_split(
        train_val,
        test_size=adjusted_val_size,
        random_state=random_state,
        stratify=stratify_train_val,
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def assert_no_split_leakage(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    task_name: str,
) -> None:
    """Raise if exact combined_text values appear across splits."""
    train_texts = set(train["combined_text"])
    val_texts = set(val["combined_text"])
    test_texts = set(test["combined_text"])

    overlaps = {
        "train_val": train_texts & val_texts,
        "train_test": train_texts & test_texts,
        "val_test": val_texts & test_texts,
    }
    leaking_pairs = {name: values for name, values in overlaps.items() if values}
    if leaking_pairs:
        raise ValueError(f"Duplicate combined_text leakage found in {task_name}: {list(leaking_pairs)}")


def create_sentiment_splits(
    data: pd.DataFrame,
    random_state: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
    val_size: float = VALIDATION_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create sentiment classification splits."""
    sentiment_data = data.dropna(subset=["sentiment_label"]).copy()
    train, val, test = split_train_val_test(
        sentiment_data,
        label_column="sentiment_label",
        random_state=random_state,
        test_size=test_size,
        val_size=val_size,
    )
    assert_no_split_leakage(train, val, test, "sentiment")
    return train, val, test


def create_intent_splits(
    data: pd.DataFrame,
    random_state: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
    val_size: float = VALIDATION_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create intent classification splits, excluding the other label."""
    intent_data = data.dropna(subset=["intent_label"]).copy()
    intent_data = intent_data[intent_data["intent_label"] != "other"].copy()
    train, val, test = split_train_val_test(
        intent_data,
        label_column="intent_label",
        random_state=random_state,
        test_size=test_size,
        val_size=val_size,
    )
    assert_no_split_leakage(train, val, test, "intent")
    return train, val, test


def write_processed_outputs(
    full_data: pd.DataFrame,
    sentiment_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    intent_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    """Write full processed data and task splits to output_dir."""
    output_path = Path(output_dir)
    save_csv(full_data, output_path / FULL_PROCESSED_FILENAME)

    sentiment_train, sentiment_val, sentiment_test = sentiment_splits
    save_csv(sentiment_train, output_path / "sentiment_train.csv")
    save_csv(sentiment_val, output_path / "sentiment_val.csv")
    save_csv(sentiment_test, output_path / "sentiment_test.csv")

    intent_train, intent_val, intent_test = intent_splits
    save_csv(intent_train, output_path / "intent_train.csv")
    save_csv(intent_val, output_path / "intent_val.csv")
    save_csv(intent_test, output_path / "intent_test.csv")


def print_distribution(name: str, data: pd.DataFrame, label_column: str) -> None:
    """Print a split shape and sorted label distribution."""
    print(f"{name} shape: {data.shape}")
    print(f"{name} {label_column} distribution:")
    for label, count in data[label_column].value_counts().sort_index().items():
        print(f"{label}: {count}")


def print_summary(
    full_data: pd.DataFrame,
    sentiment_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    intent_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Print processed dataset shapes and split distributions."""
    print(f"Full dataset shape: {full_data.shape}")

    sentiment_train, sentiment_val, sentiment_test = sentiment_splits
    print("Sentiment split shapes:")
    print(f"train: {sentiment_train.shape}")
    print(f"val: {sentiment_val.shape}")
    print(f"test: {sentiment_test.shape}")
    print_distribution("sentiment_train", sentiment_train, "sentiment_label")
    print_distribution("sentiment_val", sentiment_val, "sentiment_label")
    print_distribution("sentiment_test", sentiment_test, "sentiment_label")

    intent_train, intent_val, intent_test = intent_splits
    print("Intent split shapes:")
    print(f"train: {intent_train.shape}")
    print(f"val: {intent_val.shape}")
    print(f"test: {intent_test.shape}")
    print_distribution("intent_train", intent_train, "intent_label")
    print_distribution("intent_val", intent_val, "intent_label")
    print_distribution("intent_test", intent_test, "intent_label")


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse split-data CLI arguments."""
    parser = argparse.ArgumentParser(description="Create processed NLP train/val/test splits.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Labeled interim CSV input path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory where processed datasets are written.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducible splits.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Fraction of data to reserve for test split.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=VALIDATION_SIZE,
        help="Fraction of data to reserve for validation split.",
    )
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run the processed-data splitting CLI."""
    configure_logging()
    parsed_args = parse_args(args)

    try:
        labeled_data = load_labeled_reviews(parsed_args.input_path)
        full_data = filter_valid_rows(labeled_data)
        sentiment_splits = create_sentiment_splits(
            full_data,
            random_state=parsed_args.random_state,
            test_size=parsed_args.test_size,
            val_size=parsed_args.val_size,
        )
        intent_splits = create_intent_splits(
            full_data,
            random_state=parsed_args.random_state,
            test_size=parsed_args.test_size,
            val_size=parsed_args.val_size,
        )
        write_processed_outputs(full_data, sentiment_splits, intent_splits, parsed_args.output_dir)
    except Exception:
        logger.exception("Failed to create processed splits")
        return 1

    print_summary(full_data, sentiment_splits, intent_splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
