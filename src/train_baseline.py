"""Train TF-IDF + Logistic Regression baseline classifiers."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED


TEXT_COLUMN = "combined_text"
TASK_CONFIG = {
    "sentiment": {
        "label_column": "sentiment_label",
        "train_path": PROCESSED_DATA_DIR / "sentiment_train.csv",
        "val_path": PROCESSED_DATA_DIR / "sentiment_val.csv",
        "test_path": PROCESSED_DATA_DIR / "sentiment_test.csv",
        "model_filename": "baseline_sentiment.joblib",
        "output_prefix": "baseline_sentiment",
    },
    "intent": {
        "label_column": "intent_label",
        "train_path": PROCESSED_DATA_DIR / "intent_train.csv",
        "val_path": PROCESSED_DATA_DIR / "intent_val.csv",
        "test_path": PROCESSED_DATA_DIR / "intent_test.csv",
        "model_filename": "baseline_intent.joblib",
        "output_prefix": "baseline_intent",
    },
}
MAX_FEATURES_GRID = [10_000, 30_000, 50_000]
NGRAM_RANGE_GRID = [(1, 1), (1, 2)]
C_GRID = [0.5, 1.0, 2.0]

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_split(path: str | Path, text_column: str, label_column: str) -> pd.DataFrame:
    """Load and validate one processed split."""
    split_path = Path(path)
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")

    data = pd.read_csv(split_path)
    missing_columns = [column for column in (text_column, label_column) if column not in data.columns]
    if missing_columns:
        raise ValueError(f"{split_path} is missing required columns: {missing_columns}")

    data = data.dropna(subset=[text_column, label_column]).copy()
    data[text_column] = data[text_column].astype(str)
    data[label_column] = data[label_column].astype(str)
    return data


def build_model(max_features: int, ngram_range: tuple[int, int], c_value: float) -> Pipeline:
    """Build a TF-IDF and Logistic Regression sklearn pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    lowercase=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=1_000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def hyperparameter_grid() -> Iterable[dict[str, object]]:
    """Yield baseline hyperparameter combinations."""
    for max_features, ngram_range, c_value in itertools.product(
        MAX_FEATURES_GRID,
        NGRAM_RANGE_GRID,
        C_GRID,
    ):
        yield {
            "max_features": max_features,
            "ngram_range": ngram_range,
            "C": c_value,
        }


def train_baseline_model(
    train_data: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_features: int = 30_000,
    ngram_range: tuple[int, int] = (1, 2),
    c_value: float = 1.0,
) -> Pipeline:
    """Train a TF-IDF + Logistic Regression baseline classifier."""
    model = build_model(max_features=max_features, ngram_range=ngram_range, c_value=c_value)
    model.fit(train_data[text_column], train_data[label_column])
    return model


def tune_on_validation(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    text_column: str,
    label_column: str,
) -> tuple[Pipeline, dict[str, object], float]:
    """Select the best model by validation macro F1."""
    best_model: Pipeline | None = None
    best_params: dict[str, object] | None = None
    best_macro_f1 = -1.0

    for params in hyperparameter_grid():
        logger.info("Training candidate with %s", params)
        model = train_baseline_model(
            train_data,
            text_column=text_column,
            label_column=label_column,
            max_features=int(params["max_features"]),
            ngram_range=params["ngram_range"],
            c_value=float(params["C"]),
        )
        val_predictions = model.predict(val_data[text_column])
        val_macro_f1 = f1_score(val_data[label_column], val_predictions, average="macro", zero_division=0)
        logger.info("Validation macro F1: %.4f", val_macro_f1)

        if val_macro_f1 > best_macro_f1:
            best_model = model
            best_params = params
            best_macro_f1 = val_macro_f1

    if best_model is None or best_params is None:
        raise RuntimeError("No baseline model candidates were trained")

    return best_model, best_params, best_macro_f1


def evaluate_model(
    model: Pipeline,
    test_data: pd.DataFrame,
    text_column: str,
    label_column: str,
) -> tuple[dict[str, float], dict, pd.DataFrame]:
    """Evaluate a selected model once on the test split."""
    labels = sorted(test_data[label_column].unique())
    predictions = model.predict(test_data[text_column])
    metrics = {
        "test_accuracy": accuracy_score(test_data[label_column], predictions),
        "test_macro_f1": f1_score(test_data[label_column], predictions, average="macro", zero_division=0),
        "test_weighted_f1": f1_score(test_data[label_column], predictions, average="weighted", zero_division=0),
        "test_macro_precision": precision_score(
            test_data[label_column],
            predictions,
            average="macro",
            zero_division=0,
        ),
        "test_macro_recall": recall_score(
            test_data[label_column],
            predictions,
            average="macro",
            zero_division=0,
        ),
    }
    report = classification_report(
        test_data[label_column],
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(test_data[label_column], predictions, labels=labels)
    confusion_df = pd.DataFrame(matrix, index=labels, columns=labels)
    confusion_df.index.name = "true_label"
    return metrics, report, confusion_df


def distribution(data: pd.DataFrame, label_column: str) -> dict[str, int]:
    """Return a label distribution as a plain dictionary."""
    return {str(label): int(count) for label, count in data[label_column].value_counts().sort_index().items()}


def json_safe_hyperparameters(params: dict[str, object]) -> dict[str, object]:
    """Convert sklearn params into JSON-safe values."""
    safe_params = dict(params)
    if isinstance(safe_params.get("ngram_range"), tuple):
        safe_params["ngram_range"] = list(safe_params["ngram_range"])
    return safe_params


def save_json(payload: dict, output_path: str | Path) -> Path:
    """Save a JSON payload with stable formatting."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    logger.info("Wrote %s", path)
    return path


def save_task_outputs(
    task: str,
    model: Pipeline,
    metrics_payload: dict,
    report: dict,
    confusion_df: pd.DataFrame,
    models_dir: str | Path,
    outputs_dir: str | Path,
) -> None:
    """Save model and evaluation artifacts for one task."""
    config = TASK_CONFIG[task]
    models_path = Path(models_dir)
    outputs_path = Path(outputs_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    outputs_path.mkdir(parents=True, exist_ok=True)

    model_path = models_path / config["model_filename"]
    joblib.dump(model, model_path)
    logger.info("Wrote %s", model_path)

    output_prefix = config["output_prefix"]
    save_json(metrics_payload, outputs_path / f"{output_prefix}_metrics.json")
    save_json(report, outputs_path / f"{output_prefix}_classification_report.json")
    confusion_df.to_csv(outputs_path / f"{output_prefix}_confusion_matrix.csv")
    logger.info("Wrote %s", outputs_path / f"{output_prefix}_confusion_matrix.csv")


def train_task(task: str, models_dir: str | Path, outputs_dir: str | Path) -> dict:
    """Train, tune, evaluate, and save one baseline task."""
    config = TASK_CONFIG[task]
    label_column = config["label_column"]

    train_data = load_split(config["train_path"], TEXT_COLUMN, label_column)
    val_data = load_split(config["val_path"], TEXT_COLUMN, label_column)
    test_data = load_split(config["test_path"], TEXT_COLUMN, label_column)

    logger.info("Tuning %s classifier using validation macro F1", task)
    best_model, best_params, validation_macro_f1 = tune_on_validation(
        train_data,
        val_data,
        text_column=TEXT_COLUMN,
        label_column=label_column,
    )

    test_metrics, report, confusion_df = evaluate_model(
        best_model,
        test_data,
        text_column=TEXT_COLUMN,
        label_column=label_column,
    )

    metrics_payload = {
        "task": task,
        "model_type": "TfidfVectorizer + LogisticRegression",
        "best_hyperparameters": json_safe_hyperparameters(best_params),
        "validation_macro_f1": validation_macro_f1,
        **test_metrics,
        "train_size": int(len(train_data)),
        "val_size": int(len(val_data)),
        "test_size": int(len(test_data)),
        "label_distribution_train": distribution(train_data, label_column),
        "label_distribution_val": distribution(val_data, label_column),
        "label_distribution_test": distribution(test_data, label_column),
    }

    save_task_outputs(task, best_model, metrics_payload, report, confusion_df, models_dir, outputs_dir)

    print(f"{task} best hyperparameters: {metrics_payload['best_hyperparameters']}")
    print(f"{task} validation_macro_f1: {validation_macro_f1:.4f}")
    print(f"{task} test_accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"{task} test_macro_f1: {test_metrics['test_macro_f1']:.4f}")
    print(f"{task} test_weighted_f1: {test_metrics['test_weighted_f1']:.4f}")
    print(f"{task} test_macro_precision: {test_metrics['test_macro_precision']:.4f}")
    print(f"{task} test_macro_recall: {test_metrics['test_macro_recall']:.4f}")
    return metrics_payload


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse baseline training CLI arguments."""
    parser = argparse.ArgumentParser(description="Train baseline NLP classifiers.")
    parser.add_argument(
        "--task",
        choices=["sentiment", "intent", "all"],
        default="all",
        help="Which classifier to train.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory where trained joblib models are saved.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory where metrics and reports are saved.",
    )
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run baseline training for one or all tasks."""
    configure_logging()
    parsed_args = parse_args(args)
    tasks = ["sentiment", "intent"] if parsed_args.task == "all" else [parsed_args.task]

    try:
        for task in tasks:
            train_task(task, models_dir=parsed_args.models_dir, outputs_dir=parsed_args.outputs_dir)
    except Exception:
        logger.exception("Failed to train baseline model")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
