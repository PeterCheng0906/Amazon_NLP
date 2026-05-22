"""Fine-tune DistilBERT classifiers for sentiment and intent tasks."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    set_seed,
)

from src.config import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED


TEXT_COLUMN = "combined_text"
PRETRAINED_MODEL_NAME = "distilbert-base-uncased"
TASK_CONFIG = {
    "sentiment": {
        "label_column": "sentiment_label",
        "train_path": PROCESSED_DATA_DIR / "sentiment_train.csv",
        "val_path": PROCESSED_DATA_DIR / "sentiment_val.csv",
        "test_path": PROCESSED_DATA_DIR / "sentiment_test.csv",
        "model_dir": "bert_sentiment",
        "output_prefix": "bert_sentiment",
        "baseline_metrics_path": OUTPUTS_DIR / "baseline_sentiment_metrics.json",
    },
    "intent": {
        "label_column": "intent_label",
        "train_path": PROCESSED_DATA_DIR / "intent_train.csv",
        "val_path": PROCESSED_DATA_DIR / "intent_val.csv",
        "test_path": PROCESSED_DATA_DIR / "intent_test.csv",
        "model_dir": "bert_intent",
        "output_prefix": "bert_intent",
        "baseline_metrics_path": OUTPUTS_DIR / "baseline_intent_metrics.json",
    },
}

logger = logging.getLogger(__name__)


class ReviewDataset(Dataset):
    """Torch dataset wrapping tokenized review text and integer labels."""

    def __init__(self, encodings: dict[str, list[int]], labels: list[int]) -> None:
        """Store tokenizer outputs and labels."""
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one encoded example in Trainer-compatible format."""
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def parse_learning_rates(value: str) -> list[float]:
    """Parse a comma-separated list of learning rates."""
    learning_rates = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        learning_rates.append(float(item))
    if not learning_rates:
        raise ValueError("At least one learning rate must be provided")
    return learning_rates


def detect_device() -> str:
    """Return the best available torch device name."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def warn_if_cpu(device: str, max_train_samples: int | None) -> None:
    """Warn users when training will run on CPU."""
    if device != "cpu":
        return
    logger.warning("No GPU/MPS accelerator detected; training will run on CPU.")
    if max_train_samples is None:
        logger.warning("For CPU runs, consider using --max-train-samples to avoid long training times.")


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
    return data.reset_index(drop=True)


def apply_sample_cap(
    data: pd.DataFrame,
    max_samples: int | None,
    random_state: int,
    split_name: str,
    label_column: str,
) -> pd.DataFrame:
    """Apply an optional sample cap without accidentally using the full split."""
    if max_samples is None:
        logger.info("Using full %s split with %s rows", split_name, len(data))
        return data
    if max_samples <= 0:
        raise ValueError(f"{split_name} max samples must be greater than zero")

    capped_size = min(max_samples, len(data))
    logger.info("Using %s of %s rows for %s split", capped_size, len(data), split_name)
    label_count = data[label_column].nunique()
    if capped_size < label_count:
        logger.warning(
            "%s sample cap %s is smaller than the %s labels present; some labels may be omitted.",
            split_name,
            capped_size,
            label_count,
        )
        return data.sample(n=capped_size, random_state=random_state).reset_index(drop=True)

    guaranteed = (
        data.groupby(label_column, group_keys=False)
        .sample(n=1, random_state=random_state)
        .reset_index(drop=False)
    )
    remaining_count = capped_size - len(guaranteed)
    if remaining_count <= 0:
        return guaranteed.drop(columns=["index"]).sample(frac=1, random_state=random_state).reset_index(drop=True)

    remaining_pool = data.drop(index=guaranteed["index"])
    sampled_remaining = remaining_pool.sample(n=remaining_count, random_state=random_state)
    capped = pd.concat([guaranteed.drop(columns=["index"]), sampled_remaining], ignore_index=True)
    return capped.sample(frac=1, random_state=random_state).reset_index(drop=True)


def build_label_mappings(labels: Iterable[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Build deterministic label-to-id and id-to-label mappings."""
    label_names = sorted(set(labels))
    label2id = {label: idx for idx, label in enumerate(label_names)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def encode_labels(data: pd.DataFrame, label_column: str, label2id: dict[str, int]) -> list[int]:
    """Encode string labels into integer class ids."""
    return [label2id[label] for label in data[label_column]]


def tokenize_dataset(
    data: pd.DataFrame,
    tokenizer,
    label_column: str,
    label2id: dict[str, int],
    max_length: int,
) -> ReviewDataset:
    """Tokenize review text and return a torch Dataset."""
    encodings = tokenizer(
        data[TEXT_COLUMN].tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    labels = encode_labels(data, label_column, label2id)
    return ReviewDataset(encodings, labels)


def compute_metrics_factory(id2label: dict[int, str]):
    """Build a Trainer compute_metrics function."""

    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = logits.argmax(axis=-1)
        label_names = [id2label[int(label)] for label in labels]
        prediction_names = [id2label[int(prediction)] for prediction in predictions]
        return {
            "accuracy": accuracy_score(label_names, prediction_names),
            "macro_f1": f1_score(label_names, prediction_names, average="macro", zero_division=0),
            "weighted_f1": f1_score(label_names, prediction_names, average="weighted", zero_division=0),
            "macro_precision": precision_score(label_names, prediction_names, average="macro", zero_division=0),
            "macro_recall": recall_score(label_names, prediction_names, average="macro", zero_division=0),
        }

    return compute_metrics


def build_model(num_labels: int, label2id: dict[str, int], id2label: dict[int, str]):
    """Load a DistilBERT classifier with task label mappings."""
    return AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_NAME,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
    )


def move_batch_to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    """Move a batch of tensors to the selected torch device."""
    return {key: value.to(device) for key, value in batch.items()}


def evaluate_dataset(
    model,
    dataloader: DataLoader,
    id2label: dict[int, str],
    device: str,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Evaluate a model on a dataloader and return metrics plus labels."""
    model.eval()
    all_predictions: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            labels = batch.pop("labels")
            outputs = model(**batch)
            predictions = outputs.logits.argmax(dim=-1)
            all_predictions.extend(predictions.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    true_labels = [id2label[int(label)] for label in all_labels]
    prediction_labels = [id2label[int(prediction)] for prediction in all_predictions]
    metrics = {
        "accuracy": accuracy_score(true_labels, prediction_labels),
        "macro_f1": f1_score(true_labels, prediction_labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(true_labels, prediction_labels, average="weighted", zero_division=0),
        "macro_precision": precision_score(true_labels, prediction_labels, average="macro", zero_division=0),
        "macro_recall": recall_score(true_labels, prediction_labels, average="macro", zero_division=0),
    }
    return metrics, true_labels, prediction_labels


def train_one_learning_rate(
    learning_rate: float,
    tokenizer,
    train_dataset: ReviewDataset,
    val_dataset: ReviewDataset,
    label2id: dict[str, int],
    id2label: dict[int, str],
    args: argparse.Namespace,
    tmp_dir: Path,
    device: str,
) -> tuple[float, Path]:
    """Train one learning-rate candidate and return validation macro F1 plus path."""
    model = build_model(len(label2id), label2id, id2label)
    model.to(device)
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    logger.info("Training %s with learning_rate=%s", args.task, learning_rate)
    best_validation_macro_f1 = -1.0
    epochs_without_improvement = 0
    selected_dir = tmp_dir / f"selected_lr_{learning_rate:g}"

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())

        validation_metrics, _, _ = evaluate_dataset(model, val_loader, id2label, device)
        validation_macro_f1 = float(validation_metrics["macro_f1"])
        avg_loss = total_loss / max(len(train_loader), 1)
        logger.info(
            "learning_rate=%s epoch=%s train_loss=%.4f validation_macro_f1=%.4f",
            learning_rate,
            epoch + 1,
            avg_loss,
            validation_macro_f1,
        )

        if validation_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = validation_macro_f1
            epochs_without_improvement = 0
            model.save_pretrained(selected_dir)
            tokenizer.save_pretrained(selected_dir)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 1:
                logger.info("Early stopping learning_rate=%s after epoch %s", learning_rate, epoch + 1)
                break

    logger.info("Validation macro F1 for learning_rate=%s: %.4f", learning_rate, best_validation_macro_f1)
    return best_validation_macro_f1, selected_dir


def evaluate_on_test(
    model,
    tokenizer,
    test_data: pd.DataFrame,
    test_dataset: ReviewDataset,
    label_column: str,
    id2label: dict[int, str],
    batch_size: int,
    device: str,
) -> tuple[dict[str, float], dict, pd.DataFrame]:
    """Evaluate the selected model once on the test split."""
    _ = tokenizer, test_data, label_column
    model.to(device)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    eval_metrics, true_labels, prediction_labels = evaluate_dataset(model, test_loader, id2label, device)
    labels = [id2label[index] for index in sorted(id2label)]

    metrics = {
        "test_accuracy": eval_metrics["accuracy"],
        "test_macro_f1": eval_metrics["macro_f1"],
        "test_weighted_f1": eval_metrics["weighted_f1"],
        "test_macro_precision": eval_metrics["macro_precision"],
        "test_macro_recall": eval_metrics["macro_recall"],
    }
    report = classification_report(
        true_labels,
        prediction_labels,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, prediction_labels, labels=labels)
    confusion_df = pd.DataFrame(matrix, index=labels, columns=labels)
    confusion_df.index.name = "true_label"
    return metrics, report, confusion_df


def distribution(data: pd.DataFrame, label_column: str) -> dict[str, int]:
    """Return a label distribution as a plain dictionary."""
    return {str(label): int(count) for label, count in data[label_column].value_counts().sort_index().items()}


def load_baseline_macro_f1(task: str, outputs_dir: str | Path) -> float | None:
    """Load baseline macro F1 from metrics JSON when available."""
    baseline_path = Path(outputs_dir) / f"baseline_{task}_metrics.json"
    if not baseline_path.exists():
        return None
    with baseline_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    value = payload.get("test_macro_f1")
    return float(value) if value is not None else None


def save_json(payload: dict, output_path: str | Path) -> Path:
    """Save JSON with stable formatting."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    logger.info("Wrote %s", path)
    return path


def save_label_mapping(model_dir: Path, label2id: dict[str, int], id2label: dict[int, str]) -> None:
    """Save label mappings beside the HuggingFace model artifacts."""
    mapping = {
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
    }
    save_json(mapping, model_dir / "label_mapping.json")


def train_bert_model(
    train_data: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_length: int = 256,
    learning_rate: float = 2e-5,
    epochs: int = 2,
    batch_size: int = 16,
    seed: int = RANDOM_SEED,
):
    """Fine-tune one DistilBERT classifier with a single learning rate."""
    set_seed(seed)
    label2id, id2label = build_label_mappings(train_data[label_column])
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)
    train_dataset = tokenize_dataset(train_data, tokenizer, label_column, label2id, max_length)
    with tempfile.TemporaryDirectory(prefix="bert_single_train_"):
        _ = text_column
        model = build_model(len(label2id), label2id, id2label)
        device = detect_device()
        model.to(device)
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        for _ in range(epochs):
            model.train()
            for batch in loader:
                batch = move_batch_to_device(batch, device)
                optimizer.zero_grad()
                outputs = model(**batch)
                outputs.loss.backward()
                optimizer.step()
        return model


def save_task_outputs(
    task: str,
    model,
    tokenizer,
    label2id: dict[str, int],
    id2label: dict[int, str],
    metrics_payload: dict,
    report: dict,
    confusion_df: pd.DataFrame,
    models_dir: str | Path,
    outputs_dir: str | Path,
) -> None:
    """Save selected model, tokenizer, label mapping, and reports."""
    config = TASK_CONFIG[task]
    model_dir = Path(models_dir) / config["model_dir"]
    output_dir = Path(outputs_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    save_label_mapping(model_dir, label2id, id2label)
    logger.info("Wrote model artifacts to %s", model_dir)

    prefix = config["output_prefix"]
    save_json(metrics_payload, output_dir / f"{prefix}_metrics.json")
    save_json(report, output_dir / f"{prefix}_classification_report.json")
    confusion_df.to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    logger.info("Wrote %s", output_dir / f"{prefix}_confusion_matrix.csv")


def train_task(args: argparse.Namespace, device: str) -> dict:
    """Train, select, evaluate, and save one DistilBERT task."""
    config = TASK_CONFIG[args.task]
    label_column = config["label_column"]
    set_seed(args.seed)

    train_data = apply_sample_cap(
        load_split(config["train_path"], TEXT_COLUMN, label_column),
        args.max_train_samples,
        args.seed,
        "train",
        label_column,
    )
    val_data = apply_sample_cap(
        load_split(config["val_path"], TEXT_COLUMN, label_column),
        args.max_val_samples,
        args.seed,
        "validation",
        label_column,
    )
    test_data = apply_sample_cap(
        load_split(config["test_path"], TEXT_COLUMN, label_column),
        args.max_test_samples,
        args.seed,
        "test",
        label_column,
    )

    label2id, id2label = build_label_mappings(train_data[label_column])
    missing_val_labels = sorted(set(val_data[label_column]) - set(label2id))
    missing_test_labels = sorted(set(test_data[label_column]) - set(label2id))
    if missing_val_labels or missing_test_labels:
        raise ValueError(
            "Validation/test labels must be present in training labels. "
            f"Missing val={missing_val_labels}, test={missing_test_labels}"
        )

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)
    train_dataset = tokenize_dataset(train_data, tokenizer, label_column, label2id, args.max_length)
    val_dataset = tokenize_dataset(val_data, tokenizer, label_column, label2id, args.max_length)
    test_dataset = tokenize_dataset(test_data, tokenizer, label_column, label2id, args.max_length)

    best_learning_rate: float | None = None
    best_validation_macro_f1 = -1.0
    best_model_path: Path | None = None
    learning_rates = parse_learning_rates(args.learning_rates)

    with tempfile.TemporaryDirectory(prefix=f"bert_{args.task}_") as tmp:
        tmp_dir = Path(tmp)
        for learning_rate in learning_rates:
            validation_macro_f1, selected_dir = train_one_learning_rate(
                learning_rate,
                tokenizer,
                train_dataset,
                val_dataset,
                label2id,
                id2label,
                args,
                tmp_dir,
                device,
            )
            if validation_macro_f1 > best_validation_macro_f1:
                best_validation_macro_f1 = validation_macro_f1
                best_learning_rate = learning_rate
                best_model_path = selected_dir

        if best_learning_rate is None or best_model_path is None:
            raise RuntimeError("No DistilBERT model candidates were trained")

        logger.info("Loading best validation model from %s", best_model_path)
        best_model = AutoModelForSequenceClassification.from_pretrained(best_model_path)
        test_metrics, report, confusion_df = evaluate_on_test(
            best_model,
            tokenizer,
            test_data,
            test_dataset,
            label_column,
            id2label,
            args.batch_size,
            device,
        )

        baseline_macro_f1 = load_baseline_macro_f1(args.task, args.outputs_dir)
        metrics_payload = {
            "task": args.task,
            "model_type": "DistilBERTForSequenceClassification",
            "pretrained_model_name": PRETRAINED_MODEL_NAME,
            "best_learning_rate": best_learning_rate,
            "validation_macro_f1": best_validation_macro_f1,
            **test_metrics,
            "baseline_test_macro_f1": baseline_macro_f1,
            "improvement_over_baseline_macro_f1": (
                test_metrics["test_macro_f1"] - baseline_macro_f1
                if baseline_macro_f1 is not None
                else None
            ),
            "train_size": int(len(train_data)),
            "val_size": int(len(val_data)),
            "test_size": int(len(test_data)),
            "label_distribution_train": distribution(train_data, label_column),
            "label_distribution_val": distribution(val_data, label_column),
            "label_distribution_test": distribution(test_data, label_column),
            "max_length": int(args.max_length),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "device": device,
        }

        save_task_outputs(
            args.task,
            best_model,
            tokenizer,
            label2id,
            id2label,
            metrics_payload,
            report,
            confusion_df,
            args.models_dir,
            args.outputs_dir,
        )

    print(f"{args.task} best learning rate: {best_learning_rate}")
    print(f"{args.task} validation_macro_f1: {best_validation_macro_f1:.4f}")
    print(f"{args.task} test_accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"{args.task} test_macro_f1: {test_metrics['test_macro_f1']:.4f}")
    print(f"{args.task} test_weighted_f1: {test_metrics['test_weighted_f1']:.4f}")
    print(f"{args.task} test_macro_precision: {test_metrics['test_macro_precision']:.4f}")
    print(f"{args.task} test_macro_recall: {test_metrics['test_macro_recall']:.4f}")
    if baseline_macro_f1 is not None:
        print(f"{args.task} baseline_test_macro_f1: {baseline_macro_f1:.4f}")
        print(
            f"{args.task} improvement_over_baseline_macro_f1: "
            f"{metrics_payload['improvement_over_baseline_macro_f1']:.4f}"
        )
    return metrics_payload


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse DistilBERT training CLI arguments."""
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT NLP classifiers.")
    parser.add_argument("--task", choices=["sentiment", "intent"], required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rates", default="2e-5,5e-5")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run DistilBERT training for one task."""
    configure_logging()
    parsed_args = parse_args(args)
    device = detect_device()
    warn_if_cpu(device, parsed_args.max_train_samples)
    logger.info("Using device: %s", device)

    try:
        train_task(parsed_args, device=device)
    except Exception:
        logger.exception("Failed to train DistilBERT model")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
