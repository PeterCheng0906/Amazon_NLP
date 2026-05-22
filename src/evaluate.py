"""Compare baseline and BERT model performance and generate reports."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "amazon_nlp_matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "amazon_nlp_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import OUTPUTS_DIR


TASKS = ["sentiment", "intent"]
MODELS = ["baseline", "bert"]
METRIC_FILENAMES = {
    ("baseline", "sentiment"): "baseline_sentiment_metrics.json",
    ("baseline", "intent"): "baseline_intent_metrics.json",
    ("bert", "sentiment"): "bert_sentiment_metrics.json",
    ("bert", "intent"): "bert_intent_metrics.json",
}
CONFUSION_FILENAMES = {
    ("baseline", "sentiment"): "baseline_sentiment_confusion_matrix.csv",
    ("baseline", "intent"): "baseline_intent_confusion_matrix.csv",
    ("bert", "sentiment"): "bert_sentiment_confusion_matrix.csv",
    ("bert", "intent"): "bert_intent_confusion_matrix.csv",
}

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_json(path: Path) -> dict | None:
    """Load JSON from path, warning and continuing when unavailable."""
    if not path.exists():
        print(f"Warning: missing metrics file {path}")
        logger.warning("Missing metrics file: %s", path)
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_metrics(outputs_dir: str | Path) -> list[dict]:
    """Load all available baseline and BERT metrics from outputs_dir."""
    root = Path(outputs_dir)
    rows = []
    for model_name in MODELS:
        for task in TASKS:
            payload = load_json(root / METRIC_FILENAMES[(model_name, task)])
            if payload is None:
                continue
            rows.append(
                {
                    "model_name": model_name,
                    "task": task,
                    "accuracy": payload.get("test_accuracy"),
                    "macro_f1": payload.get("test_macro_f1"),
                    "weighted_f1": payload.get("test_weighted_f1"),
                    "precision_macro": payload.get("test_macro_precision"),
                    "recall_macro": payload.get("test_macro_recall"),
                    "improvement_over_baseline_macro_f1": payload.get(
                        "improvement_over_baseline_macro_f1"
                    ),
                }
            )
    return rows


def save_comparison_table(rows: list[dict], metrics_dir: Path) -> pd.DataFrame:
    """Save model comparison metrics as CSV."""
    columns = [
        "model_name",
        "task",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "precision_macro",
        "recall_macro",
        "improvement_over_baseline_macro_f1",
    ]
    comparison = pd.DataFrame(rows, columns=columns)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    output_path = metrics_dir / "model_comparison.csv"
    comparison.to_csv(output_path, index=False)
    logger.info("Wrote %s", output_path)
    return comparison


def plot_bar_chart(comparison: pd.DataFrame, task: str, metric: str, output_path: Path) -> Path:
    """Plot a model comparison bar chart for one task and metric."""
    task_data = comparison[comparison["task"] == task].copy()
    fig, ax = plt.subplots(figsize=(6, 4))

    if task_data.empty:
        ax.text(0.5, 0.5, "No metrics available", ha="center", va="center")
        ax.set_axis_off()
    else:
        colors = ["#4A90E2" if model == "baseline" else "#F5A623" for model in task_data["model_name"]]
        bars = ax.bar(task_data["model_name"], task_data[metric], color=colors)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Model")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"{task.title()} {metric.replace('_', ' ').title()} Comparison")
        for bar, value in zip(bars, task_data[metric]):
            if pd.notna(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    min(float(value) + 0.02, 0.98),
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote %s", output_path)
    return output_path


def load_confusion_matrix(path: Path) -> pd.DataFrame | None:
    """Load a confusion matrix CSV, warning and continuing when missing."""
    if not path.exists():
        print(f"Warning: missing confusion matrix file {path}")
        logger.warning("Missing confusion matrix file: %s", path)
        return None
    return pd.read_csv(path, index_col=0)


def plot_confusion_matrices(task: str, matrices: dict[str, pd.DataFrame], output_path: Path) -> Path:
    """Plot available baseline/BERT confusion matrices for one task."""
    if not matrices:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No confusion matrices available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        logger.info("Wrote %s", output_path)
        return output_path

    fig, axes = plt.subplots(1, len(matrices), figsize=(6 * len(matrices), 4.8), squeeze=False)
    for ax, (model_name, matrix) in zip(axes[0], matrices.items()):
        sns.heatmap(
            matrix.astype(int),
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=True,
            ax=ax,
        )
        ax.set_title(f"{model_name.title()} {task.title()} Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote %s", output_path)
    return output_path


def generate_figures(comparison: pd.DataFrame, outputs_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate bar charts and seaborn confusion matrix visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_files = []

    for task in TASKS:
        generated_files.append(
            plot_bar_chart(
                comparison,
                task,
                "macro_f1",
                figures_dir / f"{task}_macro_f1_comparison.png",
            )
        )
        generated_files.append(
            plot_bar_chart(
                comparison,
                task,
                "accuracy",
                figures_dir / f"{task}_accuracy_comparison.png",
            )
        )

        matrices = {}
        for model_name in MODELS:
            matrix = load_confusion_matrix(outputs_dir / CONFUSION_FILENAMES[(model_name, task)])
            if matrix is not None:
                matrices[model_name] = matrix
        generated_files.append(
            plot_confusion_matrices(task, matrices, figures_dir / f"{task}_confusion_matrix.png")
        )

    return generated_files


def task_summary_lines(task: str, comparison: pd.DataFrame) -> list[str]:
    """Create console/report summary lines for one task."""
    task_data = comparison[comparison["task"] == task].copy()
    title = task.title()
    lines = [f"{title}:"]
    if task_data.empty:
        lines.append("No metrics available.")
        return lines

    best = task_data.sort_values("macro_f1", ascending=False).iloc[0]
    lines.append(f"Best model: {best['model_name']}")
    lines.append(f"Macro F1: {best['macro_f1']:.4f}")
    macro_parts = [
        f"{row['model_name']}={row['macro_f1']:.4f}"
        for _, row in task_data.sort_values("model_name").iterrows()
        if pd.notna(row["macro_f1"])
    ]
    accuracy_parts = [
        f"{row['model_name']}={row['accuracy']:.4f}"
        for _, row in task_data.sort_values("model_name").iterrows()
        if pd.notna(row["accuracy"])
    ]
    lines.append(f"Macro F1 comparison: {', '.join(macro_parts)}")
    lines.append(f"Accuracy comparison: {', '.join(accuracy_parts)}")

    baseline = task_data[task_data["model_name"] == "baseline"]
    bert = task_data[task_data["model_name"] == "bert"]
    if not baseline.empty and not bert.empty:
        baseline_row = baseline.iloc[0]
        bert_row = bert.iloc[0]
        diff = float(bert_row["macro_f1"]) - float(baseline_row["macro_f1"])
        direction = "improved" if diff > 0 else "did not improve"
        lines.append(f"BERT vs baseline macro F1 difference: {diff:+.4f}")
        if diff > 0:
            lines.append("BERT shows improved semantic understanding over TF-IDF baseline.")
        else:
            lines.append(
                "BERT did not outperform baseline. This may be due to weak labels or limited training samples."
            )
        lines.append(f"BERT {direction} over baseline for {task}.")
    else:
        missing = "bert" if bert.empty else "baseline"
        lines.append(f"Cannot compute BERT-vs-baseline difference because {missing} metrics are missing.")
    return lines


def print_and_write_report(comparison: pd.DataFrame, reports_dir: Path) -> None:
    """Print task summaries and save the evaluation report."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    all_lines = ["Evaluation Summary", ""]
    for task in TASKS:
        lines = task_summary_lines(task, comparison)
        print("\n".join(lines))
        print()
        all_lines.extend(lines)
        all_lines.append("")

    report_path = reports_dir / "evaluation_summary.txt"
    report_path.write_text("\n".join(all_lines).strip() + "\n", encoding="utf-8")
    logger.info("Wrote %s", report_path)


def evaluate_model(model: object, test_data: pd.DataFrame, text_column: str, label_column: str) -> dict[str, float]:
    """Evaluate a sklearn-like model on held-out test data."""
    predictions = model.predict(test_data[text_column])
    return {
        "accuracy": accuracy_score(test_data[label_column], predictions),
        "macro_f1": f1_score(test_data[label_column], predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(test_data[label_column], predictions, average="weighted", zero_division=0),
        "macro_precision": precision_score(test_data[label_column], predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(test_data[label_column], predictions, average="macro", zero_division=0),
    }


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(description="Compare baseline and BERT model metrics.")
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory containing model metrics and confusion matrices.",
    )
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run model comparison and report generation."""
    configure_logging()
    parsed_args = parse_args(args)
    outputs_dir = Path(parsed_args.outputs_dir)
    metrics_dir = outputs_dir / "metrics"
    figures_dir = outputs_dir / "figures"
    reports_dir = outputs_dir / "reports"

    rows = load_metrics(outputs_dir)
    comparison = save_comparison_table(rows, metrics_dir)
    generated_figures = generate_figures(comparison, outputs_dir, figures_dir)
    print_and_write_report(comparison, reports_dir)

    backend = f"matplotlib {matplotlib.__version__} ({matplotlib.get_backend()})"
    print(f"Plotting backend: {backend} + seaborn {sns.__version__}")
    print("Generated figure files:")
    for figure_path in generated_figures:
        print(f"- {figure_path}")
    print("Visualization now uses matplotlib/seaborn.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
