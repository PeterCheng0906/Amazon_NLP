"""Lightweight checks for saved baseline artifacts."""

import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_METRIC_KEYS = {
    "test_accuracy",
    "test_macro_f1",
    "test_weighted_f1",
    "test_macro_precision",
    "test_macro_recall",
}


def test_baseline_model_files_exist() -> None:
    """Baseline model files should exist after baseline training has been run."""
    model_paths = [
        PROJECT_ROOT / "models" / "baseline_sentiment.joblib",
        PROJECT_ROOT / "models" / "baseline_intent.joblib",
    ]
    if not all(path.exists() for path in model_paths):
        pytest.skip("Baseline models are generated artifacts; run baseline training first.")
    assert all(path.exists() for path in model_paths)


def test_baseline_metrics_files_exist_and_contain_required_keys() -> None:
    """Baseline metrics JSON files should include key test metrics."""
    for filename in ["baseline_sentiment_metrics.json", "baseline_intent_metrics.json"]:
        metrics_path = PROJECT_ROOT / "outputs" / filename
        if not metrics_path.exists():
            pytest.skip("Baseline metrics are generated artifacts; run baseline training first.")
        assert metrics_path.exists()
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert REQUIRED_METRIC_KEYS.issubset(metrics)
