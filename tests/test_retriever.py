"""Tests for retrieval helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import retriever


def test_load_index_and_metadata_handles_missing_index(tmp_path: Path) -> None:
    """Missing FAISS artifacts should raise a clear file error."""
    with pytest.raises(FileNotFoundError):
        retriever.load_index_and_metadata(
            index_path=tmp_path / "missing.bin",
            metadata_path=tmp_path / "missing.csv",
        )


def test_retrieve_similar_cases_rejects_empty_query() -> None:
    """Empty queries should fail fast before loading retrieval artifacts."""
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        retriever.retrieve_similar_cases("")


def test_format_result_includes_expected_keys() -> None:
    """Formatted retrieval cases should expose the expected public fields."""
    row = pd.Series(
        {
            "combined_text": "This product arrived broken and I need help.",
            "rating": 1,
            "sentiment_label": "negative",
            "intent_label": "product_quality",
            "urgency_label": "high",
            "asin": "ASIN123",
        }
    )

    result = retriever.format_result(rank=1, score=0.87, row=row)

    assert {
        "rank",
        "similarity_score",
        "combined_text",
        "rating",
        "sentiment_label",
        "intent_label",
        "urgency_label",
        "asin",
    }.issubset(result)
    assert result["rank"] == 1
    assert result["similarity_score"] == 0.87


def test_build_faiss_index_returns_searchable_index() -> None:
    """A small embedding matrix should produce a searchable FAISS index."""
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")

    index = retriever.build_faiss_index(embeddings)

    assert index.ntotal == 2
