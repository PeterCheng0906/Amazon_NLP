"""Semantic retrieval utilities for historical customer-support reviews."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_COLUMN = "combined_text"
DEFAULT_INPUT_PATH = PROCESSED_DATA_DIR / "full_processed.csv"
DEFAULT_INDEX_PATH = MODELS_DIR / "faiss_review_index.bin"
DEFAULT_METADATA_PATH = MODELS_DIR / "faiss_review_metadata.csv"
DEFAULT_EXAMPLES_PATH = OUTPUTS_DIR / "reports" / "retrieval_examples.json"
METADATA_COLUMNS = [
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "sentiment_label",
    "intent_label",
    "urgency_label",
    "verified_purchase",
    "helpful_vote",
]
REPRESENTATIVE_QUERIES = [
    "The item arrived broken and I want a refund.",
    "I need to return this product and get my money back.",
    "The replacement arrived damaged too.",
    "My package never arrived and tracking stopped updating.",
    "The delivery was late and the package was missing.",
    "This was delivered to the wrong address.",
    "The product stopped working after two days.",
    "Poor quality item, it cracked and became unusable.",
    "The device malfunctioned and feels unsafe.",
    "What size should I order for a comfortable fit?",
    "Is this compatible with my older model?",
    "Where can I find instructions or a manual?",
    "What are the dimensions and measurements?",
    "I love this product and highly recommend it.",
    "Great quality and works perfectly.",
    "I am happy and satisfied with this purchase.",
    "The product is terrible and not worth the money.",
    "I am disappointed and regret buying this.",
    "The item is dangerous and raises safety concerns.",
    "How do I exchange this for a different size?",
]

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the sentence-transformers embedding model."""
    logger.info("Loading embedding model: %s", model_name)
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        logger.warning(
            "Online model load failed; retrying from local cache only. Reason: %s",
            exc,
        )
        return SentenceTransformer(model_name, local_files_only=True)


def load_processed_reviews(input_path: str | Path) -> pd.DataFrame:
    """Load full processed reviews without modifying processed data."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    data = pd.read_csv(path)
    if TEXT_COLUMN not in data.columns:
        raise ValueError(f"Input data must contain {TEXT_COLUMN}")
    data = data.dropna(subset=[TEXT_COLUMN]).copy()
    data[TEXT_COLUMN] = data[TEXT_COLUMN].astype(str).str.strip()
    data = data[data[TEXT_COLUMN].str.len() > 0].reset_index(drop=True)
    return data


def cap_index_data(data: pd.DataFrame, max_index_size: int | None) -> pd.DataFrame:
    """Apply an optional deterministic cap to indexed rows."""
    if max_index_size is None:
        return data
    if max_index_size <= 0:
        raise ValueError("max_index_size must be greater than zero")
    if len(data) <= max_index_size:
        return data
    logger.info("Capping index from %s to %s rows", len(data), max_index_size)
    return data.head(max_index_size).reset_index(drop=True)


def prepare_metadata(data: pd.DataFrame) -> pd.DataFrame:
    """Keep retrieval metadata columns that are available."""
    columns = [TEXT_COLUMN] + [column for column in METADATA_COLUMNS if column in data.columns]
    return data.loc[:, columns].copy()


def encode_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Encode review texts into normalized float32 embeddings."""
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype("float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Build a FAISS inner-product index over normalized embeddings."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2D array")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def save_index_and_metadata(
    index: faiss.Index,
    metadata: pd.DataFrame,
    index_path: str | Path,
    metadata_path: str | Path,
) -> None:
    """Save FAISS index and metadata to disk."""
    index_output = Path(index_path)
    metadata_output = Path(metadata_path)
    index_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_output))
    metadata.to_csv(metadata_output, index=False)
    logger.info("Saved FAISS index to %s", index_output)
    logger.info("Saved retrieval metadata to %s", metadata_output)


def should_skip_rebuild(index_path: str | Path, metadata_path: str | Path, force: bool) -> bool:
    """Return True when existing artifacts should be preserved."""
    index_exists = Path(index_path).exists()
    metadata_exists = Path(metadata_path).exists()
    if (index_exists or metadata_exists) and not force:
        logger.warning(
            "FAISS artifacts already exist and --force was not passed. "
            "Skipping rebuild. index_exists=%s metadata_exists=%s",
            index_exists,
            metadata_exists,
        )
        return True
    return False


def build_and_save_index(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    max_index_size: int = 30_000,
    force: bool = False,
) -> bool:
    """Build and save a semantic FAISS index from processed reviews."""
    if should_skip_rebuild(index_path, metadata_path, force=force):
        return False

    data = load_processed_reviews(input_path)
    data = cap_index_data(data, max_index_size)
    metadata = prepare_metadata(data)
    model = load_embedding_model()
    embeddings = encode_texts(model, metadata[TEXT_COLUMN].tolist())
    index = build_faiss_index(embeddings)
    save_index_and_metadata(index, metadata, index_path, metadata_path)
    logger.info("Built FAISS index with %s vectors", index.ntotal)
    return True


def load_index_and_metadata(
    index_path: str | Path = DEFAULT_INDEX_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> tuple[faiss.Index, pd.DataFrame]:
    """Load FAISS index and metadata artifacts from disk."""
    index_file = Path(index_path)
    metadata_file = Path(metadata_path)
    if not index_file.exists():
        raise FileNotFoundError(f"FAISS index does not exist: {index_file}")
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file does not exist: {metadata_file}")
    index = faiss.read_index(str(index_file))
    metadata = pd.read_csv(metadata_file)
    return index, metadata


def clean_value(value):
    """Convert pandas/numpy values into JSON-safe Python values."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def format_result(rank: int, score: float, row: pd.Series) -> dict:
    """Format one FAISS hit as a plain dictionary."""
    result = {
        "rank": rank,
        "similarity_score": float(score),
        "combined_text": clean_value(row.get(TEXT_COLUMN)),
        "rating": clean_value(row.get("rating")),
        "sentiment_label": clean_value(row.get("sentiment_label")),
        "intent_label": clean_value(row.get("intent_label")),
        "urgency_label": clean_value(row.get("urgency_label")),
    }
    if "asin" in row.index:
        result["asin"] = clean_value(row.get("asin"))
    return result


def search_loaded_index(
    query: str,
    model: SentenceTransformer,
    index: faiss.Index,
    metadata: pd.DataFrame,
    top_k: int,
) -> list[dict]:
    """Search a loaded index with a loaded embedding model."""
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    search_k = min(top_k, len(metadata))
    scores, indices = index.search(query_embedding, search_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < 0:
            continue
        results.append(format_result(rank, float(score), metadata.iloc[int(idx)]))
    return results


def retrieve_similar_cases(
    query: str,
    top_k: int = 5,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    model_name: str = MODEL_NAME,
) -> list[dict]:
    """Retrieve top-k semantically similar historical review cases."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    index, metadata = load_index_and_metadata(index_path, metadata_path)
    model = load_embedding_model(model_name)
    return search_loaded_index(query, model, index, metadata, top_k)


def retrieve_similar_reviews(query: str, review_data: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Compatibility wrapper returning top rows from an in-memory DataFrame.

    Prefer retrieve_similar_cases for FAISS-backed semantic retrieval.
    """
    _ = query
    return review_data.head(top_k)


def create_retrieval_examples(
    output_path: str | Path = DEFAULT_EXAMPLES_PATH,
    top_k: int = 5,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> Path:
    """Create a JSON file with representative retrieval examples."""
    index, metadata = load_index_and_metadata(index_path, metadata_path)
    model = load_embedding_model()
    examples = []
    for query in REPRESENTATIVE_QUERIES:
        results = search_loaded_index(
            query,
            model=model,
            index=index,
            metadata=metadata,
            top_k=top_k,
        )
        examples.append({"query": query, "results": results})

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(examples, file, indent=2)
    logger.info("Saved retrieval examples to %s", path)
    return path


def print_results(results: list[dict]) -> None:
    """Print retrieval results to the console."""
    for result in results:
        print(
            f"{result['rank']}. score={result['similarity_score']:.4f} "
            f"rating={result.get('rating')} intent={result.get('intent_label')} "
            f"sentiment={result.get('sentiment_label')} urgency={result.get('urgency_label')}"
        )
        print(f"   asin={result.get('asin')}")
        print(f"   {result.get('combined_text')}")


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse retriever CLI arguments."""
    parser = argparse.ArgumentParser(description="Build and query a FAISS review retriever.")
    parser.add_argument("--build-index", action="store_true", help="Build the FAISS index.")
    parser.add_argument("--query", type=str, default=None, help="Query text for retrieval.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieval results to return.")
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--max-index-size", type=int, default=30_000)
    parser.add_argument("--force", action="store_true", help="Overwrite existing FAISS artifacts.")
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run index building and/or retrieval from the command line."""
    configure_logging()
    parsed_args = parse_args(args)

    try:
        if parsed_args.build_index:
            built = build_and_save_index(
                input_path=parsed_args.input_path,
                index_path=parsed_args.index_path,
                metadata_path=parsed_args.metadata_path,
                max_index_size=parsed_args.max_index_size,
                force=parsed_args.force,
            )
            if built:
                create_retrieval_examples(
                    output_path=DEFAULT_EXAMPLES_PATH,
                    top_k=5,
                    index_path=parsed_args.index_path,
                    metadata_path=parsed_args.metadata_path,
                )
        if parsed_args.query:
            results = retrieve_similar_cases(
                parsed_args.query,
                top_k=parsed_args.top_k,
                index_path=parsed_args.index_path,
                metadata_path=parsed_args.metadata_path,
            )
            print_results(results)
        if not parsed_args.build_index and not parsed_args.query:
            logger.info("Nothing to do. Pass --build-index and/or --query.")
    except Exception:
        logger.exception("Retriever command failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
