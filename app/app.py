"""Flask demo application for the customer-support NLP pipeline."""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[0]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR  # noqa: E402
from src.labeler import detect_urgency  # noqa: E402
from src.response_generator import generate_support_response  # noqa: E402


USE_BERT = False
SENTIMENT_MODEL_PATH = MODELS_DIR / "baseline_sentiment.joblib"
INTENT_MODEL_PATH = MODELS_DIR / "baseline_intent.joblib"
FAISS_INDEX_PATH = MODELS_DIR / "faiss_review_index.bin"
FAISS_METADATA_PATH = MODELS_DIR / "faiss_review_metadata.csv"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)

MODEL_STATE: dict[str, Any | None] = {"sentiment": None, "intent": None}
MODEL_WARNINGS: list[str] = []
lexical_retriever_state: dict[str, Any] = {
    "loaded": False,
    "available": False,
    "warning": None,
    "metadata": None,
    "vectorizer": None,
    "matrix": None,
}


def load_baseline_model(path: Path, model_name: str) -> Any | None:
    """Load a joblib model and capture a UI-safe warning if unavailable."""
    if not path.exists():
        warning = f"{model_name} model is missing at {path}."
        MODEL_WARNINGS.append(warning)
        logger.warning(warning)
        return None
    try:
        logger.info("Loading %s model from %s", model_name, path)
        return joblib.load(path)
    except Exception as exc:
        warning = f"{model_name} model could not be loaded: {exc}"
        MODEL_WARNINGS.append(warning)
        logger.exception(warning)
        return None


def load_models() -> None:
    """Load production-default classifiers, with BERT as an optional future toggle."""
    if USE_BERT:
        warning = (
            "USE_BERT=True was requested, but this demo defaults to baseline models "
            "when BERT loading is unavailable."
        )
        MODEL_WARNINGS.append(warning)
        logger.warning(warning)

    MODEL_STATE["sentiment"] = load_baseline_model(SENTIMENT_MODEL_PATH, "Sentiment")
    MODEL_STATE["intent"] = load_baseline_model(INTENT_MODEL_PATH, "Intent")


def predict_label(model: Any | None, text: str, model_name: str) -> tuple[str | None, float | None, str | None]:
    """Predict one label and confidence when the model supports probabilities."""
    if model is None:
        return None, None, f"{model_name} model is unavailable."

    try:
        label = str(model.predict([text])[0])
        confidence = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([text])[0]
            confidence = float(max(probabilities))
        return label, confidence, None
    except Exception as exc:
        logger.exception("%s prediction failed", model_name)
        return None, None, f"{model_name} prediction failed: {exc}"


def make_snippet(text: Any, max_length: int = 220) -> str:
    """Create a compact review snippet for display."""
    snippet = " ".join(str(text or "").split())
    if len(snippet) <= max_length:
        return snippet
    return snippet[: max_length - 1].rstrip() + "..."


def clean_json_value(value: Any) -> Any:
    """Convert pandas and numpy scalar values into JSON-safe values."""
    if value is None:
        return None
    try:
        if math.isnan(value):
            return None
    except TypeError:
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def json_loads_from_stdout(stdout: str) -> Any:
    """Parse the JSON payload from subprocess stdout."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("[") or line.startswith("{"):
            return json.loads(line)
    raise ValueError("No JSON payload found in retriever output.")


def load_lexical_retriever_once() -> None:
    """Load a lightweight TF-IDF fallback over saved retrieval metadata."""
    if lexical_retriever_state["loaded"]:
        return

    lexical_retriever_state["loaded"] = True
    if not FAISS_METADATA_PATH.exists():
        lexical_retriever_state["warning"] = "Similar case retrieval is currently unavailable."
        return

    try:
        metadata = pd.read_csv(FAISS_METADATA_PATH)
        if "combined_text" not in metadata.columns:
            lexical_retriever_state["warning"] = "Similar case retrieval is currently unavailable."
            return
        metadata = metadata.dropna(subset=["combined_text"]).copy()
        metadata["combined_text"] = metadata["combined_text"].astype(str)
        vectorizer = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform(metadata["combined_text"])
        lexical_retriever_state.update(
            {
                "available": True,
                "metadata": metadata.reset_index(drop=True),
                "vectorizer": vectorizer,
                "matrix": matrix,
                "warning": None,
            }
        )
    except Exception as exc:
        logger.exception("Lexical retrieval fallback failed to load")
        lexical_retriever_state["warning"] = f"Similar case retrieval is currently unavailable. {exc}"


def retrieve_cases_from_metadata(message: str, top_k: int = 3) -> tuple[list[dict[str, Any]], str | None]:
    """Return similar cases from metadata using a local TF-IDF fallback."""
    load_lexical_retriever_once()
    if not lexical_retriever_state["available"]:
        return [], lexical_retriever_state["warning"] or "Similar case retrieval is currently unavailable."

    try:
        query_vector = lexical_retriever_state["vectorizer"].transform([message])
        scores = cosine_similarity(query_vector, lexical_retriever_state["matrix"]).ravel()
        top_indices = scores.argsort()[::-1][:top_k]
        metadata = lexical_retriever_state["metadata"]
        cases = []
        for rank, idx in enumerate(top_indices, start=1):
            row = metadata.iloc[int(idx)]
            cases.append(
                {
                    "rank": rank,
                    "similarity_score": float(scores[int(idx)]),
                    "snippet": make_snippet(row.get("combined_text")),
                    "rating": clean_json_value(row.get("rating")),
                    "sentiment_label": clean_json_value(row.get("sentiment_label")),
                    "intent_label": clean_json_value(row.get("intent_label")),
                    "urgency_label": clean_json_value(row.get("urgency_label")),
                }
            )
        return (
            cases,
            "FAISS semantic retrieval is currently unavailable, "
            "so similar cases are shown with a local TF-IDF fallback.",
        )
    except Exception as exc:
        logger.exception("Lexical retrieval fallback search failed")
        return [], f"Similar case retrieval is currently unavailable. {exc}"


def retrieve_cases(message: str, top_k: int = 3) -> tuple[list[dict[str, Any]], str | None]:
    """Retrieve and format similar historical cases when FAISS is available.

    Retrieval runs in a subprocess so a sentence-transformers or FAISS runtime
    failure cannot take down the Flask process. The UI receives a clean warning
    when retrieval is unavailable.
    """
    if not FAISS_INDEX_PATH.exists() or not FAISS_METADATA_PATH.exists():
        return [], "Similar case retrieval is currently unavailable."

    command = [
        sys.executable,
        "-c",
        (
            "import json; "
            "from src.retriever import retrieve_similar_cases; "
            "query=json.loads(__import__('sys').argv[1]); "
            "top_k=int(__import__('sys').argv[2]); "
            "print(json.dumps(retrieve_similar_cases(query, top_k=top_k)))"
        ),
        json.dumps(message),
        str(top_k),
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=25,
            check=False,
        )
    except Exception as exc:
        logger.exception("Retriever subprocess failed")
        return [], f"Similar case retrieval is currently unavailable. {exc}"

    if completed.returncode != 0:
        logger.warning("Retriever subprocess exited with %s: %s", completed.returncode, completed.stderr[-500:])
        return retrieve_cases_from_metadata(message, top_k=top_k)

    try:
        results = json_loads_from_stdout(completed.stdout)
    except ValueError as exc:
        logger.warning("Retriever output could not be parsed: %s", exc)
        return [], "Similar case retrieval is currently unavailable."

    cases = []
    for result in results:
        cases.append(
            {
                "rank": result.get("rank"),
                "similarity_score": result.get("similarity_score"),
                "snippet": make_snippet(result.get("combined_text")),
                "rating": clean_json_value(result.get("rating")),
                "sentiment_label": clean_json_value(result.get("sentiment_label")),
                "intent_label": clean_json_value(result.get("intent_label")),
                "urgency_label": clean_json_value(result.get("urgency_label")),
            }
        )
    return cases, None


def status_payload() -> dict[str, Any]:
    """Return current model status for the UI."""
    warnings = list(MODEL_WARNINGS)
    if not FAISS_INDEX_PATH.exists() or not FAISS_METADATA_PATH.exists():
        warnings.append("Similar case retrieval is currently unavailable.")
    return {
        "use_bert": USE_BERT,
        "production_model": "TF-IDF + Logistic Regression baseline",
        "sentiment_model_loaded": MODEL_STATE["sentiment"] is not None,
        "intent_model_loaded": MODEL_STATE["intent"] is not None,
        "retriever_artifacts_available": FAISS_INDEX_PATH.exists() and FAISS_METADATA_PATH.exists(),
        "warnings": warnings,
    }


@app.route("/", methods=["GET"])
def index():
    """Render the single-page demo."""
    return render_template("index.html", status=status_payload())


@app.route("/health", methods=["GET"])
def health() -> tuple[dict[str, str], int]:
    """Return a basic health check response."""
    return {"status": "ok"}, 200


@app.route("/analyze", methods=["POST"])
def analyze():
    """Analyze a customer message and return JSON for the async frontend."""
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Please enter a customer message before analyzing."}), 400

    try:
        sentiment_label, sentiment_confidence, sentiment_warning = predict_label(
            MODEL_STATE["sentiment"],
            message,
            "Sentiment",
        )
        intent_label, intent_confidence, intent_warning = predict_label(
            MODEL_STATE["intent"],
            message,
            "Intent",
        )

        sentiment_label = sentiment_label or "unknown"
        intent_label = intent_label or "other"
        urgency_label = detect_urgency(message, sentiment_label, intent_label)
        similar_cases, retrieval_warning = retrieve_cases(message, top_k=3)
        support_response = generate_support_response(
            message=message,
            predicted_intent=intent_label,
            predicted_sentiment=sentiment_label,
            predicted_urgency=urgency_label,
            retrieved_cases=similar_cases,
        )

        warnings = [warning for warning in [sentiment_warning, intent_warning, retrieval_warning] if warning]
        return jsonify(
            {
                "message": message,
                "sentiment_label": sentiment_label,
                "intent_label": intent_label,
                "urgency_label": urgency_label,
                "confidence": {
                    "sentiment": sentiment_confidence,
                    "intent": intent_confidence,
                },
                "similar_cases": similar_cases,
                "retrieval_warning": retrieval_warning,
                "support_response": support_response,
                "warnings": warnings,
                "model_info": status_payload(),
            }
        )
    except Exception as exc:
        logger.exception("Analyze request failed")
        return jsonify({"error": f"Analysis failed: {exc}"}), 500


load_models()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)
