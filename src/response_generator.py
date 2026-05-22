"""Safe template-based customer-support response generation."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Iterable

from src.config import OUTPUTS_DIR


SUPPORTED_INTENTS = {
    "refund_return",
    "delivery_issue",
    "product_quality",
    "product_inquiry",
    "general_complaint",
    "positive_feedback",
    "other",
}
SUPPORTED_URGENCIES = {"high", "medium", "low"}
DEFAULT_EXAMPLES_PATH = OUTPUTS_DIR / "reports" / "response_generation_examples.json"

logger = logging.getLogger(__name__)


INTENT_NEXT_STEPS = {
    "refund_return": "Check return eligibility or start a return request with the order details.",
    "delivery_issue": "Check the latest tracking information and contact support with the order details.",
    "product_quality": "Document the issue with photos or details, then request return or replacement support.",
    "product_inquiry": "Review the product details and contact the seller or support team for specifications.",
    "general_complaint": "Share the order and product details so support can investigate the issue.",
    "positive_feedback": "No action is required, but sharing specific feedback can help improve future support.",
    "other": "Contact support with the order, product, and issue details.",
}

INTENT_BASE_REPLIES = {
    "refund_return": (
        "Thank you for sharing this. I am sorry there is a return or refund concern. "
        "Please check whether the item is eligible for return or start a return request with your order details."
    ),
    "delivery_issue": (
        "Thank you for letting us know. I am sorry there is a shipping or delivery issue. "
        "Please check the tracking information and contact support with your order details "
        "so the delivery can be reviewed."
    ),
    "product_quality": (
        "Thank you for reporting this. I am sorry the product did not meet expectations "
        "or arrived with a quality issue. "
        "Please document the problem and contact support to review return or replacement options."
    ),
    "product_inquiry": (
        "Thank you for your question. Please review the product listing details, "
        "and contact the seller or support team "
        "if you need specific compatibility, sizing, or usage information."
    ),
    "general_complaint": (
        "Thank you for sharing your experience. I am sorry this purchase was disappointing. "
        "Please provide the order and product details so support can better understand and investigate the concern."
    ),
    "positive_feedback": (
        "Thank you for the positive feedback. We are glad to hear the product worked well for you. "
        "Your feedback helps improve product and support quality."
    ),
    "other": (
        "Thank you for reaching out. Please contact support with the order, product, and issue details so the request "
        "can be reviewed and routed appropriately."
    ),
}

URGENCY_PREFIXES = {
    "high": "I am sorry this needs urgent attention.",
    "medium": "I understand this needs support attention.",
    "low": "Thanks for the note.",
}

URGENCY_TONES = {
    "high": "apologetic and direct",
    "medium": "professional and supportive",
    "low": "neutral and helpful",
}

HIGH_URGENCY_NEXT_STEP_SUFFIX = (
    "If there is a safety concern or the item is unusable, stop using it and request a support review."
)

DEMO_CASES = [
    {
        "message": "The product broke after two days and I want a refund.",
        "predicted_intent": "refund_return",
        "predicted_sentiment": "negative",
        "predicted_urgency": "high",
    },
    {
        "message": "My package never arrived and tracking has not updated.",
        "predicted_intent": "delivery_issue",
        "predicted_sentiment": "negative",
        "predicted_urgency": "high",
    },
    {
        "message": "The item arrived scratched and stopped working.",
        "predicted_intent": "product_quality",
        "predicted_sentiment": "negative",
        "predicted_urgency": "high",
    },
    {
        "message": "Will this fit a queen mattress and where are the dimensions?",
        "predicted_intent": "product_inquiry",
        "predicted_sentiment": "neutral",
        "predicted_urgency": "low",
    },
    {
        "message": "This was disappointing and not worth the price.",
        "predicted_intent": "general_complaint",
        "predicted_sentiment": "negative",
        "predicted_urgency": "medium",
    },
    {
        "message": "I love this product and it works great.",
        "predicted_intent": "positive_feedback",
        "predicted_sentiment": "positive",
        "predicted_urgency": "low",
    },
    {
        "message": "I need help with this order.",
        "predicted_intent": "other",
        "predicted_sentiment": "neutral",
        "predicted_urgency": "low",
    },
]


def configure_logging() -> None:
    """Configure console logging for CLI execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def normalize_label(value: str | None, allowed_values: set[str], default: str) -> str:
    """Normalize a predicted label and fall back safely when unsupported."""
    if not value:
        return default
    normalized = str(value).strip().lower()
    if normalized in allowed_values:
        return normalized
    return default


def summarize_retrieved_context(retrieved_cases: list[dict]) -> str:
    """Summarize retrieved cases as broad support context without quoting reviews."""
    if not retrieved_cases:
        return ""

    intents = Counter()
    urgencies = Counter()
    sentiments = Counter()
    for case in retrieved_cases:
        intent = case.get("intent_label")
        urgency = case.get("urgency_label")
        sentiment = case.get("sentiment_label")
        if intent:
            intents[str(intent)] += 1
        if urgency:
            urgencies[str(urgency)] += 1
        if sentiment:
            sentiments[str(sentiment)] += 1

    intent_guidance = {
        "refund_return": "return eligibility and refund-request steps",
        "delivery_issue": "tracking review and order-detail collection",
        "product_quality": "issue documentation and return or replacement support",
        "product_inquiry": "clear product specifications and usage details",
        "general_complaint": "empathetic acknowledgement and investigation details",
        "positive_feedback": "brief appreciation for the feedback",
        "other": "basic order and product-detail collection",
    }
    parts = []
    if intents:
        top_intent = intents.most_common(1)[0][0]
        parts.append(intent_guidance.get(top_intent, "basic order and product-detail collection"))
    if sentiments:
        top_sentiment = sentiments.most_common(1)[0][0]
        if top_sentiment == "negative":
            parts.append("empathetic acknowledgement")
        elif top_sentiment == "positive":
            parts.append("appreciative wording")
    if urgencies:
        top_urgency = urgencies.most_common(1)[0][0]
        if top_urgency == "high":
            parts.append("prompt support review")

    if not parts:
        return "Similar support history is available, but it should only be used as general context."
    return "Similar support history suggests focusing on " + ", ".join(parts) + "."


def build_recommended_next_step(intent: str, urgency: str) -> str:
    """Create a safe next-step recommendation from intent and urgency."""
    next_step = INTENT_NEXT_STEPS.get(intent, INTENT_NEXT_STEPS["other"])
    if urgency == "high":
        return f"{next_step} {HIGH_URGENCY_NEXT_STEP_SUFFIX}"
    return next_step


def build_safety_notes(intent: str, urgency: str, used_retrieval: bool) -> list[str]:
    """Return guardrails explaining what the generated reply avoids."""
    notes = [
        "No order IDs, shipping dates, policy details, or account-specific facts were invented.",
        "No refund approval, replacement guarantee, or final case outcome was promised.",
    ]
    if intent in {"refund_return", "product_quality", "delivery_issue"}:
        notes.append("The reply recommends contacting support or starting a review without guaranteeing resolution.")
    if urgency == "high":
        notes.append(
            "High urgency is handled as a recommendation for prompt support review, "
            "not as a promised escalation."
        )
    if used_retrieval:
        notes.append(
            "Retrieved cases were used only as high-level context and were not quoted "
            "or treated as identical."
        )
    return notes


def generate_support_response(
    message: str,
    predicted_intent: str,
    predicted_sentiment: str,
    predicted_urgency: str,
    retrieved_cases: list[dict] | None = None,
) -> dict:
    """Generate a safe, concise customer-support response dictionary.

    The generator is deterministic and template-based. It uses predicted labels
    plus optional retrieval context, and it does not call paid or hosted LLM APIs.
    """
    _ = message
    sentiment = normalize_label(predicted_sentiment, {"negative", "neutral", "positive", "unknown"}, "unknown")
    intent = normalize_label(predicted_intent, SUPPORTED_INTENTS, "other")
    urgency = normalize_label(predicted_urgency, SUPPORTED_URGENCIES, "low")
    context_summary = summarize_retrieved_context(retrieved_cases or [])

    prefix = URGENCY_PREFIXES[urgency]
    base_reply = INTENT_BASE_REPLIES[intent]
    recommended_next_step = build_recommended_next_step(intent, urgency)
    tone = URGENCY_TONES[urgency]

    reply_parts = [prefix, base_reply]
    if context_summary:
        reply_parts.append(
            "Based on similar support patterns, it may help to include clear product, order, and issue details."
        )
    if sentiment == "negative" and intent not in {"positive_feedback"}:
        reply_parts.append("We appreciate the chance to help review what happened.")

    return {
        "reply": " ".join(reply_parts),
        "safety_notes": build_safety_notes(intent, urgency, bool(context_summary)),
        "recommended_next_step": recommended_next_step,
        "tone": tone,
    }


def generate_response(review_text: str, labels: dict[str, str] | None = None) -> str:
    """Compatibility wrapper returning only the generated reply text."""
    labels = labels or {}
    response = generate_support_response(
        message=review_text,
        predicted_intent=labels.get("intent", labels.get("intent_label", "other")),
        predicted_sentiment=labels.get("sentiment", labels.get("sentiment_label", "unknown")),
        predicted_urgency=labels.get("urgency", labels.get("urgency_label", "low")),
    )
    return response["reply"]


def create_demo_examples(output_path: str | Path = DEFAULT_EXAMPLES_PATH) -> Path:
    """Create response generation examples for every supported intent."""
    examples = []
    for case in DEMO_CASES:
        generated = generate_support_response(**case)
        examples.append({**case, "response": generated})

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(examples, file, indent=2)
    logger.info("Saved response generation examples to %s", path)
    return path


def parse_args(args: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse response generator CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate safe customer-support responses.")
    parser.add_argument("--message", type=str, default="The product broke after two days and I want a refund.")
    parser.add_argument("--intent", type=str, default="refund_return", choices=sorted(SUPPORTED_INTENTS))
    parser.add_argument("--sentiment", type=str, default="negative")
    parser.add_argument("--urgency", type=str, default="high", choices=sorted(SUPPORTED_URGENCIES))
    parser.add_argument("--examples-output-path", type=Path, default=DEFAULT_EXAMPLES_PATH)
    return parser.parse_args(args)


def main(args: Iterable[str] | None = None) -> int:
    """Run a response-generation demo from the command line."""
    configure_logging()
    parsed_args = parse_args(args)

    try:
        response = generate_support_response(
            message=parsed_args.message,
            predicted_intent=parsed_args.intent,
            predicted_sentiment=parsed_args.sentiment,
            predicted_urgency=parsed_args.urgency,
        )
        print(json.dumps(response, indent=2))
        create_demo_examples(parsed_args.examples_output_path)
    except Exception:
        logger.exception("Response generation command failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
