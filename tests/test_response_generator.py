"""Tests for safe response generation."""

from src.response_generator import generate_support_response


def test_generate_support_response_returns_expected_dict() -> None:
    """Generated responses should include the public response fields."""
    response = generate_support_response("I need help.", "other", "neutral", "low")

    assert set(response) == {"reply", "safety_notes", "recommended_next_step", "tone"}
    assert isinstance(response["reply"], str)
    assert isinstance(response["safety_notes"], list)


def test_refund_return_response_does_not_promise_refund_approval() -> None:
    """Refund responses should recommend next steps without promising approval."""
    response = generate_support_response("I want a refund.", "refund_return", "negative", "high")

    assert "refund approval" not in response["reply"].lower()
    assert "approved" not in response["reply"].lower()
    assert "eligible" in response["reply"].lower()


def test_delivery_issue_response_does_not_invent_tracking_status() -> None:
    """Delivery responses should not invent a shipping status."""
    response = generate_support_response("My package is late.", "delivery_issue", "negative", "medium")

    assert "delivered today" not in response["reply"].lower()
    assert "tracking" in response["reply"].lower()


def test_product_quality_response_does_not_guarantee_replacement() -> None:
    """Product quality responses should not guarantee replacement."""
    response = generate_support_response("The item broke.", "product_quality", "negative", "high")

    assert "guarantee" not in response["reply"].lower()
    assert "replacement options" in response["reply"].lower()


def test_positive_feedback_response_thanks_customer() -> None:
    """Positive feedback should produce appreciative wording."""
    response = generate_support_response("I love this.", "positive_feedback", "positive", "low")

    assert "thank" in response["reply"].lower()
    assert "positive feedback" in response["reply"].lower()


def test_other_response_gives_generic_support_next_step() -> None:
    """Other intent should produce a generic support next step."""
    response = generate_support_response("Can someone help?", "other", "neutral", "low")

    assert "contact support" in response["recommended_next_step"].lower()
    assert "order" in response["recommended_next_step"].lower()
