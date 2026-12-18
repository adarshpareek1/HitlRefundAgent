"""Pydantic models and regex helpers for classification, review, and graph state."""

from __future__ import annotations

import re
from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator

Intent = Literal["order_status", "refund_request", "general_faq", "escalation"]
HumanDecisionValue = Literal["approved", "rejected"]

ORDER_ID_PATTERN = re.compile(r"\bORD[- ]?(\d{3,6})\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_EMPTY_MARKERS = {"", "none", "null", "n/a", "na", "not provided", "unknown"}


def extract_order_id(text: str) -> Optional[str]:
    """Return the first order ID in the text normalized to ``ORD-####``."""
    match = ORDER_ID_PATTERN.search(text or "")
    return f"ORD-{match.group(1)}" if match else None


def extract_email(text: str) -> Optional[str]:
    """Return the first email address in the text, lower-cased."""
    match = EMAIL_PATTERN.search(text or "")
    return match.group(0).lower() if match else None


class TicketClassification(BaseModel):
    """Structured output produced by the classifier node."""

    intent: Intent = Field(
        description=(
            "One of: order_status (asking about an existing order's status or "
            "delivery), refund_request (asking for a refund, return, or money "
            "back), general_faq (policy, shipping, support-hours, greeting, or "
            "other general question), escalation (angry customer, complaint, "
            "conflicting/multiple requests, or anything ambiguous)."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Calibrated confidence from 0.0 to 1.0. Use below 0.6 when the "
            "request is ambiguous, conflicting, or unclear."
        ),
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Order ID mentioned in the ticket, e.g. 'ORD-1001'. Null if absent.",
    )
    customer_email: Optional[str] = Field(
        default=None,
        description="Customer email mentioned in the ticket. Null if absent.",
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: object) -> float:
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, number))

    @field_validator("order_id", mode="before")
    @classmethod
    def _normalize_order_id(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in _EMPTY_MARKERS:
            return None
        match = ORDER_ID_PATTERN.search(text)
        if match:
            return f"ORD-{match.group(1)}"
        digits = re.fullmatch(r"(\d{3,6})", text)
        if digits:
            return f"ORD-{digits.group(1)}"
        return text.upper()

    @field_validator("customer_email", mode="before")
    @classmethod
    def _normalize_email(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in _EMPTY_MARKERS:
            return None
        match = EMAIL_PATTERN.search(text)
        return match.group(0).lower() if match else None


class HumanReviewDecision(BaseModel):
    """Payload used to resume a paused graph after human review."""

    decision: HumanDecisionValue = Field(
        description="Human reviewer's decision: 'approved' or 'rejected'."
    )
    note: Optional[str] = Field(
        default=None,
        description="Optional reviewer note explaining or qualifying the decision.",
    )

    @field_validator("note", mode="before")
    @classmethod
    def _clean_note(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None


class SupportState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    ticket_text: str
    customer_email: Optional[str]
    order_id: Optional[str]
    intent: Optional[Intent]
    confidence: float
    order_data: Optional[dict]
    requires_human_approval: bool
    human_decision: Optional[HumanDecisionValue]
    human_note: Optional[str]
    draft_reply: Optional[str]
    final_reply: Optional[str]
    step_count: int
    error_message: Optional[str]
