"""Environment configuration, shared constants, and grounded company policies."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        return default
    return value if 0.0 < value <= 1.0 else default


def _env_key(name: str) -> Optional[str]:
    """Read an API key, treating obvious .env.example placeholders as unset."""
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your-") or value in {"...", "changeme"}:
        return None
    return value


def _env_db_path() -> Path:
    raw = os.getenv("DB_PATH", "").strip()
    if not raw:
        return PROJECT_ROOT / "data" / "orders.db"
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded once from environment variables / .env."""

    llm_provider: str
    llm_model: str
    openai_api_key: Optional[str]
    google_api_key: Optional[str]
    db_path: Path
    max_steps: int = 8
    confidence_threshold: float = 0.6

    @property
    def has_llm_credentials(self) -> bool:
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        if self.llm_provider == "google":
            return bool(self.google_api_key)
        return False


def load_settings() -> Settings:
    raw_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower() or "openai"
    if raw_provider in {"google", "gemini"}:
        provider = "google"
    else:
        provider = raw_provider

    default_model = "gemini-2.5-flash" if provider == "google" else "gpt-4o-mini"
    model = os.getenv("LLM_MODEL", "").strip() or default_model

    return Settings(
        llm_provider=provider,
        llm_model=model,
        openai_api_key=_env_key("OPENAI_API_KEY"),
        google_api_key=_env_key("GOOGLE_API_KEY") or _env_key("GEMINI_API_KEY"),
        db_path=_env_db_path(),
        max_steps=_env_int("MAX_STEPS", 8),
        confidence_threshold=_env_float("CONFIDENCE_THRESHOLD", 0.6),
    )


settings = load_settings()

# Convenient module-level constants (also exposed for readability).
MAX_STEPS: int = settings.max_steps
CONFIDENCE_THRESHOLD: float = settings.confidence_threshold
DB_PATH: Path = settings.db_path

# Single source of truth for policy facts the agent is allowed to state.
COMPANY_POLICIES: dict[str, object] = {
    "return_window_days": 30,
    "shipping": (
        "Standard shipping takes 3-5 business days after an order ships. "
        "Tracking details are emailed once an order ships."
    ),
    "returns": "Delivered items can be returned within 30 days of delivery.",
    "refund_timing": (
        "Approved refunds are sent to the original payment method within "
        "5-10 business days."
    ),
    "support_hours": "Customer support is available Monday-Friday, 9:00 AM-6:00 PM ET.",
}

POLICY_PROMPT_TEXT = "\n".join(f"- {key}: {value}" for key, value in COMPANY_POLICIES.items())
