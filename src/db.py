"""Safe, parameterized SQLite tool functions.

The LLM never receives direct access to this module. Only deterministic graph
nodes call these functions, and every query uses ``?`` placeholders.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Optional

from .config import settings

logger = logging.getLogger(__name__)

# Kept as a module attribute so tests and the eval runner can point at an
# isolated copy of the database without touching data/orders.db.
DB_PATH = settings.db_path

_ORDER_COLUMNS = (
    "order_id, customer_name, customer_email, item_name, amount, status, "
    "order_date, return_eligible"
)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_order(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "order_id": row["order_id"],
        "customer_name": row["customer_name"],
        "customer_email": row["customer_email"],
        "item_name": row["item_name"],
        "amount": float(row["amount"]),
        "status": row["status"],
        "order_date": row["order_date"],
        "return_eligible": int(row["return_eligible"]),
    }


def get_order_by_id(order_id: str) -> Optional[dict[str, Any]]:
    """Return one order by ID, or None if missing / on database error."""
    if not isinstance(order_id, str) or not order_id.strip():
        return None

    normalized = order_id.strip().upper()
    try:
        with closing(_connect()) as conn:
            row = conn.execute(
                f"SELECT {_ORDER_COLUMNS} FROM orders WHERE order_id = ?",
                (normalized,),
            ).fetchone()
        return _row_to_order(row) if row is not None else None
    except sqlite3.Error as exc:
        logger.error("get_order_by_id failed for %r: %s", order_id, exc)
        return None


def get_orders_by_email(email: str) -> list[dict[str, Any]]:
    """Return all orders for an email address, newest first."""
    if not isinstance(email, str) or not email.strip():
        return []

    try:
        with closing(_connect()) as conn:
            rows = conn.execute(
                f"SELECT {_ORDER_COLUMNS} FROM orders "
                "WHERE lower(customer_email) = lower(?) "
                "ORDER BY order_date DESC, order_id DESC",
                (email.strip(),),
            ).fetchall()
        return [_row_to_order(row) for row in rows]
    except sqlite3.Error as exc:
        logger.error("get_orders_by_email failed for %r: %s", email, exc)
        return []


def record_refund_decision(
    order_id: str,
    amount: float,
    reason: str,
    decision: str,
    reviewer_note: str = "",
) -> dict[str, Any]:
    """Log a human refund decision and apply it atomically.

    The order status is changed to ``'refunded'`` only when ``decision`` is
    ``'approved'``. A rejection leaves ``orders.status`` untouched. Both
    outcomes are written to ``refund_logs``.

    Always returns a structured result; SQLite errors are captured in ``error``.
    """
    normalized_id = order_id.strip().upper() if isinstance(order_id, str) else ""
    result: dict[str, Any] = {
        "ok": False,
        "order_id": normalized_id,
        "decision": decision,
        "amount": amount,
        "refund_processed": False,
        "order_status_after": None,
        "log_id": None,
        "timestamp": None,
        "error": None,
    }

    if decision not in {"approved", "rejected"}:
        result["error"] = f"Invalid refund decision: {decision!r}"
        return result
    if not normalized_id:
        result["error"] = "Order ID is required to record a refund decision."
        return result

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    try:
        with closing(_connect()) as conn:
            with conn:  # transaction: commit on success, rollback on exception
                row = conn.execute(
                    "SELECT order_id, status FROM orders WHERE order_id = ?",
                    (normalized_id,),
                ).fetchone()
                if row is None:
                    result["error"] = f"Order not found: {normalized_id}"
                    return result

                current_status = str(row["status"])
                new_status = current_status
                refund_processed = False

                if decision == "approved":
                    if current_status == "refunded":
                        result["error"] = (
                            f"Order {normalized_id} has already been refunded."
                        )
                        return result
                    conn.execute(
                        "UPDATE orders SET status = 'refunded' WHERE order_id = ?",
                        (normalized_id,),
                    )
                    new_status = "refunded"
                    refund_processed = True

                cursor = conn.execute(
                    "INSERT INTO refund_logs "
                    "(order_id, amount, reason, decision, reviewer_note, timestamp) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        normalized_id,
                        float(amount),
                        str(reason),
                        decision,
                        str(reviewer_note or ""),
                        timestamp,
                    ),
                )

        result.update(
            {
                "ok": True,
                "refund_processed": refund_processed,
                "order_status_after": new_status,
                "log_id": cursor.lastrowid,
                "timestamp": timestamp,
            }
        )
        return result
    except sqlite3.Error as exc:
        logger.error("record_refund_decision failed for %r: %s", order_id, exc)
        result["error"] = f"Database error: {exc}"
        return result
