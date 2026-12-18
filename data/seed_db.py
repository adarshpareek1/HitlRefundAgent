"""Create and populate data/orders.db with realistic mock orders.

Usage (from the project root):
    python data/seed_db.py
    python data/seed_db.py --db path/to/other.db
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH  # noqa: E402

SCHEMA = """
DROP TABLE IF EXISTS refund_logs;
DROP TABLE IF EXISTS orders;

CREATE TABLE orders (
    order_id        TEXT PRIMARY KEY,
    customer_name   TEXT NOT NULL,
    customer_email  TEXT NOT NULL,
    item_name       TEXT NOT NULL,
    amount          REAL NOT NULL,
    status          TEXT NOT NULL CHECK (
        status IN ('delivered', 'shipped', 'processing', 'refunded', 'cancelled')
    ),
    order_date      TEXT NOT NULL,
    return_eligible INTEGER NOT NULL CHECK (return_eligible IN (0, 1))
);

CREATE TABLE refund_logs (
    log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id        TEXT NOT NULL,
    amount          REAL NOT NULL,
    reason          TEXT NOT NULL,
    decision        TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
    reviewer_note   TEXT NOT NULL DEFAULT '',
    timestamp       TEXT NOT NULL
);
"""

# (order_id, customer_name, customer_email, item_name, amount, status, order_date, return_eligible)
ORDERS: list[tuple[object, ...]] = [
    (
        "ORD-1001",
        "Alice Johnson",
        "alice.johnson@example.com",
        "Wireless Noise-Cancelling Headphones",
        129.99,
        "delivered",
        "2026-12-01",
        1,
    ),
    (
        "ORD-1002",
        "Marcus Lee",
        "marcus.lee@example.com",
        "Leather Weekend Bag",
        189.50,
        "delivered",
        "2026-08-15",
        0,
    ),
    (
        "ORD-1003",
        "Priya Patel",
        "priya.patel@example.com",
        "Smart Fitness Watch",
        99.00,
        "shipped",
        "2026-12-15",
        0,
    ),
    (
        "ORD-1004",
        "Daniel Kim",
        "daniel.kim@example.com",
        "Mechanical Keyboard",
        79.99,
        "refunded",
        "2026-10-20",
        0,
    ),
    (
        "ORD-1005",
        "Emma Wilson",
        "emma.wilson@example.com",
        "Espresso Coffee Machine",
        249.00,
        "processing",
        "2026-12-17",
        0,
    ),
    (
        "ORD-1006",
        "Liam O'Brien",
        "liam.obrien@example.com",
        "Cast Iron Skillet",
        59.99,
        "delivered",
        "2026-11-25",
        1,
    ),
    (
        "ORD-1007",
        "Ava Thompson",
        "ava.thompson@example.com",
        "Yoga Mat",
        45.00,
        "cancelled",
        "2026-12-05",
        0,
    ),
    (
        "ORD-1008",
        "Noah Garcia",
        "noah.garcia@example.com",
        "Portable Bluetooth Speaker",
        119.00,
        "shipped",
        "2026-12-16",
        0,
    ),
    (
        "ORD-1009",
        "Mia Chen",
        "mia.chen@example.com",
        "Ceramic Dinnerware Set",
        159.99,
        "delivered",
        "2026-09-30",
        0,
    ),
    (
        "ORD-1010",
        "Oliver Smith",
        "oliver.smith@example.com",
        "Canvas Backpack",
        39.95,
        "delivered",
        "2026-12-10",
        1,
    ),
]

# One historical log entry explaining why ORD-1004 is already refunded.
# (order_id, amount, reason, decision, reviewer_note, timestamp)
REFUND_LOGS: list[tuple[object, ...]] = [
    (
        "ORD-1004",
        79.99,
        "Customer reported the item arrived damaged; refund approved after photo verification.",
        "approved",
        "Verified damage with customer photos.",
        "2026-10-24T14:30:00+00:00",
    ),
]


def seed_database(db_path: Path | str | None = None) -> Path:
    """Drop, recreate, and seed the database at ``db_path`` (or ``DB_PATH``)."""
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    try:
        with conn:
            conn.executescript(SCHEMA)
            conn.executemany(
                "INSERT INTO orders (order_id, customer_name, customer_email, "
                "item_name, amount, status, order_date, return_eligible) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ORDERS,
            )
            conn.executemany(
                "INSERT INTO refund_logs (order_id, amount, reason, decision, "
                "reviewer_note, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                REFUND_LOGS,
            )
    finally:
        conn.close()
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize the support agent SQLite database with mock orders."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional path to the database file (defaults to data/orders.db).",
    )
    args = parser.parse_args()

    target = seed_database(args.db)
    print(
        f"Seeded database at {target} "
        f"({len(ORDERS)} orders, {len(REFUND_LOGS)} refund log entry)."
    )


if __name__ == "__main__":
    main()
