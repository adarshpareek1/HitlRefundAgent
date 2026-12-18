"""Evaluate intent classification and HITL routing without mutating the real DB.

Usage (from the project root):
    python evals/run_evals.py

Each case is run through the same ``classify_ticket`` node, order lookup, and
pure routing functions used by the LangGraph graph. The graph is never resumed
at ``human_approval_node`` and ``execute_refund`` is never called, so no refund
can be written. Lookups run against an isolated temporary copy of the seed DB.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.seed_db import seed_database  # noqa: E402
from src import db  # noqa: E402
from src.graph import (  # noqa: E402
    classify_ticket,
    llm_backend_label,
    lookup_order,
    new_state,
    route_after_classify,
    route_after_lookup,
)

CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    category: str
    ticket: str
    expected_intent: str
    expected_human_approval: bool
    notes: str = ""


def load_cases(path: Path = CASES_PATH) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("test_cases.json must contain a JSON list of test cases.")
    return [EvalCase.model_validate(item) for item in raw]


def evaluate_case(case: EvalCase) -> dict[str, Any]:
    """Run one ticket through classify + routing (no human resume, no DB write)."""
    state = new_state(case.ticket)
    state.update(classify_ticket(state))

    route = route_after_classify(state)
    if route == "lookup_order":
        state.update(lookup_order(state))
        route = route_after_lookup(state)

    requires_human = route == "human_approval_node"
    actual_intent = state.get("intent")
    order = state.get("order_data")

    return {
        "id": case.id,
        "category": case.category,
        "ticket": case.ticket,
        "expected_intent": case.expected_intent,
        "actual_intent": actual_intent,
        "intent_ok": actual_intent == case.expected_intent,
        "expected_human_approval": case.expected_human_approval,
        "actual_human_approval": requires_human,
        "routing_ok": requires_human == case.expected_human_approval,
        "route": route,
        "order_id": state.get("order_id"),
        "order_found": order is not None,
    }


def main() -> int:
    cases = load_cases()
    if not cases:
        print("No test cases found.")
        return 1

    results: list[dict[str, Any]] = []
    original_db_path = db.DB_PATH

    with tempfile.TemporaryDirectory(prefix="triage-evals-") as tmp_dir:
        temp_db = Path(tmp_dir) / "orders.db"
        seed_database(temp_db)
        db.DB_PATH = temp_db
        try:
            for case in cases:
                results.append(evaluate_case(case))
        finally:
            db.DB_PATH = original_db_path

    total = len(results)
    intent_correct = sum(1 for r in results if r["intent_ok"])
    routing_correct = sum(1 for r in results if r["routing_ok"])
    intent_acc = (intent_correct / total) * 100.0
    routing_acc = (routing_correct / total) * 100.0
    failures = [r for r in results if not r["intent_ok"] or not r["routing_ok"]]

    print("=" * 66)
    print(" Support Triage Agent - Evaluation Suite")
    print("=" * 66)
    print(f"Classifier backend : {llm_backend_label()}")
    print(f"Test cases         : {total}")
    print("Evaluation DB      : isolated temporary seed copy (data/orders.db untouched)")
    print()
    print(
        f"Intent Classification Accuracy     : {intent_acc:.1f}% "
        f"({intent_correct}/{total})"
    )
    print(
        f"Human-in-the-Loop Routing Accuracy : {routing_acc:.1f}% "
        f"({routing_correct}/{total})"
    )
    print()

    if failures:
        print(f"Failures ({len(failures)}):")
        for item in failures:
            print(f"  - [{item['id']}] ({item['category']}) {item['ticket']}")
            if not item["intent_ok"]:
                print(
                    f"      Intent: expected '{item['expected_intent']}', "
                    f"got '{item['actual_intent']}'"
                )
            if not item["routing_ok"]:
                print(
                    f"      Human approval: expected {item['expected_human_approval']}, "
                    f"got {item['actual_human_approval']}"
                )
            print(
                f"      Route: {item['route']} | order_id={item['order_id']} | "
                f"order_found={item['order_found']}"
            )
    else:
        print("Failures: none - all cases matched expected intent and HITL routing.")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
