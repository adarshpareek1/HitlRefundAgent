"""Interactive CLI for the Customer Support Triage & Refund Agent.

Run from the project root:
    python -m src.main
"""

from __future__ import annotations

import sys
import uuid
from typing import Any, Optional

from langgraph.types import Command

from data.seed_db import seed_database

from .config import DB_PATH
from .graph import build_graph, llm_backend_label, new_state

EXIT_COMMANDS = {"quit", "exit", "q"}


def _print_banner() -> None:
    print("=" * 64)
    print(" Customer Support Triage & Refund Agent (Human-in-the-Loop)")
    print("=" * 64)
    print(f"LLM backend: {llm_backend_label()}")
    print("Type a customer ticket and press Enter. Type 'quit' or 'exit' to stop.")


def ensure_database() -> None:
    """Auto-seed the SQLite database on first run."""
    if not DB_PATH.exists():
        print(f"\nDatabase not found at {DB_PATH}. Seeding sample data now...")
        target = seed_database()
        print(f"Seeded sample database at {target}.\n")


def _extract_interrupt(graph: Any, config: dict[str, Any], result: Any) -> Optional[Any]:
    """Return the interrupt payload whether it is on the result or checkpoint."""
    if isinstance(result, dict):
        interrupts = result.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            return getattr(first, "value", first)

    snapshot = graph.get_state(config)
    if snapshot and getattr(snapshot, "interrupts", None):
        first = snapshot.interrupts[0]
        return getattr(first, "value", first)
    return None


def _render_approval(payload: Any) -> None:
    data: dict[str, Any] = payload if isinstance(payload, dict) else {"reason": str(payload)}
    confidence = float(data.get("confidence") or 0.0)
    order = data.get("order")

    print()
    print("=== HUMAN APPROVAL REQUIRED ===")
    print(f"Ticket: {data.get('ticket', '')}")
    print(f"Intent: {data.get('intent')} (confidence: {confidence:.2f})")
    print(f"Reason: {data.get('reason', '')}")
    if isinstance(order, dict):
        print(f"Order ID: {order.get('order_id')}")
        print(f"Customer: {order.get('customer_name')} <{order.get('customer_email')}>")
        print(f"Item: {order.get('item_name')}")
        print(f"Amount: ${float(order.get('amount') or 0.0):.2f}")
        print(f"Status: {order.get('status')}")
        eligible = "Yes" if int(order.get("return_eligible") or 0) == 1 else "No"
        print(f"Return Eligibility: {eligible}")
    print(f"Proposed action: {data.get('proposed_action', '')}")


def _ask_for_decision(approval_type: str) -> tuple[str, str]:
    prompt = (
        "Approve refund? (y/n): "
        if approval_type == "refund"
        else "Approve escalation? (y/n): "
    )

    decision: Optional[str] = None
    while decision is None:
        try:
            raw = input(prompt)
        except EOFError:
            print()
            return "rejected", "No reviewer response was recorded because input closed."
        answer = raw.strip().lower()
        if answer in {"y", "yes"}:
            decision = "approved"
        elif answer in {"n", "no"}:
            decision = "rejected"
        else:
            print("Please enter 'y' or 'n'.")

    try:
        note = input("Reviewer note (optional): ").strip()
    except EOFError:
        note = ""
    return decision, note


def _refund_summary(values: dict[str, Any]) -> str:
    intent = values.get("intent")
    if intent != "refund_request":
        return "N/A"

    order = values.get("order_data")
    decision = values.get("human_decision")
    error = values.get("error_message")

    if decision in {"approved", "rejected"}:
        if order is None:
            return (
                f"not applicable - human review covered escalation ({decision}); "
                "no order was available to process a refund"
            )
        if error:
            return f"{decision} by reviewer, but recording the decision failed ({error})"
        status = order.get("status")
        if decision == "approved":
            return (
                "approved - refund recorded in refund_logs; "
                f"order status is now '{status}'"
            )
        return (
            "rejected - rejection recorded in refund_logs; "
            f"order status unchanged ('{status}')"
        )

    if order is None:
        return "not routed for human approval (no order found; no refund issued)"
    return (
        "not routed for human approval "
        "(order is not eligible for a refund; no refund issued)"
    )


def _print_result(values: dict[str, Any], thread_id: str) -> None:
    print()
    print("--- Final Reply ---")
    print(values.get("final_reply") or values.get("draft_reply") or "(no reply generated)")
    print("-------------------")
    print("Path summary:")
    print(f"  Thread ID: {thread_id}")
    confidence = float(values.get("confidence") or 0.0)
    print(f"  Intent: {values.get('intent')} (confidence {confidence:.2f})")

    order = values.get("order_data")
    if isinstance(order, dict):
        extra = order.get("other_order_ids")
        suffix = f"; other orders: {', '.join(extra)}" if extra else ""
        print(f"  Order Found: Yes ({order.get('order_id')}{suffix})")
    else:
        print("  Order Found: No")

    requires_human = bool(values.get("requires_human_approval"))
    print(f"  Human Approval Required: {'Yes' if requires_human else 'No'}")
    if requires_human:
        decision = values.get("human_decision")
        note = values.get("human_note")
        line = f"  Human Decision: {decision}"
        if note:
            line += f" (note: {note})"
        print(line)

    print(f"  Refund Decision: {_refund_summary(values)}")
    if values.get("error_message"):
        print(f"  Error/Note: {values.get('error_message')}")


def main() -> None:
    try:
        _print_banner()
        ensure_database()
        graph = build_graph()

        while True:
            print()
            try:
                ticket = input("Customer ticket> ").strip()
            except EOFError:
                print("\nGoodbye!")
                break

            if not ticket:
                continue
            if ticket.lower() in EXIT_COMMANDS:
                print("Goodbye!")
                break

            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}

            result = graph.invoke(new_state(ticket), config=config)
            payload = _extract_interrupt(graph, config, result)

            if payload is not None:
                _render_approval(payload)
                approval_type = str(
                    payload.get("approval_type", "refund") if isinstance(payload, dict) else "refund"
                )
                decision, note = _ask_for_decision(approval_type)
                result = graph.invoke(
                    Command(resume={"decision": decision, "note": note}),
                    config=config,
                )
                snapshot = graph.get_state(config)
                values = dict(snapshot.values) if snapshot and snapshot.values else dict(result)
            else:
                values = dict(result)

            _print_result(values, thread_id)
    except KeyboardInterrupt:
        print("\n\nInterrupted. Goodbye!")
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        print(f"\nUnexpected error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
