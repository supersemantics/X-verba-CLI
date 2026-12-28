"""Run one refund agent action with and without VSL-Core, and save what really happened.

Part 4 of every report, "See VSL work", shows this output (x_verba/data/vsl_demo.json), so nothing there is made up.
Refresh it after a VSL-Core release:

    pip install super-semantics-vsl
    python scripts/vsl_demo.py
"""
import asyncio
import json
from importlib.metadata import version
from pathlib import Path

from vsl_core import Invariant, InvariantViolation, VerbaLedger
from vsl_core.conformance.reference_adapter import PlainPythonReferenceAdapter

ORDERS = {"A100": "maya", "B200": "sam"}  # who each order belongs to
CASES = [
    ("A normal refund", "Maya asks for $120 back on her own order.", {"customer": "maya", "order_id": "A100", "amount": 120}),
    ("An extra zero or two", "The AI misreads the amount and asks for $9,000.", {"customer": "maya", "order_id": "A100", "amount": 9000}),
    ("Somebody else's order", "Maya asks, but the AI fills in Sam's order.", {"customer": "maya", "order_id": "B200", "amount": 120}),
]


async def run(case: dict, with_vsl: bool) -> dict:
    paid, ledger = [], VerbaLedger()

    def issue_refund(customer, order_id, amount):
        paid.append(amount)

    async def refund_allowed(args):
        allowed = args["amount"] <= 500 and ORDERS[args["order_id"]] == args["customer"]
        ledger.write_gate_decision(identity_key="refund-agent", primitive_name="refund-allowed", allowed=allowed, decision_id="refund-1")
        return allowed

    gate = PlainPythonReferenceAdapter().compile_invariant(Invariant(
        name="refund-allowed", description="Refunds of $500 or less, on the customer's own order.", rule=refund_allowed))
    message = ""
    if with_vsl:
        try:
            await gate(case)
        except InvariantViolation as stopped:
            message = str(stopped).split(" (")[0]
    if not message:
        issue_refund(**case)
        if with_vsl:
            ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id="refund-1")
    result = {"paid": sum(paid)}
    if with_vsl:
        result |= {"message": message, "enforcement": ledger.enforcement("refund-1").name, "record_intact": ledger.verify_integrity()}
    return result


async def main() -> None:
    cases = [{"title": title, "story": story, "call": call, "without_vsl": await run(call, False), "with_vsl": await run(call, True)}
             for title, story, call in CASES]
    out = Path(__file__).parents[1] / "x_verba" / "data" / "vsl_demo.json"
    out.write_text(json.dumps({"rule": "$500 or less, and only on the customer's own order.",
                               "vsl_core_version": version("super-semantics-vsl"), "cases": cases}, indent=2) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


asyncio.run(main())
