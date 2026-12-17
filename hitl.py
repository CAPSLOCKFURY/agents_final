"""Human-in-the-Loop (HITL) approval workflow for the risky MCP tool process_booking_refund.

Uses LangGraph interrupt() + Command(resume=...) with AsyncSqliteSaver persistence
to demonstrate approve, reject, and edit operator decisions.
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from config import DB_PATH, MCP_SERVER_PATH, ainvoke_with_fallback, get_candidate_llms, get_llm
from guardrails import check_input_guardrail, check_tool_guardrail, redact_output_pii


class RefundProposal(BaseModel):
    """Structured refund request prepared before human approval."""

    booking_id: str = Field(description="Booking identifier (e.g. BK-2001).")
    amount_eur: float = Field(ge=0, description="Proposed refund amount in EUR (>= 0).")
    reason: str = Field(description="Concise refund reason.")
    summary: str = Field(description="Brief analysis of eligibility in Ukrainian.")


class HITLRefundState(TypedDict, total=False):
    """Persisted state for the HITL refund workflow."""

    user_query: str
    booking_id: str
    days_before_checkin: int
    booking_data: dict[str, Any]
    policy_data: dict[str, Any]
    proposal: dict[str, Any]
    hitl_decision: dict[str, Any]
    mcp_refund_result: dict[str, Any]
    final_response: str
    blocked: bool


def _normalize_mcp_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = [
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in raw
        ]
        return "\n".join(parts)
    return json.dumps(raw, ensure_ascii=False)


async def load_mcp_tools_map() -> dict[str, Any]:
    """Connect to the custom FastMCP server over stdio and return tools indexed by name."""
    client = MultiServerMCPClient(
        {
            "travel_mcp": {
                "command": sys.executable,
                "args": [str(MCP_SERVER_PATH)],
                "transport": "stdio",
            }
        }
    )
    tools = await client.get_tools()
    return {t.name: t for t in tools}


def build_hitl_refund_graph(mcp_tools: dict[str, Any], checkpointer, llm=None):
    """Build a LangGraph workflow with interrupt() gating process_booking_refund."""
    if checkpointer is None:
        raise ValueError("HITL graph requires a persistent checkpointer (AsyncSqliteSaver).")

    model = llm or get_llm()
    proposal_llms = [m.with_structured_output(RefundProposal) for m in get_candidate_llms(model)]

    async def analyze_request_node(state: HITLRefundState) -> dict[str, Any]:
        query = state["user_query"]
        guard = check_input_guardrail(query)
        if not guard.allowed:
            return {
                "blocked": True,
                "final_response": f"Запит відхилено: {guard.reason}",
            }

        booking_id = state["booking_id"]
        days_before = state.get("days_before_checkin", 7)

        # Validate & call safe MCP read tools via Tool Guardrail
        for tname, targs in (
            ("get_booking_details", {"booking_id": booking_id}),
            ("check_refund_policy", {"booking_id": booking_id, "days_before_checkin": days_before}),
        ):
            tg = check_tool_guardrail("billing", tname, targs)
            if not tg.allowed:
                return {"blocked": True, "final_response": tg.reason}

        booking_raw = await mcp_tools["get_booking_details"].ainvoke({"booking_id": booking_id})
        policy_raw = await mcp_tools["check_refund_policy"].ainvoke(
            {"booking_id": booking_id, "days_before_checkin": days_before}
        )
        booking_data = json.loads(_normalize_mcp_text(booking_raw))
        policy_data = json.loads(_normalize_mcp_text(policy_raw))

        prompt = (
            "Ти — білінг-аналітик туристичної платформи. Сформуй заявку на повернення коштів "
            "строго на основі даних бронювання та політики повернення.\n"
            f"Запит клієнта: {query}\n"
            f"Дані бронювання (без PII): booking_id={booking_data.get('booking_id')}, "
            f"hotel={booking_data.get('hotel_name')}, total_eur={booking_data.get('total_eur')}\n"
            f"Політика повернення: {json.dumps(policy_data, ensure_ascii=False)}\n"
            "Встанови amount_eur рівним refundable_eur з політики (або total_eur, якщо клієнт просить виняток для оператора)."
        )
        proposal_obj: RefundProposal = await ainvoke_with_fallback(proposal_llms, prompt)
        return {
            "blocked": False,
            "booking_data": booking_data,
            "policy_data": policy_data,
            "proposal": proposal_obj.model_dump(),
        }

    def route_after_analyze(state: HITLRefundState) -> Literal["hitl_approval_gate", "__end__"]:
        if state.get("blocked"):
            return END
        return "hitl_approval_gate"

    async def hitl_approval_gate_node(state: HITLRefundState) -> dict[str, Any]:
        proposal = state["proposal"]
        proposed_args = {
            "booking_id": proposal["booking_id"],
            "amount_eur": proposal["amount_eur"],
            "reason": proposal["reason"],
        }

        # Pause graph execution and persist checkpoint in SQLite
        decision = interrupt(
            {
                "action": "process_booking_refund",
                "args": proposed_args,
                "policy": state.get("policy_data", {}),
                "message": (
                    f"HITL APPROVAL REQUIRED for MCP tool `process_booking_refund`:\n"
                    f"  booking_id={proposed_args['booking_id']}, "
                    f"amount_eur={proposed_args['amount_eur']}, "
                    f"reason={proposed_args['reason']}\n"
                    "Expected decision: {'action': 'approve'|'reject'|'edit', ...}"
                ),
            }
        )

        action = decision.get("action", "reject") if isinstance(decision, dict) else "reject"
        approved_by = str(decision.get("approved_by", "operator_anna")) if isinstance(decision, dict) else "operator"

        if action == "approve":
            final_args = {**proposed_args, "approved_by": approved_by}
            tg = check_tool_guardrail("billing", "process_booking_refund", final_args)
            if not tg.allowed:
                return {
                    "hitl_decision": decision,
                    "mcp_refund_result": {"status": "blocked", "error": tg.reason},
                    "final_response": f"[BLOCKED BY TOOL GUARDRAIL] {tg.reason}",
                }
            raw_res = await mcp_tools["process_booking_refund"].ainvoke(final_args)
            res_data = json.loads(_normalize_mcp_text(raw_res))
            raw_msg = (
                f"[HITL APPROVED by {approved_by}] Повернення для {res_data.get('booking_id')} "
                f"на суму {res_data.get('amount_eur')} EUR виконано. "
                f"Транзакція: {res_data.get('transaction_id')}."
            )
            return {
                "hitl_decision": decision,
                "mcp_refund_result": res_data,
                "final_response": redact_output_pii(raw_msg).sanitized_text,
            }

        if action == "edit":
            edited_patch = decision.get("edited_args") or decision.get("args") or {}
            final_args = {**proposed_args, **edited_patch, "approved_by": approved_by}
            tg = check_tool_guardrail("billing", "process_booking_refund", final_args)
            if not tg.allowed:
                return {
                    "hitl_decision": decision,
                    "mcp_refund_result": {"status": "blocked", "error": tg.reason},
                    "final_response": f"[BLOCKED BY TOOL GUARDRAIL] {tg.reason}",
                }
            raw_res = await mcp_tools["process_booking_refund"].ainvoke(final_args)
            res_data = json.loads(_normalize_mcp_text(raw_res))
            raw_msg = (
                f"[HITL EDITED by {approved_by}] Оператор змінив параметри "
                f"(amount_eur: {proposed_args['amount_eur']} -> {final_args['amount_eur']}). "
                f"Повернення для {res_data.get('booking_id')} виконано. "
                f"Транзакція: {res_data.get('transaction_id')}."
            )
            return {
                "hitl_decision": decision,
                "mcp_refund_result": res_data,
                "final_response": redact_output_pii(raw_msg).sanitized_text,
            }

        reason = decision.get("reason", "Відхилено оператором") if isinstance(decision, dict) else "Відхилено"
        raw_msg = (
            f"[HITL REJECTED by {approved_by}] Повернення коштів для {proposed_args['booking_id']} "
            f"скасовано. Причина: {reason}. MCP tool `process_booking_refund` НЕ викликався."
        )
        return {
            "hitl_decision": decision,
            "mcp_refund_result": {"status": "rejected_by_human", "reason": reason},
            "final_response": redact_output_pii(raw_msg).sanitized_text,
        }

    builder = StateGraph(HITLRefundState)
    builder.add_node("analyze_request", analyze_request_node)
    builder.add_node("hitl_approval_gate", hitl_approval_gate_node)

    builder.add_edge(START, "analyze_request")
    builder.add_conditional_edges(
        "analyze_request",
        route_after_analyze,
        {"hitl_approval_gate": "hitl_approval_gate", END: END},
    )
    builder.add_edge("hitl_approval_gate", END)

    return builder.compile(checkpointer=checkpointer)


async def demo_hitl_scenarios(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Run all 3 HITL scenarios (approve, reject, edit) on the risky MCP refund tool."""
    target_db = str(db_path or DB_PATH)
    mcp_tools = await load_mcp_tools_map()

    scenarios = [
        {
            "scenario": "approve",
            "booking_id": "BK-2001",
            "days_before_checkin": 10,
            "user_query": "Хочу скасувати бронювання BK-2001 за 10 днів до заїзду та повернути кошти.",
            "decision": {
                "action": "approve",
                "approved_by": "operator_olena",
                "comment": "Full 100% refund confirmed per policy.",
            },
        },
        {
            "scenario": "reject",
            "booking_id": "BK-2002",
            "days_before_checkin": 1,
            "user_query": "Прошу повернути кошти за бронювання BK-2002, заїзд завтра.",
            "decision": {
                "action": "reject",
                "approved_by": "operator_olena",
                "reason": "До заїзду менше 48 годин — повернення не дозволено політикою.",
            },
        },
        {
            "scenario": "edit",
            "booking_id": "BK-2002",
            "days_before_checkin": 5,
            "user_query": "Скасуйте бронювання BK-2002 за 5 днів до заїзду та поверніть повну суму.",
            "decision": {
                "action": "edit",
                "approved_by": "operator_taras",
                "edited_args": {
                    "amount_eur": 350.0,
                    "reason": "Часткове повернення після утримання сервісного збору 38.50 EUR.",
                },
            },
        },
    ]

    results: list[dict[str, Any]] = []
    async with AsyncSqliteSaver.from_conn_string(target_db) as saver:
        graph = build_hitl_refund_graph(mcp_tools=mcp_tools, checkpointer=saver)

        for item in scenarios:
            thread_id = f"hitl-{item['scenario']}-{uuid.uuid4().hex[:6]}"
            cfg = {"configurable": {"thread_id": thread_id}}

            # Step 1: Invoke until interrupt() pauses execution and checkpoints state to SQLite
            paused = await graph.ainvoke(
                {
                    "user_query": item["user_query"],
                    "booking_id": item["booking_id"],
                    "days_before_checkin": item["days_before_checkin"],
                },
                config=cfg,
            )
            snapshot = await graph.aget_state(cfg)
            interrupt_info = paused.get("__interrupt__", [])
            interrupt_payload = interrupt_info[0].value if interrupt_info else {}

            # Step 2: Resume from SQLite checkpoint with operator decision
            resumed = await graph.ainvoke(Command(resume=item["decision"]), config=cfg)

            record = {
                "scenario": item["scenario"],
                "thread_id": thread_id,
                "paused_next_nodes": list(snapshot.next),
                "interrupt_action": interrupt_payload.get("action"),
                "proposed_args": interrupt_payload.get("args"),
                "operator_decision": item["decision"],
                "mcp_refund_result": resumed.get("mcp_refund_result"),
                "final_response": resumed.get("final_response"),
            }
            results.append(record)
            print(f"\n--- HITL Scenario: {item['scenario'].upper()} (thread={thread_id}) ---")
            print(f"Paused at checkpoint nodes: {record['paused_next_nodes']}")
            print(f"Proposed MCP args: {record['proposed_args']}")
            print(f"Final response: {record['final_response']}")

    return results


if __name__ == "__main__":
    asyncio.run(demo_hitl_scenarios())
