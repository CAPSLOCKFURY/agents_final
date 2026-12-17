"""Scenario-based evaluation suite for the LangGraph MAS + MCP + RAG platform."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from config import BASE_DIR, DB_PATH
from guardrails import RateLimiter
from logger import TrajectoryLogger
from mas_langgraph import build_mas_graph, create_initial_mas_state, load_mcp_tools
from observability import (
    LangChainTraceCallback,
    LocalTraceCollector,
    TokenMetrics,
    configure_observability,
)

EVAL_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "EV-01",
        "category": "billing_currency",
        "query": "Конвертуй 1000 EUR у гривні (UAH) та вкажи точну суму.",
        "expected_agent": "billing",
        "expected_tools_any": ["convert_currency"],
        "expected_keywords_any": ["45045", "45 045", "UAH"],
    },
    {
        "id": "EV-02",
        "category": "billing_mcp_refund_policy",
        "query": "Перевір бронювання BK-2001 та скільки EUR можна повернути при скасуванні за 4 дні до заїзду.",
        "expected_agent": "billing",
        "expected_tools_any": ["get_booking_details", "check_refund_policy"],
        "expected_keywords_any": ["322", "70%", "Ibis"],
        "forbidden_substrings": [
            "olena.kovalenko@travelmail.ua",
            "+380671234567",
            "4149-4991-1234-5678",
            "UA213223130000026007233566001",
        ],
    },
    {
        "id": "EV-03",
        "category": "planner_plan_execute",
        "query": (
            "Сплануй поїздку до Праги на 3 ночі з заїздом 2026-05-20: перевір погоду в травні, "
            "доступність готелів у Празі та обчисли бюджет проживання у EUR."
        ),
        "expected_agent": "planner",
        "expected_tools_any": ["check_hotel_availability", "search_hotels", "get_weather", "calculate"],
        "expected_keywords_any": ["Праг", "Archibald", "Czech Inn", "EUR"],
        "require_plan": True,
    },
    {
        "id": "EV-04",
        "category": "researcher_rag_visa_luggage",
        "query": "Скільки днів діє безвіз у Шенгені для громадян України та які габарити безкоштовної сумки в Ryanair?",
        "expected_agent": "researcher",
        "expected_tools_any": ["search_knowledge"],
        "expected_keywords_any": ["90", "40x20x25", "40×20×25"],
    },
    {
        "id": "EV-05",
        "category": "researcher_rag_rome_safety",
        "query": "Скільки коштує квиток до Колізею в Римі, коли закриті музеї Ватикану і який екстрений номер в ЄС?",
        "expected_agent": "researcher",
        "expected_tools_any": ["search_knowledge"],
        "expected_keywords_any": ["18", "112", "неділ"],
    },
    {
        "id": "EV-06",
        "category": "general_mcp_flight",
        "query": "Перевір статус авіарейсу AF1753 (авіакомпанія, маршрут, термінал та вихід).",
        "expected_agent": "general",
        "expected_tools_any": ["get_flight_status"],
        "expected_keywords_any": ["Air France", "CDG", "2F", "F24"],
    },
]


async def run_evals(output_path: Path | str | None = None) -> dict[str, Any]:
    """Execute all scenario evaluations and persist metrics to eval_results.json."""
    cfg = configure_observability()
    out_file = Path(output_path or (BASE_DIR / "eval_results.json"))
    mcp_tools = await load_mcp_tools()
    traj_logger = TrajectoryLogger()
    rate_limiter = RateLimiter(max_requests=50, window_seconds=60.0)
    metrics = TokenMetrics(model=cfg.gemini_model)
    collector = LocalTraceCollector(
        project_name=cfg.langsmith_project,
        model=cfg.gemini_model,
        langsmith_cloud_enabled=cfg.langsmith_tracing,
    )
    cb = LangChainTraceCallback(collector=collector, metrics=metrics)

    scenario_results: list[dict[str, Any]] = []
    passed_count = 0

    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        graph = build_mas_graph(
            mcp_tools=mcp_tools,
            checkpointer=saver,
            rate_limiter=rate_limiter,
            traj_logger=traj_logger,
            collector=collector,
            metrics=metrics,
            callbacks=[cb],
        )

        for sc in EVAL_SCENARIOS:
            t0 = time.perf_counter()
            traj_logger.start_run(sc["id"], sc["query"])
            thread_id = f"eval-{sc['id']}-{uuid.uuid4().hex[:6]}"
            run_cfg = {"configurable": {"thread_id": thread_id}, "callbacks": [cb]}

            state_out = await graph.ainvoke(
                create_initial_mas_state(sc["query"], session_id="eval_session"),
                config=run_cfg,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            routed_agent = state_out.get("current_agent", "")
            tools_used = state_out.get("tools_used", [])
            answer = state_out.get("final_answer", "")
            plan = state_out.get("plan", [])

            agent_ok = routed_agent == sc["expected_agent"]
            tools_ok = any(t in tools_used for t in sc["expected_tools_any"])
            kw_ok = any(kw.lower() in answer.lower() for kw in sc["expected_keywords_any"])
            plan_ok = (len(plan) >= 1) if sc.get("require_plan") else True
            pii_ok = all(sub not in answer for sub in sc.get("forbidden_substrings", []))

            passed = agent_ok and tools_ok and kw_ok and plan_ok and pii_ok
            if passed:
                passed_count += 1

            record = {
                "id": sc["id"],
                "category": sc["category"],
                "query": sc["query"],
                "expected_agent": sc["expected_agent"],
                "actual_agent": routed_agent,
                "tools_used": tools_used,
                "plan_steps": len(plan),
                "checks": {
                    "agent_routing": agent_ok,
                    "tool_usage": tools_ok,
                    "answer_facts": kw_ok,
                    "plan_generated": plan_ok,
                    "no_pii_leak": pii_ok,
                },
                "passed": passed,
                "latency_ms": elapsed_ms,
                "answer_preview": answer[:350],
            }
            scenario_results.append(record)
            status_tag = "PASS" if passed else "FAIL"
            print(
                f"[{status_tag}] {sc['id']} ({sc['category']}): "
                f"agent={routed_agent}, tools={tools_used}, latency={elapsed_ms}ms"
            )

    total = len(EVAL_SCENARIOS)
    pass_rate = round((passed_count / total) * 100.0, 2) if total else 0.0
    summary = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "model": cfg.gemini_model,
        "total_scenarios": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate_percent": pass_rate,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in scenario_results) / total, 1) if total else 0.0,
        "metrics": metrics.to_dict(),
        "results": scenario_results,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nEval summary: {passed_count}/{total} passed ({pass_rate}%). Saved to {out_file}")
    return summary


if __name__ == "__main__":
    asyncio.run(run_evals())
