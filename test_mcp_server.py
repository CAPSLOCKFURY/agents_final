"""Async unit and protocol tests for mcp_server.py (tools, resources, prompts)."""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = str(Path(__file__).resolve().parent / "mcp_server.py")


@asynccontextmanager
async def open_mcp_session():
    params = StdioServerParameters(command=sys.executable, args=[SERVER_SCRIPT])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


@pytest.mark.asyncio
async def test_list_tools_exposes_all_five_tools() -> None:
    async with open_mcp_session() as session:
        listed = await session.list_tools()
        names = {t.name for t in listed.tools}
        assert {
            "get_booking_details",
            "check_hotel_availability",
            "check_refund_policy",
            "get_flight_status",
            "process_booking_refund",
        }.issubset(names)


@pytest.mark.asyncio
async def test_call_get_booking_details_valid_and_invalid() -> None:
    async with open_mcp_session() as session:
        ok_res = await session.call_tool("get_booking_details", {"booking_id": "BK-2001"})
        data = json.loads(ok_res.content[0].text)
        assert data["booking_id"] == "BK-2001"
        assert data["city"] == "Париж"
        assert data["total_eur"] == 460.0

        bad_res = await session.call_tool("get_booking_details", {"booking_id": "INVALID"})
        bad_data = json.loads(bad_res.content[0].text)
        assert "error" in bad_data


@pytest.mark.asyncio
async def test_call_check_hotel_availability_and_validation() -> None:
    async with open_mcp_session() as session:
        res = await session.call_tool(
            "check_hotel_availability",
            {"city": "Paris", "check_in": "2026-05-15", "nights": 3},
        )
        payload = json.loads(res.content[0].text)
        assert payload["city"] == "париж"
        assert len(payload["available_hotels"]) >= 2
        assert payload["available_hotels"][0]["total_stay_eur"] > 0

        invalid = await session.call_tool(
            "check_hotel_availability",
            {"city": "Paris", "check_in": "15-05-2026", "nights": 3},
        )
        assert "error" in json.loads(invalid.content[0].text)


@pytest.mark.asyncio
async def test_call_check_refund_policy_tiers() -> None:
    async with open_mcp_session() as session:
        full = await session.call_tool(
            "check_refund_policy",
            {"booking_id": "BK-2001", "days_before_checkin": 10},
        )
        full_data = json.loads(full.content[0].text)
        assert full_data["eligible"] is True
        assert full_data["refund_percent"] == 100
        assert full_data["refundable_eur"] == 460.0

        partial = await session.call_tool(
            "check_refund_policy",
            {"booking_id": "BK-2001", "days_before_checkin": 4},
        )
        partial_data = json.loads(partial.content[0].text)
        assert partial_data["eligible"] is True
        assert partial_data["refund_percent"] == 70
        assert partial_data["refundable_eur"] == 322.0

        non_ref = await session.call_tool(
            "check_refund_policy",
            {"booking_id": "BK-2003", "days_before_checkin": 10},
        )
        assert json.loads(non_ref.content[0].text)["eligible"] is False


@pytest.mark.asyncio
async def test_call_get_flight_status() -> None:
    async with open_mcp_session() as session:
        res = await session.call_tool("get_flight_status", {"flight_number": "LH1491"})
        data = json.loads(res.content[0].text)
        assert data["airline"] == "Lufthansa"
        assert data["status"] == "delayed"
        assert data["delay_minutes"] == 35


@pytest.mark.asyncio
async def test_call_process_booking_refund_guards_and_execution() -> None:
    async with open_mcp_session() as session:
        ai_attempt = await session.call_tool(
            "process_booking_refund",
            {
                "booking_id": "BK-2001",
                "amount_eur": 300.0,
                "reason": "Change of plans",
                "approved_by": "ai",
            },
        )
        assert json.loads(ai_attempt.content[0].text)["status"] == "rejected"

        over_limit = await session.call_tool(
            "process_booking_refund",
            {
                "booking_id": "BK-2001",
                "amount_eur": 9999.0,
                "reason": "Change of plans",
                "approved_by": "operator_anna",
            },
        )
        assert json.loads(over_limit.content[0].text)["status"] == "rejected"

        approved = await session.call_tool(
            "process_booking_refund",
            {
                "booking_id": "BK-2001",
                "amount_eur": 322.0,
                "reason": "Cancelled 4 days before check-in",
                "approved_by": "operator_anna",
            },
        )
        ok_data = json.loads(approved.content[0].text)
        assert ok_data["status"] == "processed"
        assert ok_data["amount_eur"] == 322.0
        assert ok_data["approved_by"] == "operator_anna"
        assert ok_data["transaction_id"].startswith("RFND-2001-")


@pytest.mark.asyncio
async def test_list_and_read_resources() -> None:
    async with open_mcp_session() as session:
        resources = await session.list_resources()
        uris = {str(r.uri) for r in resources.resources}
        assert "travel://policies/refund" in uris
        assert "travel://guides/emergency" in uris

        refund_doc = await session.read_resource("travel://policies/refund")
        assert "100%" in refund_doc.contents[0].text

        emergency_doc = await session.read_resource("travel://guides/emergency")
        assert "112" in emergency_doc.contents[0].text


@pytest.mark.asyncio
async def test_list_and_get_prompts() -> None:
    async with open_mcp_session() as session:
        prompts = await session.list_prompts()
        prompt_names = {p.name for p in prompts.prompts}
        assert "travel_support_reply" in prompt_names
        assert "trip_itinerary_brief" in prompt_names

        rendered = await session.get_prompt(
            "travel_support_reply",
            arguments={
                "customer_name": "Олена",
                "booking_id": "BK-2001",
                "issue": "Запит на повернення коштів",
                "tone": "formal",
            },
        )
        msg_text = rendered.messages[0].content.text
        assert "BK-2001" in msg_text
        assert "formal" in msg_text
