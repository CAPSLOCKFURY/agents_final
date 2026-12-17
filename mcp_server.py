"""Custom FastMCP server for the European travel platform (tools, resources, prompts)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    name="TravelAssistantMCP",
    instructions=(
        "MCP server for European travel bookings, hotel availability, flight status, "
        "refund policy checks, and HITL-gated refund processing."
    ),
)

# ---------------------------------------------------------------------------
# In-memory domain dataset
# ---------------------------------------------------------------------------

BOOKINGS_DB: dict[str, dict[str, Any]] = {
    "BK-2001": {
        "booking_id": "BK-2001",
        "customer_name": "Олена Коваленко",
        "customer_email": "olena.kovalenko@travelmail.ua",
        "customer_phone": "+380671234567",
        "payment_card": "4149-4991-1234-5678",
        "refund_iban": "UA213223130000026007233566001",
        "city": "Париж",
        "hotel_name": "Hotel Ibis Paris Bastille",
        "check_in": "2026-05-18",
        "nights": 4,
        "nightly_rate_eur": 115.0,
        "total_eur": 460.0,
        "status": "confirmed",
        "refundable_tariff": True,
    },
    "BK-2002": {
        "booking_id": "BK-2002",
        "customer_name": "Максим Петренко",
        "customer_email": "m.petrenko@example.org",
        "customer_phone": "+380509876543",
        "payment_card": "5168-7554-9876-5432",
        "refund_iban": "UA903052990000026000012345678",
        "city": "Рим",
        "hotel_name": "Colosseo Garden Hotel",
        "check_in": "2026-06-10",
        "nights": 3,
        "nightly_rate_eur": 185.0,
        "total_eur": 555.0,
        "status": "confirmed",
        "refundable_tariff": True,
    },
    "BK-2003": {
        "booking_id": "BK-2003",
        "customer_name": "Ірина Савченко",
        "customer_email": "iryna.savchenko@demo.ua",
        "customer_phone": "+380931112233",
        "payment_card": "4441-1144-2222-3333",
        "refund_iban": "UA113004650000026009998887776",
        "city": "Барселона",
        "hotel_name": "Hotel Jazz Barcelona",
        "check_in": "2026-05-02",
        "nights": 2,
        "nightly_rate_eur": 125.0,
        "total_eur": 250.0,
        "status": "completed",
        "refundable_tariff": False,
    },
}

HOTEL_INVENTORY: dict[str, list[dict[str, Any]]] = {
    "париж": [
        {"hotel_name": "Generator Paris Hostel", "stars": 2, "price_eur": 42.0, "rooms_left": 9},
        {"hotel_name": "Hotel Ibis Paris Bastille", "stars": 3, "price_eur": 115.0, "rooms_left": 4},
        {"hotel_name": "Hotel Eiffel Seine", "stars": 3, "price_eur": 145.0, "rooms_left": 2},
    ],
    "рим": [
        {"hotel_name": "YellowSquare Rome Hostel", "stars": 2, "price_eur": 38.0, "rooms_left": 7},
        {"hotel_name": "Hotel Artemide Express", "stars": 3, "price_eur": 110.0, "rooms_left": 5},
        {"hotel_name": "Colosseo Garden Hotel", "stars": 4, "price_eur": 185.0, "rooms_left": 1},
    ],
    "барселона": [
        {"hotel_name": "Sant Jordi Hostel Rock Palace", "stars": 2, "price_eur": 40.0, "rooms_left": 6},
        {"hotel_name": "Hotel Jazz Barcelona", "stars": 3, "price_eur": 125.0, "rooms_left": 3},
        {"hotel_name": "Catalonia Eixample 1864", "stars": 4, "price_eur": 195.0, "rooms_left": 2},
    ],
    "прага": [
        {"hotel_name": "Czech Inn Hostel", "stars": 2, "price_eur": 28.0, "rooms_left": 11},
        {"hotel_name": "Hotel Archibald City", "stars": 4, "price_eur": 95.0, "rooms_left": 4},
    ],
}

CITY_ALIASES: dict[str, str] = {
    "paris": "париж",
    "париж": "париж",
    "rome": "рим",
    "рим": "рим",
    "barcelona": "барселона",
    "барселона": "барселона",
    "prague": "прага",
    "прага": "прага",
}

FLIGHTS_DB: dict[str, dict[str, Any]] = {
    "AF1753": {
        "flight_number": "AF1753",
        "airline": "Air France",
        "route": "WAW -> CDG",
        "departure_local": "10:25",
        "arrival_local": "12:50",
        "terminal": "2F",
        "gate": "F24",
        "status": "on_time",
        "delay_minutes": 0,
    },
    "LH1491": {
        "flight_number": "LH1491",
        "airline": "Lufthansa",
        "route": "KRK -> FRA",
        "departure_local": "14:15",
        "arrival_local": "15:55",
        "terminal": "1",
        "gate": "A18",
        "status": "delayed",
        "delay_minutes": 35,
    },
    "FR2045": {
        "flight_number": "FR2045",
        "airline": "Ryanair",
        "route": "WMI -> BCN",
        "departure_local": "07:40",
        "arrival_local": "10:45",
        "terminal": "2B",
        "gate": "M11",
        "status": "boarding",
        "delay_minutes": 0,
    },
    "OS662": {
        "flight_number": "OS662",
        "airline": "Austrian Airlines",
        "route": "WAW -> VIE",
        "departure_local": "16:00",
        "arrival_local": "17:20",
        "terminal": "3",
        "gate": "G09",
        "status": "on_time",
        "delay_minutes": 0,
    },
}

REFUND_LEDGER: list[dict[str, Any]] = []

_FORBIDDEN_APPROVERS = {"", "ai", "agent", "bot", "llm", "system", "auto", "automatic", "assistant"}


# ---------------------------------------------------------------------------
# MCP Tools (5)
# ---------------------------------------------------------------------------


@mcp.tool()
def get_booking_details(booking_id: str) -> str:
    """Retrieve complete hotel booking information by booking ID (e.g. BK-2001).

    Use this tool when the user asks about booking status, hotel details, dates,
    total cost, or before checking refund eligibility.
    """
    try:
        normalized = booking_id.strip().upper()
        if not re.fullmatch(r"BK-\d{4,6}", normalized):
            return json.dumps(
                {"error": f"Invalid booking_id format '{booking_id}'. Expected BK-XXXX."},
                ensure_ascii=False,
            )
        record = BOOKINGS_DB.get(normalized)
        if not record:
            return json.dumps(
                {"error": f"Booking '{normalized}' was not found."},
                ensure_ascii=False,
            )
        return json.dumps(record, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": f"Failed to retrieve booking: {exc}"}, ensure_ascii=False)


@mcp.tool()
def check_hotel_availability(city: str, check_in: str, nights: int) -> str:
    """Check available hotel rooms and total stay cost for a European city and dates.

    Args:
        city: City name in Ukrainian or English (e.g. Paris, Париж, Rome, Barcelona, Prague).
        check_in: Check-in date formatted as YYYY-MM-DD.
        nights: Stay duration between 1 and 30 nights.
    """
    try:
        city_key = CITY_ALIASES.get(city.strip().lower(), city.strip().lower())
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", check_in.strip()):
            return json.dumps(
                {"error": f"Invalid check_in date '{check_in}'. Expected YYYY-MM-DD."},
                ensure_ascii=False,
            )
        if nights < 1 or nights > 30:
            return json.dumps(
                {"error": f"Invalid nights count '{nights}'. Must be between 1 and 30."},
                ensure_ascii=False,
            )

        options = HOTEL_INVENTORY.get(city_key)
        if not options:
            return json.dumps(
                {"error": f"No hotel inventory found for city '{city}'."},
                ensure_ascii=False,
            )

        enriched = [
            {
                **opt,
                "check_in": check_in.strip(),
                "nights": nights,
                "total_stay_eur": round(opt["price_eur"] * nights, 2),
            }
            for opt in options
            if opt["rooms_left"] > 0
        ]
        return json.dumps(
            {"city": city_key, "check_in": check_in.strip(), "nights": nights, "available_hotels": enriched},
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"error": f"Availability check failed: {exc}"}, ensure_ascii=False)


@mcp.tool()
def check_refund_policy(booking_id: str, days_before_checkin: int) -> str:
    """Evaluate cancellation refund eligibility and calculate refundable amount in EUR.

    Args:
        booking_id: Booking identifier formatted as BK-XXXX.
        days_before_checkin: Non-negative number of days remaining until check-in.
    """
    try:
        normalized = booking_id.strip().upper()
        if not re.fullmatch(r"BK-\d{4,6}", normalized):
            return json.dumps(
                {"eligible": False, "error": f"Invalid booking_id format '{booking_id}'."},
                ensure_ascii=False,
            )
        if days_before_checkin < 0:
            return json.dumps(
                {"eligible": False, "error": "days_before_checkin cannot be negative."},
                ensure_ascii=False,
            )

        record = BOOKINGS_DB.get(normalized)
        if not record:
            return json.dumps(
                {"eligible": False, "error": f"Booking '{normalized}' not found."},
                ensure_ascii=False,
            )

        if record["status"] != "confirmed" or not record["refundable_tariff"]:
            return json.dumps(
                {
                    "booking_id": normalized,
                    "eligible": False,
                    "refund_percent": 0,
                    "refundable_eur": 0.0,
                    "requires_hitl_approval": True,
                    "policy_note": "Booking is non-refundable or already completed.",
                },
                ensure_ascii=False,
            )

        if days_before_checkin >= 7:
            refund_pct = 100
        elif days_before_checkin >= 2:
            refund_pct = 70
        else:
            refund_pct = 0

        refundable_eur = round(record["total_eur"] * (refund_pct / 100.0), 2)
        return json.dumps(
            {
                "booking_id": normalized,
                "eligible": refund_pct > 0,
                "days_before_checkin": days_before_checkin,
                "refund_percent": refund_pct,
                "total_eur": record["total_eur"],
                "refundable_eur": refundable_eur,
                "requires_hitl_approval": True,
                "policy_note": (
                    "Refund requires explicit human operator approval (HITL) before calling process_booking_refund."
                ),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"eligible": False, "error": f"Policy check failed: {exc}"}, ensure_ascii=False)


@mcp.tool()
def get_flight_status(flight_number: str) -> str:
    """Look up current flight status, route, terminal, gate, and delay minutes.

    Args:
        flight_number: IATA flight code such as AF1753, LH1491, FR2045, or OS662.
    """
    try:
        normalized = re.sub(r"\s+", "", flight_number.strip().upper())
        if not re.fullmatch(r"[A-Z0-9]{2}\d{2,4}", normalized):
            return json.dumps(
                {"error": f"Invalid flight number format '{flight_number}'. Example: AF1753."},
                ensure_ascii=False,
            )
        flight = FLIGHTS_DB.get(normalized)
        if not flight:
            return json.dumps(
                {"error": f"Flight '{normalized}' not found in schedule."},
                ensure_ascii=False,
            )
        return json.dumps(flight, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": f"Flight lookup failed: {exc}"}, ensure_ascii=False)


@mcp.tool()
def process_booking_refund(
    booking_id: str,
    amount_eur: float,
    reason: str,
    approved_by: str,
) -> str:
    """Execute a financial refund for a hotel booking (RISKY ACTION requiring HITL approval).

    Args:
        booking_id: Booking identifier (BK-XXXX).
        amount_eur: Refund amount in EUR (must be positive and <= booking total).
        reason: Concise reason for the refund.
        approved_by: Human operator identifier approving the financial transfer.
    """
    try:
        normalized = booking_id.strip().upper()
        record = BOOKINGS_DB.get(normalized)
        if not record:
            return json.dumps(
                {"status": "rejected", "error": f"Booking '{normalized}' not found."},
                ensure_ascii=False,
            )

        approver = approved_by.strip()
        if approver.lower() in _FORBIDDEN_APPROVERS or len(approver) < 3:
            return json.dumps(
                {
                    "status": "rejected",
                    "error": (
                        f"Invalid approver '{approved_by}'. Financial refunds must be approved by a named human operator."
                    ),
                },
                ensure_ascii=False,
            )

        if amount_eur <= 0 or amount_eur > float(record["total_eur"]):
            return json.dumps(
                {
                    "status": "rejected",
                    "error": (
                        f"Refund amount {amount_eur:.2f} EUR is outside allowed range "
                        f"(0 < amount <= {record['total_eur']:.2f} EUR)."
                    ),
                },
                ensure_ascii=False,
            )

        tx_id = f"RFND-{normalized.split('-')[1]}-{len(REFUND_LEDGER) + 1:03d}"
        entry = {
            "transaction_id": tx_id,
            "booking_id": normalized,
            "hotel_name": record["hotel_name"],
            "amount_eur": round(float(amount_eur), 2),
            "reason": reason.strip(),
            "approved_by": approver,
            "status": "processed",
            "processed_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        REFUND_LEDGER.append(entry)
        return json.dumps(entry, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"status": "error", "error": f"Refund execution failed: {exc}"}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# MCP Resources (2 read-only domain references)
# ---------------------------------------------------------------------------


@mcp.resource("travel://policies/refund")
def get_refund_policy_resource() -> str:
    """Read-only reference guide for hotel cancellation and refund tiers."""
    return (
        "Політика скасування та повернення коштів:\n"
        "- За 7+ днів до заїзду: повернення 100% суми для тарифів із можливістю скасування.\n"
        "- За 2–6 днів до заїзду: повернення 70% суми (утримання 30% штрафу).\n"
        "- Менше ніж за 2 дні до заїзду або non-refundable тариф: повернення 0%.\n"
        "- Усі фінансові повернення через process_booking_refund потребують HITL-підтвердження оператора."
    )


@mcp.resource("travel://guides/emergency")
def get_emergency_guide_resource() -> str:
    """Read-only European tourist emergency numbers and lost-document procedure."""
    return (
        "Екстрений довідник туриста в ЄС:\n"
        "- Єдиний номер екстрених служб у всіх країнах ЄС: 112 (безкоштовно, 24/7).\n"
        "- При втраті паспорта: зафіксуйте заяву в місцевій поліції та зверніться до консульства України.\n"
        "- При втраті банківської картки: негайно заблокуйте картку в банківському застосунку.\n"
        "- Медична допомога: зверніться до асистансу за номером у вашому страховому полісі (покриття від 30 000 EUR)."
    )


# ---------------------------------------------------------------------------
# MCP Prompts (2 reusable templates)
# ---------------------------------------------------------------------------


@mcp.prompt()
def travel_support_reply(
    customer_name: str,
    booking_id: str,
    issue: str,
    tone: str = "friendly",
) -> str:
    """Generate a standardized customer support reply template for a booking inquiry."""
    return (
        f"Підготуй відповідь клієнту українською мовою у тоні '{tone}'.\n"
        f"Клієнт: {customer_name}\n"
        f"Бронювання: {booking_id}\n"
        f"Суть звернення: {issue}\n"
        "Вимоги: не розкривай повні номери карток, IBAN, телефони чи email; "
        "додай чіткі наступні кроки та статус запиту."
    )


@mcp.prompt()
def trip_itinerary_brief(city: str, days: int, budget_eur: float) -> str:
    """Generate a structured European city itinerary brief prompt."""
    return (
        f"Склади стислий маршрут подорожі до міста {city} на {days} дні(в) "
        f"із цільовим бюджетом {budget_eur:.2f} EUR.\n"
        "Включи: проживання, погоду, транспорт, головні локації та розподіл бюджету."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
