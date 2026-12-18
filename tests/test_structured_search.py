from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.deep_think import Reporter, RetrievalPlan, ToolCall
from tools import _serpapi, travel
from tools import structured_search as information
from tools.tool_registry import tool_registry


@pytest.fixture
def http(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr(information.local_time, "today", lambda: date(2026, 12, 11))
    get = Mock()
    monkeypatch.setattr(_serpapi.requests, "get", get)
    return get


def _reply(http, **payload):
    http.return_value = Mock(status_code=200, json=Mock(return_value=payload))


def test_maps_filters_wrong_branches_and_keeps_listed_hours(http):
    _reply(http, local_results=[
        {"title": "Central Pharmacy", "address": "8 High Street, Sydney", "open_state": "Open"},
        {"title": "Central Pharmacy", "address": "1 Main Street, Brisbane", "open_state": "Closed · Opens 9 AM",
         "operating_hours": {"saturday": "9 AM–5 PM"}, "place_id": "branch-id"},
    ])
    result = information.lookup_place_hours("Central Pharmacy", "Brisbane")

    assert result.thinking_status == "evidence"
    assert "Closed · Opens 9 AM" in result and "Sydney" not in result
    assert result.artifact["type"] == "place_hours"
    assert "query_place_id=branch-id" in result.artifact["sources"][0]["url"]
    assert http.call_args.kwargs["params"]["no_cache"] == "true"


def test_events_keep_dated_listings_and_skip_stale_and_undated_rows(http):
    _reply(http, events_results=[
        {"title": "Old concert", "date": {"start_date": "Dec 12", "when": "Dec 12, 2025"},
         "venue": {"name": "Town Hall"}, "link": "https://example.test/old"},
        {"title": "Undated concert", "date": {}, "venue": {"name": "Town Hall"}, "link": "https://example.test/unknown"},
        {"title": "Chamber concert", "date": {"start_date": "Dec 12", "when": "Dec 12, 8:30 PM"},
         "venue": {"name": "Town Hall"}, "ticket_info": [{"link": "https://example.test/current"}]},
    ])
    result = information.find_public_events("Brisbane", "concerts", "2026-12-12")

    match, = result.evidence["sources"]
    assert match["event_date"] == "2026-12-12"
    assert match["url"] == "https://example.test/current"
    assert result.artifact["type"] == "event_list"
    assert http.call_args.kwargs["params"]["engine"] == "google_events"


def test_shopping_does_not_quote_an_accessory_as_the_named_variant(http):
    _reply(http, shopping_results=[
        {"title": "Case for Phone X 256GB", "price": "$20", "source": "Accessories", "link": "https://example.test/case"},
        {"title": "Phone X 128GB", "price": "$499", "source": "ABC", "link": "https://example.test/wrong"},
        {"title": "Phone X 256GB Blue", "price": "CA$649", "source": "XYZ", "product_link": "https://example.test/phone"},
    ])
    result = information.find_product_prices("Phone X 256GB", "CA")

    offer, = result.evidence["sources"]
    assert (offer["title"], offer["seller"], offer["listed_price"], offer["market_currency"]) == (
        "Phone X 256GB Blue", "XYZ", "CA$649", "CAD",
    )
    assert result.artifact["type"] == "product_prices"
    assert http.call_args.kwargs["params"]["gl"] == "ca"


def test_patents_search_and_detail_keep_verified_publication_identity(http):
    _reply(http, organic_results=[
        {"title": "Unrelated jurisdiction", "publication_number": "EP2264377A2", "filing_date": "2023-07-12"},
        {"title": "Sensor", "publication_number": "US20230325272A1", "filing_date": "2023-06-14",
         "publication_date": "2023-10-12", "snippet": "A sensor monitors the fluid level."},
    ])
    result = information.search_patents("fluid level sensor", "US", "2023-01-01")
    record, = result.evidence["sources"]
    assert record["publication_number"] == "US20230325272A1"
    assert result.artifact["type"] == "web_research"
    assert http.call_args.kwargs["params"]["after"] == "filing:20230101"

    _reply(http, publication_number="US20230325272A1", title="Sensor", abstract="A fluid level sensor.",
           claims=["1. A sensor comprising a float."])
    assert "comprising a float" in information.get_patent_detail("US20230325272A1")
    assert http.call_args.kwargs["params"]["patent_id"] == "patent/US20230325272A1/en"
    assert information.get_patent_detail("US11734097B1").thinking_status == "rejected"
    assert tool_registry.is_deep_think_only("search_patents")


def test_explore_filters_estimates_and_verifies_one_shortlist_item(http):
    _reply(http, destinations=[
        {"name": "Paris", "destination_airport": {"code": "CDG"}, "start_date": "2026-12-18",
         "end_date": "2026-12-20", "flight_price": 801, "number_of_stops": 0},
        {"name": "Amsterdam", "destination_airport": {"code": "AMS"}, "start_date": "2026-12-18",
         "end_date": "2026-12-20", "flight_price": 450, "number_of_stops": 0},
    ])
    report = Reporter(SimpleNamespace(), home_only=False)
    report.listing = ""
    report.allowed_tools = report.scope_tools("Where could I fly for a weekend from Heathrow?")
    assert {"explore_destinations", "search_flights", "search_hotels"} <= report.allowed_tools
    plan = RetrievalPlan(search_terms=[], tool_calls=[
        ToolCall(name="explore_destinations", arguments={
            "origin": "LHR", "outbound_date": "2026-12-18", "return_date": "2026-12-20",
            "max_fare": 500, "nonstop": True, "adults": 2,
        }),
    ])
    attempted = set()
    match, = list(report.run_tool_calls(plan, attempted, [], fresh_web=False))
    assert match.artifact["destination"] == "Amsterdam" and "Airfare estimates only" in match.text
    assert http.call_args.kwargs["params"]["engine"] == "google_travel_explore"
    assert "month" not in http.call_args.kwargs["params"]

    flight, hotel = Mock(return_value=travel.ThinkingResult("Flight.", scope="Flight offer.")), Mock(
        return_value=travel.ThinkingResult("Hotel.", scope="Hotel offer."),
    )
    report.capabilities["search_flights"] = SimpleNamespace(invoke=flight)
    report.capabilities["search_hotels"] = SimpleNamespace(invoke=hotel)
    assert len(report.verify_explore_shortlist([match], attempted, [])) == 2
    assert report.verify_explore_shortlist([match], attempted, []) == []
    flight.assert_called_once_with([], {"origin": "LHR", "destination": "AMS", "departure_date": "2026-12-18",
                                       "return_date": "2026-12-20", "adults": 2, "max_stops": 0})
    hotel.assert_called_once_with([], {"location": "Amsterdam", "check_in": "2026-12-18",
                                      "check_out": "2026-12-20", "adults": 2})
    assert not tool_registry.is_deep_think_only("search_hotels")


def test_serpapi_off_disables_every_engine_even_with_an_environment_key(http, monkeypatch):
    monkeypatch.setitem(_serpapi.config, "serpapi", {"enabled": False})
    assert information.lookup_place_hours("Central Pharmacy", "Brisbane").thinking_status == "unavailable"
    assert not tool_registry.is_available("get_sports_scores")
    assert not tool_registry.is_available("get_finance_quote")
    assert not tool_registry.is_available("search_hotels")
    http.assert_not_called()
