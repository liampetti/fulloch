from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pytest

from core.deep_think import Reporter, RetrievalPlan, ToolCall
from tools import _serpapi, sports


def _discovered_game(game_id):
    query = urlencode({"engine": "google_sports", "type": "game", "sp": "bs", "kgmid": game_id})
    return {"google_sports_serpapi_link": f"https://serpapi.com/search.json?{query}"}


def _details(game_id, start, *, status="finished", scores=(94, 109)):
    return {"game_results": {"info": {
        "kgmid": game_id, "status": status, "start_time": start,
        "teams": [{"name": "Jazz", "score": scores[0]}, {"name": "Lakers", "score": scores[1]}],
        "league": {"name": "NBA"},
    }}}


@pytest.fixture
def provider(monkeypatch):
    checked = datetime(2026, 12, 11, 17, tzinfo=ZoneInfo("America/Los_Angeles"))
    monkeypatch.setattr(sports.local_time, "now", lambda: checked)
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    http = Mock()
    monkeypatch.setattr(_serpapi.requests, "get", http)
    return checked, http


def _responses(http, *data):
    http.side_effect = [Mock(status_code=200, json=Mock(return_value=item)) for item in data]


def test_requested_score_windows_keeps_distinct_requests():
    assert sports.requested_score_windows("score today and yesterday") == ["yesterday", "today"]
    assert sports.requested_score_windows("compare live and latest results") == ["live", "latest"]
    assert sports.requested_score_windows("Lakers score") == []
    assert sports.requested_score_windows("Lakers score now") == ["today"]
    assert sports.requested_score_windows("Lakers score 2026-12-19") == ["2026-12-19"]
    # The single-window accessor keeps its one-constraint contract.
    assert sports.requested_score_window("Lakers score today") == "today"
    assert sports.requested_score_window("score today and yesterday") is None


def test_scores_use_verified_match_date_in_household_timezone(provider):
    _, http = provider
    _responses(
        http,
        {"sports_results": {
            "game_spotlight": _discovered_game("/g/yesterday"),
            "games": [_discovered_game("/g/yesterday"), _discovered_game("/g/today")],
        }},
        _details("/g/yesterday", "2026-12-11T06:00:00Z", scores=(101, 90)),
        _details("/g/today", "2026-12-12T00:00:00Z"),
    )
    result = sports.get_sports_scores("Lakers", "today")

    assert result.thinking_status == "evidence"
    assert "Jazz 94, Lakers 109" in result
    assert "101" not in result
    match, = result.evidence["matches"]
    assert match["started_at"] == "2026-12-11T16:00-08:00"
    assert match["source_url"] == "https://www.google.com/search?kgmid=%2Fg%2Ftoday"
    assert result.artifact["type"] == "sports_scores"
    assert result.artifact["matches"][0]["source_url"] == match["source_url"]
    assert [call.kwargs["params"]["engine"] for call in http.call_args_list] == [
        "google", "google_sports", "google_sports",
    ]
    assert all(call.kwargs["params"]["no_cache"] == "true" for call in http.call_args_list)


@pytest.mark.parametrize(("when", "status", "start"), [
    ("today", "finished", "2026-12-11T06:00:00Z"),
    ("live", "finished", "2026-12-12T00:00:00Z"),
    ("live", "live", "2026-01-01T00:00:00Z"),
])
def test_unmatched_or_stale_result_is_not_evidence(provider, when, status, start):
    _, http = provider
    _responses(http, {"sports_results": {"games": [_discovered_game("/g/game")]}},
               _details("/g/game", start, status=status))

    result = sports.get_sports_scores("Lakers", when)
    assert result.thinking_status == "rejected"
    assert not result.evidence
    assert "Lakers 109" not in result


def test_explicit_matchup_does_not_accept_a_different_opponent(provider):
    _, http = provider
    _responses(http, {"sports_results": {"games": [_discovered_game("/g/game")]}},
               _details("/g/game", "2026-12-12T00:00:00Z"))
    assert sports.get_sports_scores("Lakers vs Celtics", "today").thinking_status == "rejected"


def test_missing_key_and_untrusted_discovery_link_do_not_dispatch(provider, monkeypatch):
    _, http = provider
    monkeypatch.delenv("SERPAPI_API_KEY")
    monkeypatch.setattr(_serpapi, "get_credential", lambda _: "")
    assert sports.get_sports_scores("Lakers").thinking_status == "unavailable"
    http.assert_not_called()

    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    game = _discovered_game("/g/today")
    game["google_sports_serpapi_link"] = game["google_sports_serpapi_link"].replace(
        "serpapi.com", "elsewhere.test",
    )
    _responses(http, {"sports_results": {"games": [game]}})
    assert sports.get_sports_scores("Lakers").thinking_status == "rejected"
    assert http.call_count == 1


def test_multiday_test_cricket_keeps_innings_scores_and_window(provider):
    _, http = provider
    _responses(
        http,
        {"sports_results": {"game_spotlight": {
            "kgmid": "/g/11n9x_t3j7",
            "google_sports_serpapi_link": (
                "https://serpapi.com/search.json?engine=google_sports&gl=au&hl=en"
                "&kgmid=%2Fg%2F11n9x_t3j7&sp=cr&type=game")}},
        },
        {"game_results": {"info": {
            "kgmid": "/g/11n9x_t3j7", "status": "live", "status_original": "1st Innings",
            "start_time": "2026-12-09T02:20:00Z", "end_time": "2026-12-13T09:20:00Z",
            "summary_text": "NZ trail by 172 runs",
            "extensions": ["Test 1 of 4 · Day 3 · Session 1"],
            "league": {"name": "International Cricket Council"},
            "teams": [
                {"short_name": "Australia", "score_per_innings": [{"score_original": "379 (112.5)"}]},
                {"short_name": "New Zealand", "score_per_innings": [{"score_original": "4–207 (85)"}]},
            ],
        }}},
    )
    result = sports.get_sports_scores("Australia vs New Zealand, Perth", "today")

    assert result.thinking_status == "evidence"
    match, = result.evidence["matches"]
    assert [team["score"] for team in match["teams"]] == ["379 (112.5)", "4–207 (85)"]
    assert match["stage"] == "Test 1 of 4 · Day 3 · Session 1"
    assert match["summary"] == "NZ trail by 172 runs"
    assert match["ends_at"] == "2026-12-13T01:20-08:00"
    assert "379 (112.5)" in result and "NZ trail by 172 runs" in result
    assert result.artifact["matches"][0]["teams"][1]["score"] == "4–207 (85)"


def test_finished_multiday_match_outside_the_window_is_not_evidence(provider):
    _, http = provider
    _responses(
        http,
        {"sports_results": {"games": [_discovered_game("/g/series")]}},
        {"game_results": {"info": {
            "kgmid": "/g/series", "status": "finished",
            "start_time": "2026-12-01T02:20:00Z", "end_time": "2026-12-05T09:20:00Z",
            "teams": [
                {"short_name": "Australia", "score_per_innings": [
                    {"score_original": "379 (112.5)"}, {"score_original": "210 (95.2)"}]},
                {"short_name": "New Zealand", "score_per_innings": [{"score_original": "301 (100.1)"}]},
            ],
        }}},
    )
    result = sports.get_sports_scores("Australia vs New Zealand", "today")
    assert result.thinking_status == "rejected"
    assert not result.evidence


def test_discovery_without_a_sports_one_box_is_retried(provider):
    _, http = provider
    _responses(
        http,
        {"organic_results": []},
        {"sports_results": {"games": [_discovered_game("/g/today")]}},
        _details("/g/today", "2026-12-12T00:00:00Z"),
    )
    result = sports.get_sports_scores("Lakers", "today")

    assert result.thinking_status == "evidence"
    assert [call.kwargs["params"]["engine"] for call in http.call_args_list] == [
        "google", "google", "google_sports",
    ]


def test_discovery_failures_retry_once_then_give_up(provider):
    _, http = provider
    _responses(http, {"organic_results": []}, {"organic_results": []})
    result = sports.get_sports_scores("Lakers", "today")

    assert result.thinking_status == "unavailable"
    assert http.call_count == 2
    assert all(call.kwargs["params"]["engine"] == "google" for call in http.call_args_list)


def test_reporter_scopes_scores_and_keeps_provider_record_without_resummarising(provider):
    as_of, http = provider
    _responses(http, {"sports_results": {"games": [_discovered_game("/g/today")]}},
               _details("/g/today", "2026-12-12T00:00:00Z", status="live", scores=(0, 0)))
    reporter = Reporter(SimpleNamespace(generate=Mock()))
    reporter.as_of = as_of
    reporter.listing = ""
    # Scoping never narrows the pool by query: a scores question and any other
    # question see the same configured read-only capabilities. Home research is
    # still bounded to the home capability pool by configuration.
    assert sports.SCORES_TOOL in reporter.scope_tools("Research local model performance")
    assert sports.SCORES_TOOL not in Reporter(SimpleNamespace(), home_only=True).scope_tools("NBA scores")
    reporter.question = "Research today's NBA scores"
    reporter.allowed_tools = reporter.scope_tools(reporter.question)
    assert sports.SCORES_TOOL in reporter.allowed_tools

    plan = RetrievalPlan(search_terms=[], tool_calls=[
        ToolCall(name=sports.SCORES_TOOL, arguments={"query": "Lakers", "when": "latest"}),
    ])
    record, = list(reporter.run_tool_calls(plan, set(), [], fresh_web=False))
    assert record.metadata["status"] == "live"
    assert record.metadata["provider"] == "Google Sports via SerpApi"
    assert "Jazz 0, Lakers 0" in reporter.pull_summarise(reporter.question, record, [])
    assert "2026-12-11" in http.call_args_list[0].kwargs["params"]["q"]
    reporter.client.generate.assert_not_called()
