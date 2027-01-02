"""Reporter regressions for stopping decisions and incomplete evidence summaries."""

import json
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from core import thinking_reports
from core.background_jobs import BackgroundJobManager, JobStatus
from core.deep_think import Reporter, ReportInterrupted, RetrievalPlan, Retrieved, ToolCall
from core.report_grounding import is_home_request
from tests.test_foreground_context import TEMPERATURE_REQUEST
from tools import capabilities, finance, ha_client
from tools.tool_registry import ThinkingResult


def web_result(*topics):
    return ThinkingResult("Retrieved sources.", scope="Public search results.", evidence={"sources": [
        {"url": f"https://example.test/{topic}", "title": topic, "eligible": True, "evidence": f"Evidence for {topic}."}
        for topic in topics
    ]})


def test_research_brief_reaches_planning_review_and_report_without_becoming_a_search_query(monkeypatch):
    search = Mock(return_value=web_result("bicycle-rail-rules"))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
    })
    brief = {
        "title": "Bicycle transport by rail and coach",
        "objective": "Compare rail and coach bicycle carriage between Lisbon and Madrid.",
        "request": "Make a deep report on what we discussed. Include any border restrictions.",
        "conversation": [{"role": "user", "content": "We need to take two bicycles."}],
    }
    seen = []

    def generate(*, response_schema, user_prompt, **_kwargs):
        instruction, payload = user_prompt.split("Input data:\n", 1)
        data = json.loads(payload)
        stage = response_schema and response_schema["title"]
        if stage in {"RetrievalPlan", "Review"} or stage is None and "passage" not in data:
            assert data["research_brief"] == brief
            assert "leads to verify" in instruction
            seen.append(stage)
        match stage:
            case "RetrievalPlan":
                return json.dumps({"search_terms": ["Lisbon Madrid rail coach bicycle carriage"], "tool_calls": []})
            case "Grouping":
                return json.dumps({"clusters": [{"title": "Carriage", "source_ids": ["S1"]}]})
            case "Review":
                return json.dumps({"findings": [], "gaps": [], "follow_up": {"search_terms": [], "tool_calls": []}})
            case _:
                return data.get("passage") or "# Draft heading\n\nCarriage conditions apply. [S1]"

    reporter = Reporter(SimpleNamespace(generate=generate), research_brief=brief)
    report = reporter.run_retrieval_loop(brief["objective"])
    assert seen == ["RetrievalPlan", "Review", None]
    # The writer's own heading wins over the brief's query-derived title; the
    # generation stamp and the verbatim question are added underneath.
    assert report.startswith("# Draft heading\n")
    assert "**Generated:**" in report
    assert f"**Question:** {brief['objective']}\n" in report
    assert "# Bicycle transport by rail and coach" not in report
    search.assert_called_once_with([], {"query": "Lisbon Madrid rail coach bicycle carriage", "profile": "research"})


def test_temperature_report_checks_each_area_and_ac_for_the_requested_window(monkeypatch):
    scopes = ["upstairs", "downstairs", "front yard"]
    measure = Mock(side_effect=lambda _args, kwargs: f"Recorded temperatures for {kwargs['scope']}.")
    history = Mock(return_value="No recorded compressor activity.")
    search = Mock()
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test")
    monkeypatch.setattr(ha_client, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(ha_client, "_ENTITY_CAPABILITIES", {
        "domain:climate": {"climate.central", "climate.upstairs"},
    })
    monkeypatch.setattr(ha_client, "_AREA_MAP", {"front_yard": "front yard"})
    monkeypatch.setattr(ha_client, "_FLOOR_MAP", {"upper": "upstairs", "lower": "downstairs"})
    monkeypatch.setattr(ha_client, "_PREFERRED_ENTITIES", frozenset())
    monkeypatch.setattr(ha_client, "_friendly_for", {
        "climate.central": "Central Heat Pump", "climate.upstairs": "Upstairs Thermostat",
    }.get)
    available = {
        name: SimpleNamespace(access_class="read", invoke=invoke)
        for name, invoke in (
            ("get_area_measurement_history", measure), ("get_entity_history", history),
            ("external_information", search),
        )
    }
    monkeypatch.setattr(capabilities, "native_capabilities", lambda names: {
        name: available[name] for name in names if name in available
    })

    def generate(*, response_schema, user_prompt, **_kwargs):
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        match response_schema and response_schema["title"]:
            case "HomeRetrievalPlan":
                result = {"search_terms": ["should never run"], "tool_calls": [
                    {"name": "get_area_measurement_history", "arguments": {
                        "scope": "upstairs", "period": "last_week",
                    }},
                ]}
            case "Grouping":
                result = {"clusters": [{"title": "Temperature and HVAC", "source_ids": [
                    item["id"] for item in data["evidence"]
                ]}]}
            case "Review":
                result = {"findings": [], "gaps": [], "follow_up": {"search_terms": [], "tool_calls": []}}
            case _:
                return data.get("passage") or "# Temperature report\nReadings [S1, S2, S3]. No runtime data [S4]."
        return json.dumps(result)

    assert is_home_request(TEMPERATURE_REQUEST)
    assert is_home_request("Compare kitchen and deck temperatures", home_scopes=["Kitchen", "Deck"])
    assert not is_home_request("Research temperatures in Sydney over the last three days.")
    # Generic household analyses must reach the home pipeline, not the web.
    assert is_home_request("do a deep analysis of my house")
    assert is_home_request("analyse my house and suggest automations")
    assert is_home_request("deep analysis of my home")
    assert is_home_request("research my house's energy usage")
    assert not is_home_request("how much is my house worth")
    reporter = Reporter(SimpleNamespace(generate=generate), home_only=True)
    end = "2026-12-05T22:38:27+11:00"
    window = {"start": "2026-12-02T22:38:27+11:00", "end": end}
    report = reporter.run_retrieval_loop(TEMPERATURE_REQUEST, as_of=datetime.fromisoformat(end))

    assert report.startswith("# Temperature report")
    assert measure.call_args_list == [
        call([], {"scope": scopes[0], "period": "last_week", **window, "report_details": True}),
        *[
            call([], {"scope": scope, "measurement": "temperature", **window, "report_details": True})
            for scope in scopes[1:]
        ],
    ]
    history.assert_called_once_with([], {"entity": "climate.central", **window, "report_details": True})
    search.assert_not_called()


@pytest.mark.parametrize(("decision", "expected_rounds", "open_gap"), [
    ("no gap", 1, False),
    ("same search", 1, True),
    ("resolved after three", 3, False),
    ("still open at limit", 5, True),
])
def test_reporter_searches_again_only_for_actionable_material_gaps(monkeypatch, decision, expected_rounds, open_gap):
    search = Mock(side_effect=lambda _args, kwargs: web_result(kwargs["query"]))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
    })
    review_permissions = []
    gap = "Independent results for the comparison are missing."

    def generate(*, response_schema, user_prompt, system_prompt, **_kwargs):
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        assert "as_of" not in data
        assert "The authoritative local time is" in system_prompt
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                response = {"search_terms": ["first"], "tool_calls": []}
            case "Grouping":
                response = {"clusters": [{"title": "Findings", "source_ids": [
                    item["id"] for item in data["evidence"]
                ]}]}
            case "Review":
                review_permissions.append(data["allow_follow_up"])
                reviewed = len(review_permissions)
                resolved = decision == "no gap" or decision == "resolved after three" and reviewed == 3
                term = " FIRST " if decision == "same search" else f"follow-up-{reviewed}"
                # Propose an extra search even if the gap is closed or the limit was reached.
                response = {"findings": [], "gaps": [] if resolved else [gap],
                            "follow_up": {"search_terms": [term], "tool_calls": []}}
            case _:
                return data.get("passage") or "# Test report\n\nThe first finding [S1]."
        return json.dumps(response)

    stages = []
    reporter = Reporter(SimpleNamespace(generate=generate), on_stage=lambda stage, _progress: stages.append(stage))
    report = reporter.run_retrieval_loop("Compare solar installations")
    assert search.call_count == expected_rounds
    assert sum(stage.startswith("Researching round ") for stage in stages) == expected_rounds
    assert len(review_permissions) == expected_rounds
    assert review_permissions[-1] == (expected_rounds < 5)
    assert ("## Open questions" in report) == open_gap
    assert (gap in report) == open_gap


def test_named_shares_use_a_direct_quote_and_truncated_web_summaries_do_not_abort_the_report(monkeypatch):
    quote = Mock(return_value=ThinkingResult(
        "Australian Vanadium traded at AUD 0.01.", scope="One confirmed market snapshot.",
        evidence={"quote": {
            "symbol": "AVL", "exchange": "ASX", "quoted_at": "2026-12-01T06:00:00Z",
            "numeric_price": 0.01, "currency": "AUD", "source_url": "https://example.test/quote",
        }},
        artifact={"type": "finance_quote"},
    ))
    search = Mock(return_value=web_result("retry", "omit"))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
        "get_finance_quote": SimpleNamespace(access_class="read", invoke=quote),
    })
    summary_budgets = []

    def generate(*, response_schema, user_prompt, max_new_tokens, diagnostics, **_kwargs):
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        if "passage" in data:
            summary_budgets.append((data["source"], max_new_tokens))
            if max_new_tokens == 380 or data["source"] == "omit":
                diagnostics["termination"] = "truncated"
                return "Unfinished summary."
            return data["passage"]
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                response = {"search_terms": ["AVL recent results"], "tool_calls": [
                    {"name": "get_finance_quote", "arguments": {"symbol": "AVL"}}
                ]}
            case "Grouping":
                assert [item["summary"] for item in data["evidence"]] == [
                    "One confirmed market snapshot.\n\nAustralian Vanadium traded at AUD 0.01.", "Evidence for retry.",
                ]
                response = {"clusters": [{"title": "Evidence", "source_ids": ["S1", "S2"]}]}
            case "Review":
                response = {"findings": [], "gaps": [], "follow_up": {"search_terms": [], "tool_calls": []}}
            case _:
                return "# Australian Vanadium\n\nAVL traded at AUD 0.01 [S1]. See recent results [S2]."
        return json.dumps(response)

    report = Reporter(SimpleNamespace(generate=generate)).run_retrieval_loop("Give me a deep analysis on my AVL shares")
    quote.assert_called_once_with([], {"symbol": "AVL", "window": "1D", "fresh": True})
    assert summary_budgets == [("retry", 380), ("retry", 760), ("omit", 380), ("omit", 760)]
    assert "a passage was omitted after its summary hit the output limit twice" in report
    assert "https://example.test/quote" in report and "https://example.test/retry" in report
    assert "https://example.test/omit" not in report and "Unfinished summary" not in report


@pytest.mark.parametrize(("question", "symbol", "exchange", "assumption"), [
    ("Analyse my acme shares", "ACME", "ASX", True),
    ("Research ACME on NASDAQ stock", "ACME", "NASDAQ", False),
])
def test_single_listing_runs_the_full_pool_and_resolves_listings(
    monkeypatch, question, symbol, exchange, assumption,
):
    monkeypatch.setitem(finance.config, "finance", {"watchlist": ["ASX:ACME", "NYSE:OTHER"]})
    listing = f"{symbol}:{exchange}"
    quote = Mock(return_value=ThinkingResult(
        "One market snapshot.", scope="One verified listing.",
        evidence={"quote": {"symbol": symbol, "exchange": exchange, "name": "Example Resources"}},
        artifact={"type": "finance_quote"},
    ))
    search = Mock(return_value=ThinkingResult("Retrieved sources.", scope="Public search results.", evidence={"sources": [
        {"url": "https://example.test/results", "title": f"{listing} annual results",
         "eligible": True, "evidence": "Example Resources filed its results."},
        {"url": "https://example.test/unrelated", "title": "ACME media distributor",
         "eligible": True, "evidence": "Results for an unrelated company."},
    ]}))
    watchlist = Mock(return_value=ThinkingResult(
        "The watchlist provider is unavailable.", status="unavailable",
        scope="No watchlist provider configured.",
    ))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
        "get_finance_quote": SimpleNamespace(access_class="read", invoke=quote),
        "get_watchlist_brief": SimpleNamespace(access_class="read", invoke=watchlist),
    })

    def generate(*, response_schema, user_prompt, **_kwargs):
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        assert listing in data["resolved_listing"]
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                return json.dumps({
                    "search_terms": ["cash flow", "NYSE:ACME options"],
                    "tool_calls": [{"name": "get_watchlist_brief", "arguments": {}},
                                   {"name": "get_finance_quote", "arguments": {"symbol": "NYSE:ACME"}}],
                })
            case "Grouping":
                assert [item["id"] for item in data["evidence"]] == ["S1", "S2"]
                return '{"clusters":[{"title":"Evidence","source_ids":["S1","S2"]}]}'
            case "Review":
                return '{"findings":[],"gaps":[],"follow_up":{"search_terms":[],"tool_calls":[]}}'
            case _:
                return data.get("passage") or "# Example Resources\n\nQuote (S1), filings (S2)."

    report = Reporter(SimpleNamespace(generate=generate)).run_retrieval_loop(question)
    quote.assert_called_once_with([], {"symbol": listing, "window": "1Y", "fresh": True})
    # The full capability pool runs: a tool the old query-based scoping would
    # have filtered out is still invoked, and its non-evidence outcome simply
    # adds no source.
    watchlist.assert_called_once_with([], {})
    assert [call.args[1]["query"] for call in search.call_args_list] == [
        f"{listing} Example Resources official filings annual report latest results cash flow announcements",
        f"{listing} Example Resources cash flow",
    ]
    assert ("the matching listing on your watchlist" in report) is assumption
    assert "Quote [S1], filings [S2]." in report
    assert "https://example.test/unrelated" not in report


def test_watchlist_snapshot_passes_through_without_resummarisation():
    # Structured watchlist evidence reaches the report as-is: re-summarising
    # it would drop the per-symbol quotes and the partial-failure notes.
    generate = Mock(side_effect=AssertionError("Evidence summary must not run"))
    reporter = Reporter(SimpleNamespace(generate=generate))
    issues = []
    record = Retrieved(
        "Watchlist", "Got quotes for 1 of 3 watchlist symbols.\nAVL +2.1%",
        metadata={"kind": "direct_tool"},
        artifact={"type": "finance_watchlist", "window": "5D", "quotes": []},
    )

    assert reporter.pull_summarise("How are my shares doing?", record, issues) == record.text
    assert issues == []
    generate.assert_not_called()


def test_watchlist_phrase_deep_think_is_not_locked_to_one_tool(monkeypatch):
    # Regression: a watchlist status phrase queued as a report used to lock the
    # run to get_watchlist_brief and disable follow-ups, so review gaps could
    # never be executed and the report stayed shallow. The full configured pool
    # runs and review follow-ups stay enabled.
    search = Mock(side_effect=lambda _args, kwargs: web_result(kwargs["query"]))
    brief = Mock(return_value=ThinkingResult(
        "AVL +2.1%, DRGN -0.4%.", scope="Configured watchlist snapshots.",
        evidence={"watchlist": [], "unavailable_symbols": [], "disclosure": "Market data may be delayed."},
        artifact={"type": "finance_watchlist", "window": "5D", "quotes": []},
    ))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
        "get_watchlist_brief": SimpleNamespace(access_class="read", invoke=brief),
    })
    monkeypatch.setitem(finance.config, "finance", {"watchlist": ["ASX:AVL", "ASX:DRGN"]})
    review_permissions = []

    def generate(*, response_schema, user_prompt, **_kwargs):
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                response = {"search_terms": ["AVL DRGN announcements"], "tool_calls": [
                    {"name": "get_watchlist_brief", "arguments": {"fresh": False}},
                ]}
            case "Grouping":
                response = {"clusters": [{"title": "Findings", "source_ids": [
                    item["id"] for item in data["evidence"]
                ]}]}
            case "Review":
                review_permissions.append(data["allow_follow_up"])
                response = {"findings": [], "gaps": [], "follow_up": {"search_terms": [], "tool_calls": []}}
            case _:
                return data.get("passage") or "# Watchlist report\n\nAVL rose [S1, S2]."
        return json.dumps(response)

    report = Reporter(SimpleNamespace(generate=generate)).run_retrieval_loop("How are my shares doing?")

    brief.assert_called_once_with([], {"fresh": False})
    assert search.call_count == 1
    assert review_permissions and all(review_permissions)
    assert report.startswith("# Watchlist report")


def test_report_falls_back_to_the_brief_title_and_keeps_date_and_question_lines(monkeypatch):
    # Regression: "do an analysis on this topic" used to become the report's
    # title verbatim. When the writer omits its own H1 the brief's title is
    # the fallback heading, and the deterministic date/question lines still
    # appear underneath it.
    search = Mock(return_value=web_result("solar-prices"))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
    })
    brief = {
        "title": "Compare solar options",
        "objective": "Compare solar panel options for a home.",
        "request": "Do an analysis on this topic",
        "conversation": [],
    }

    def generate(*, response_schema, user_prompt, **_kwargs):
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                return json.dumps({"search_terms": ["home solar panel prices"], "tool_calls": []})
            case "Grouping":
                return json.dumps({"clusters": [{"title": "Prices", "source_ids": ["S1"]}]})
            case "Review":
                return json.dumps({"findings": [], "gaps": [], "follow_up": {"search_terms": [], "tool_calls": []}})
            case _:
                # The writer produced no H1 at all.
                return "## Executive Summary\n\nHome solar pays back faster this year. [S1]"

    report = Reporter(SimpleNamespace(generate=generate), research_brief=brief).run_retrieval_loop(
        brief["objective"], as_of=datetime(2026, 12, 31, 14, 5),
    )
    assert report.startswith("# Compare solar options\n")
    assert "**Generated:** 2026-12-31 14:05\n" in report
    assert "**Question:** Compare solar panel options for a home.\n" in report


def test_ambiguous_watchlist_ticker_does_not_start_research(monkeypatch):
    monkeypatch.setitem(finance.config, "finance", {"watchlist": ["ASX:ACME", "NASDAQ:ACME"]})
    model = Mock()
    report = Reporter(model).run_retrieval_loop("Research my acme shares")
    assert "Which exchange should I use?" in report
    assert "`ACME:ASX`" in report and "`ACME:NASDAQ`" in report
    model.generate.assert_not_called()


def test_report_continues_after_summary_and_grouping_timeouts(monkeypatch):
    search = Mock(return_value=web_result("first", "slow", "last"))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
    })

    def generate(*, response_schema, user_prompt, generation_timeout, **_kwargs):
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                return '{"search_terms":["solar"],"tool_calls":[]}'
            case "Grouping":
                assert generation_timeout is None
                raise TimeoutError("Grouping timed out")
            case "Review":
                assert generation_timeout == 414.0
                assert data["clusters"] == {
                    "clusters": [{"title": "Retrieved evidence", "source_ids": ["S1", "S2"]}],
                }
                assert [item["title"] for item in data["evidence"]] == ["first", "last"]
                return '{"findings":[],"gaps":[],"follow_up":{"search_terms":[],"tool_calls":[]}}'
            case _ if "passage" in data:
                assert generation_timeout is None
                if data["source"] == "slow":
                    raise TimeoutError("Summary timed out")
                return data["passage"]
            case _:
                assert generation_timeout == 798.0
                return "# Solar options\n\nThe first source [S1] agrees with the last [S2]."

    report = Reporter(SimpleNamespace(generate=generate)).run_retrieval_loop("Compare solar options")
    assert report.startswith("# Solar options")
    assert "slow: a passage was omitted." in report
    assert "Topical grouping was unavailable; all collected sources were passed to Review." in report
    assert "https://example.test/first" in report
    assert "https://example.test/last" in report
    assert "https://example.test/slow" not in report


@pytest.mark.parametrize(("context", "review_requests", "writing_request"), [
    (18_432, [(2_304, 606.0), (4_608, 1182.0)], (4_608, 1182.0)),
    (24_576, [(3_072, 798.0), (6_144, 1566.0)], (6_144, 1566.0)),
    (65_536, [(8_192, 2078.0), (16_384, 4126.0)], (16_384, 4126.0)),
    (8_192, [(936, 264.0), (1_872, 498.0)], (936, 600.0)),
])
def test_report_scales_output_to_context_and_retries_truncated_review(
    monkeypatch, context, review_requests, writing_request,
):
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=lambda *_: web_result("solar")),
    })
    summary = ("Retained technical evidence. " * 40).strip()
    reviews = []
    writing = []

    def count_tokens(_system_prompt, user_prompt):
        return 7_000 if summary in user_prompt else 6_000

    def generate(*, response_schema, user_prompt, diagnostics, max_new_tokens, generation_timeout, **_kwargs):
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                return '{"search_terms":["solar"],"tool_calls":[]}'
            case "Grouping":
                return '{"clusters":[{"title":"Evidence","source_ids":["S1"]}]}'
            case "Review":
                evidence = json.loads(user_prompt.split("Input data:\n", 1)[1])["evidence"]
                assert [source["id"] for source in evidence] == ["S1"]
                reviews.append((max_new_tokens, generation_timeout))
                if len(reviews) == 1:
                    diagnostics["termination"] = "truncated"
                    return '{"findings": ['
                return '{"findings":[],"gaps":[],"follow_up":{"search_terms":[],"tool_calls":[]}}'
            case _ if "passage" in user_prompt:
                return summary
            case _:
                writing.append((max_new_tokens, generation_timeout))
                return "# Solar options\n\nThe source describes solar options [S1]."

    model = SimpleNamespace(context_tokens=context, count_research_tokens=count_tokens, generate=generate)
    report = Reporter(model).run_retrieval_loop("Compare solar options")
    assert report.startswith("# Solar options")
    assert reviews == [(tokens, pytest.approx(timeout)) for tokens, timeout in review_requests]
    assert writing == [(writing_request[0], pytest.approx(writing_request[1]))]


def test_reporter_attributes_generation_seconds_per_stage(monkeypatch):
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=lambda *_: web_result("solar")),
    })

    def generate(*, response_schema, user_prompt, **_kwargs):
        time.sleep(0.005)
        match response_schema and response_schema["title"]:
            case "RetrievalPlan":
                return '{"search_terms":["solar"],"tool_calls":[]}'
            case "Grouping":
                return '{"clusters":[{"title":"Evidence","source_ids":["S1"]}]}'
            case "Review":
                return '{"findings":[],"gaps":[],"follow_up":{"search_terms":[],"tool_calls":[]}}'
            case _ if "passage" in user_prompt:
                return "Solar evidence retained."
            case _:
                return "# Solar options\n\nThe source describes solar options [S1]."

    model = SimpleNamespace(
        context_tokens=8192, count_research_tokens=lambda *_: 500, generate=generate,
    )
    reporter = Reporter(model)
    assert reporter.run_retrieval_loop("Compare solar options").startswith("# Solar options")
    # Every model-calling stage is attributed, and each entry covers real
    # generation wall time — not zero-cost bookkeeping.
    assert {"Planning", "Review", "Writing the report"} <= set(reporter.stage_seconds)
    assert all(seconds >= 0.004 for seconds in reporter.stage_seconds.values())


@pytest.mark.parametrize("failure_stage", ["Review", "Synthesis"])
def test_incomplete_report_saves_notes_and_keeps_failed_status(tmp_path, monkeypatch, caplog, failure_stage):
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _names: {
        "external_information": SimpleNamespace(access_class="read", invoke=lambda *_: web_result("solar")),
    })
    monkeypatch.setattr(thinking_reports.notes_root, "get_notes_root", lambda: tmp_path)
    stages = {}
    drafts = []

    def generate(*, response_schema, generation_timeout, max_new_tokens, user_prompt, **_kwargs):
        stage = response_schema["title"] if response_schema else "Evidence summary"
        stages[stage] = (generation_timeout, max_new_tokens)
        match stage:
            case "RetrievalPlan":
                return '{"search_terms":["solar"],"tool_calls":[]}'
            case "Grouping":
                return '{"clusters":[{"title":"Evidence","source_ids":["S1"]}]}'
            case "Review":
                if failure_stage == "Review":
                    raise TimeoutError(f"LLM generation exceeded the {generation_timeout:.0f}s deadline")
                return '{"findings":[],"gaps":[],"follow_up":{"search_terms":[],"tool_calls":[]}}'
            case _ if "passage" not in json.loads(user_prompt.split("Input data:\n", 1)[1]):
                drafts.append(user_prompt)
                return "# Solar options\n\nThe only citation is to an unknown source [S999]."
            case _:
                return "Evidence from the solar source."

    def run(job, cancelled):
        return Reporter(
            SimpleNamespace(generate=generate), cancelled=cancelled,
            on_stage=lambda stage, progress: jobs.update_stage(job, stage, progress=progress),
        ).run_retrieval_loop(job.snapshot.task), ""

    terminal = threading.Event()
    jobs = BackgroundJobManager(
        run, save_result=thinking_reports.save_report, checkpoint_dir=tmp_path / "checkpoints",
        status_listener=lambda job: terminal.set() if job.status == JobStatus.FAILED else None,
    )
    job_id = jobs.submit("Compare solar options", origin_conversation_id="solar-chat")
    assert terminal.wait(3)
    job = jobs.status(job_id)
    assert job["status"] == JobStatus.FAILED
    assert job["partial_artifact_link"].endswith("-partial")
    report = thinking_reports.read_report(job)
    assert "https://example.test/solar" in report
    assert stages["Review"] == (414.0, 1536)
    assert stages["Grouping"][0] is None
    assert thinking_reports.report_artifact(jobs._jobs[job_id])["partial"] is True
    if failure_stage == "Review":
        assert job["error"] == "Review: the model request timed out."
        assert job["stage"] == "Analysing evidence"
        assert "**Review incomplete.**" in report
        assert "TimeoutError: LLM generation exceeded the 414s deadline" in caplog.text
    else:
        assert job["stage"] == "Synthesising report"
        assert "**Synthesis incomplete.**" in report
        assert "failed citation" in job["error"]
        assert len(drafts) == 2


@pytest.mark.parametrize("interrupt_at", ["second source", "second review", "writing"])
def test_research_resumes_from_saved_evidence_and_completed_rounds(monkeypatch, interrupt_at):
    search = Mock(side_effect=lambda _, args: web_result("first") if args["query"] == "round one" else
                  web_result("second", "third"))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda _: {
        "external_information": SimpleNamespace(access_class="read", invoke=search),
    })
    calls = []
    saved = {}
    paused = False

    def generate(*, response_schema, user_prompt, **_):
        nonlocal paused
        data = json.loads(user_prompt.split("Input data:\n", 1)[1])
        schema = response_schema["title"] if response_schema else None
        if schema == "RetrievalPlan":
            tag = "planning"
            result = '{"search_terms":["round one"],"tool_calls":[]}'
        elif schema in {"Grouping", "Review"}:
            ids = [source["id"] for source in data["evidence"]]
            first_round = ids == ["S1"]
            if schema == "Grouping":
                tag = "first grouping" if first_round else "second grouping"
                result = json.dumps({"clusters": [{"title": "Evidence", "source_ids": ids}]})
            else:
                tag = "first review" if first_round else "second review"
                result = json.dumps({"findings": [], "gaps": ["more"] if first_round else [],
                                     "follow_up": {"search_terms": ["round two"] if first_round else [],
                                                   "tool_calls": []}})
        elif "passage" in data:
            tag = data["source"] + " source"
            result = data["passage"]
        else:
            tag = "writing"
            result = "# Report\n\nEvidence from all three sources [S1, S2, S3]."
        calls.append(tag)
        if tag == interrupt_at and calls.count(tag) == 1:
            paused = True
        return result

    def save(state):
        saved.clear()
        saved.update(json.loads(json.dumps(state)))

    model = SimpleNamespace(generate=generate)
    with pytest.raises(ReportInterrupted):
        Reporter(model, cancelled=lambda: paused).run_retrieval_loop("Compare evidence", save_checkpoint=save)
    paused = False
    report = Reporter(model).run_retrieval_loop("Compare evidence", checkpoint=saved, save_checkpoint=save)

    assert "Evidence from all three sources" in report
    assert search.call_count == 2
    for tag in ("planning", "first source", "second source", "third source",
                "first grouping", "second grouping", "first review", "second review", "writing"):
        assert calls.count(tag) == (2 if tag == interrupt_at else 1)


def test_run_tool_calls_overlaps_independent_calls_and_keeps_plan_order(monkeypatch):
    events = {}

    def slow_invoke(_args, _kwargs):
        events["slow_start"] = time.monotonic()
        time.sleep(0.3)
        events["slow_end"] = time.monotonic()
        return ThinkingResult("Slow finding.", scope="Public market data.")

    def fast_invoke(_args, _kwargs):
        events["fast_start"] = time.monotonic()
        return ThinkingResult("Fast finding.", scope="Public exchange rates.")

    monkeypatch.setattr(capabilities, "native_capabilities", lambda names: {
        name: SimpleNamespace(access_class="read", invoke=invoke)
        for name, invoke in (
            ("get_finance_quote", slow_invoke), ("get_exchange_rate", fast_invoke),
        ) if name in names
    })
    reporter = Reporter(SimpleNamespace(generate=Mock()))
    reporter.listing = ""
    reporter.allowed_tools = {"get_finance_quote", "get_exchange_rate"}
    plan = RetrievalPlan(search_terms=[], tool_calls=[
        ToolCall(name="get_finance_quote", arguments={"symbol": "AVL"}),
        ToolCall(name="get_exchange_rate", arguments={"base": "EUR", "quote": "USD"}),
    ])
    records = list(reporter.run_tool_calls(plan, set(), [], fresh_web=False))

    # Grounding keeps the sequence the model planned, even though the calls ran
    # concurrently.
    assert [record.title for record in records] == [
        'get_finance_quote({"symbol":"AVL"})',
        'get_exchange_rate({"base":"EUR","quote":"USD"})',
    ]
    assert [record.text for record in records] == [
        "Public market data.\n\nSlow finding.",
        "Public exchange rates.\n\nFast finding.",
    ]
    # The second call started while the first was still in flight: only true
    # when the fan-out actually overlaps the invokes.
    assert events["fast_start"] < events["slow_end"]


def test_run_tool_calls_reports_a_failing_call_without_dropping_its_sibling(monkeypatch):
    def boom(_args, _kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(capabilities, "native_capabilities", lambda names: {
        "get_finance_quote": SimpleNamespace(access_class="read", invoke=boom),
        "get_exchange_rate": SimpleNamespace(
            access_class="read", invoke=lambda *_: ThinkingResult("Rate ok.", scope="Public exchange rates."),
        ),
    })
    reporter = Reporter(SimpleNamespace(generate=Mock()))
    reporter.listing = ""
    reporter.allowed_tools = {"get_finance_quote", "get_exchange_rate"}
    plan = RetrievalPlan(search_terms=[], tool_calls=[
        ToolCall(name="get_finance_quote", arguments={"symbol": "AVL"}),
        ToolCall(name="get_exchange_rate", arguments={"base": "EUR", "quote": "USD"}),
    ])
    issues = []
    records = list(reporter.run_tool_calls(plan, set(), issues, fresh_web=False))

    assert [record.text for record in records] == ["Public exchange rates.\n\nRate ok."]
    assert any("get_finance_quote" in issue and "RuntimeError" in issue for issue in issues)


def test_run_tool_calls_deduplicates_repeated_calls_before_the_fan_out(monkeypatch):
    invoke = Mock(return_value=ThinkingResult("One finding.", scope="Public exchange rates."))
    monkeypatch.setattr(capabilities, "native_capabilities", lambda names: {
        "get_exchange_rate": SimpleNamespace(access_class="read", invoke=invoke),
    })
    reporter = Reporter(SimpleNamespace(generate=Mock()))
    reporter.listing = ""
    reporter.allowed_tools = {"get_exchange_rate"}
    arguments = {"base": "EUR", "quote": "USD"}
    plan = RetrievalPlan(search_terms=[], tool_calls=[
        ToolCall(name="get_exchange_rate", arguments=dict(arguments)),
        ToolCall(name="get_exchange_rate", arguments=dict(arguments)),
    ])
    records = list(reporter.run_tool_calls(plan, set(), [], fresh_web=False))

    assert [record.text for record in records] == ["Public exchange rates.\n\nOne finding."]
    invoke.assert_called_once_with([], arguments)


def test_run_tool_calls_preserves_caller_context_for_parallel_tools(monkeypatch):
    from core.satellite_context import current_response_language

    seen = {"languages": []}

    def invoke(_args, _kwargs):
        seen["languages"].append(current_response_language.get())
        return ThinkingResult("Localised finding.", scope="Public market data.")

    monkeypatch.setattr(capabilities, "native_capabilities", lambda names: {
        "get_finance_quote": SimpleNamespace(access_class="read", invoke=invoke),
        "get_exchange_rate": SimpleNamespace(access_class="read", invoke=invoke),
    })
    reporter = Reporter(SimpleNamespace(generate=Mock()))
    reporter.listing = ""
    reporter.allowed_tools = {"get_finance_quote", "get_exchange_rate"}
    plan = RetrievalPlan(search_terms=[], tool_calls=[
        ToolCall(name="get_finance_quote", arguments={"symbol": "AVL"}),
        ToolCall(name="get_exchange_rate", arguments={"base": "EUR", "quote": "USD"}),
    ])
    token = current_response_language.set("fr")
    try:
        records = list(reporter.run_tool_calls(plan, set(), [], fresh_web=False))
    finally:
        current_response_language.reset(token)

    # Pool workers do not inherit contextvars automatically; each must carry
    # the caller's snapshot so localised tools behave as they would inline.
    assert seen["languages"] == ["fr", "fr"]
    assert len(records) == 2
