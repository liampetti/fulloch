"""Agent-loop behavior with deterministic model, search, and playback services."""

import json
from contextlib import contextmanager
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from core import agent_loop as al
from core.agent_search import normalise_search_query
from core.tts_session import TtsSession
from core.turn_stats import TurnStats
from tools.tool_registry import ThinkingResult, ToolRegistry
from utils.response_language import response


@pytest.fixture
def turn(monkeypatch):
    history = []
    events = []
    active_watchdogs = []
    watchdogs = []
    session = TtsSession()
    registry = ToolRegistry()
    search = Mock(return_value="User question: raw search snippets")
    save = Mock(return_value="Saved the note.")
    registry.register_tool(lambda query: search(query), name="external_information")
    registry.register_tool(lambda text: save(text), name="append_to_today")
    monkeypatch.setattr(al, "tool_registry", registry)
    monkeypatch.setattr(al.intents, "tool_registry", registry)
    catch = Mock(return_value=None)
    monkeypatch.setattr(al, "catchAll", catch)

    real_watchdog = al.ThinkingWatchdog

    @contextmanager
    def watchdog(clips, *args, **kwargs):
        entry = (clips, kwargs["max_stalls"])
        watchdogs.append(entry)
        active_watchdogs.append(entry)
        try:
            with real_watchdog(clips, *args, **kwargs):
                yield
        finally:
            active_watchdogs.pop()

    monkeypatch.setattr(al, "ThinkingWatchdog", watchdog)
    host = SimpleNamespace(
        llm_enabled=True,
        grammar=None,
        wakeword_name="Fulloch",
        tts_session=session,
        replan_stall_cache=[],
        web_search_stall_cache=[(["search clip"], 24000)],
        note_write_stall_cache=[],
        _turn_local=SimpleNamespace(sink=None, tts_active_event=None),
        _history_for=lambda satellite: history,
        _trim_history=Mock(),
        _compact_completed_turns=Mock(),
        _emit_agent_event=Mock(),
        _record_spoken=Mock(),
        _play_random_ack=Mock(),
        _note_llm_remote_status=Mock(),
        _generate_with_context_recovery=Mock(),
        _summarise_search_result=Mock(return_value="Grounded findings."),
        _speak_tool_unavailable_fallback=Mock(return_value="Tool unavailable."),
        play_chunks=Mock(side_effect=lambda *args, **kwargs: events.append("play")),
    )
    stats = TurnStats()
    return SimpleNamespace(
        host=host, history=history, events=events, search=search, save=save,
        catch=catch, session=session, stats=stats, watchdogs=watchdogs,
        active_watchdogs=active_watchdogs,
        loop=al.AgentLoop(host, session=session, source="text", stats=stats),
    )


def _search(query="latest news"):
    return {"intent": "external_information", "args": [query]}


def _emissions(turn, *emissions):
    turn.host._generate_with_context_recovery.side_effect = [
        json.dumps(emission) if isinstance(emission, dict) else emission
        for emission in emissions
    ]


@pytest.mark.parametrize("found", [True, False])
def test_current_sports_score_uses_the_structured_lookup_and_preserves_requested_day(turn, found):
    result = ThinkingResult(
        "Jazz 94, Lakers 109." if found else "No verified score.",
        scope="Google Sports match observation.",
        status="evidence" if found else "rejected",
        evidence={"window": "today", "matches": [{"id": "/g/game"}]} if found else {},
    )
    get_scores = Mock(return_value=result)
    al.tool_registry.register_tool(lambda query, when: get_scores(query, when), name="get_sports_scores")
    _emissions(
        turn,
        {"actions": [_search("Lakers")]},
        {"reply": "The Lakers won 109 to 94."},
        {"reply": "The Lakers won 109 to 94."},
    )
    reply = turn.loop.run("What is the score of the Lakers game today?")

    get_scores.assert_called_once_with("Lakers", "today")
    turn.search.assert_not_called()
    if found:
        assert "109 to 94" in reply
    else:
        assert "couldn't verify" in reply
        assert "109 to 94" not in reply


def test_sports_follow_up_cannot_reuse_an_old_score_without_a_lookup(turn):
    turn.history.extend([
        {"role": "user", "content": "What is the score of the Lakers game?"},
        {"role": "assistant", "content": '{"reply": "The Lakers lead 10 to 4."}'},
    ])
    scores = Mock(return_value=ThinkingResult(
        "Jazz 94, Lakers 109.", scope="Google Sports match observation.",
        evidence={"window": "today", "matches": [{"id": "/g/game"}]},
    ))
    al.tool_registry.register_tool(lambda query, when: scores(query, when), name="get_sports_scores")
    _emissions(
        turn,
        {"reply": "Still 10 to 4."},
        {"actions": [{"intent": "get_sports_scores", "args": ["Lakers", "latest"]}]},
        {"reply": "It is now 109 to 94."},
    )

    assert turn.loop.run("What about now?") == "It is now 109 to 94."
    scores.assert_called_once_with("Lakers", "today")


@pytest.mark.parametrize("day,summary,expected", [
    ("2026-12-11", "The Lakers lead 109 to 94 in today's game.", "The Lakers lead 109 to 94 in today's game."),
    ("2026-12-11", "The snippets don't answer this.", response("agent_sports_score_unverified")),
    ("2026-12-10", "The Lakers lead 109 to 94 in today's game.", response("agent_sports_score_unverified")),
])
def test_sports_without_serpapi_requires_web_evidence(turn, monkeypatch, day, summary, expected):
    from utils import local_time

    monkeypatch.setattr(local_time, "today", lambda: date(2026, 12, 11))
    turn.search.return_value = ThinkingResult(
        "User question: raw sports snippets", scope="SearXNG snippets.",
        evidence={"sources": [{"evidence": f"{day}: Jazz 94, Lakers 109."}]},
    )
    turn.host._summarise_search_result.return_value = summary
    _emissions(
        turn,
        {"reply": "The Lakers lead 130 to 110."},
        {"actions": [_search("Lakers score today")]},
        {"reply": "The Lakers lead 130 to 110."},
        {"reply": "The Lakers lead 130 to 110."},
    )
    assert turn.loop.run("What is the score of the Lakers game today?") == expected
    turn.search.assert_called_once_with("Lakers score today")
    if day == "2026-12-10":
        turn.host._summarise_search_result.assert_not_called()


@pytest.mark.parametrize("prompt,expected", [
    ("What is the score of the Lakers game today?", response("agent_sports_score_unverified")),
    ("What is a basketball?", "A ball used to play basketball."),
])
def test_no_live_providers_does_not_disable_general_knowledge(turn, monkeypatch, prompt, expected):
    original = al.tool_registry.is_available
    monkeypatch.setattr(al.tool_registry, "is_available", lambda name: name != "external_information" and original(name))
    answer = "The Lakers lead 130 to 110." if "score" in prompt else "A ball used to play basketball."
    _emissions(turn, {"reply": answer}, {"reply": answer})
    assert turn.loop.run(prompt) == expected
    turn.search.assert_not_called()


def test_unverifiable_score_returns_a_caveated_memory_answer(turn, monkeypatch):
    original = al.tool_registry.is_available
    monkeypatch.setattr(al.tool_registry, "is_available", lambda name: name != "external_information" and original(name))
    _emissions(
        turn,
        {"reply": "The Lakers lead 130 to 110."},
        {"reply": "Based on my memory the Lakers have been strong this season, "
                  "but I have no current information to verify today's score."},
    )

    reply = turn.loop.run("What is the score of the Lakers game today?")

    assert "no current information" in reply
    assert "strong this season" in reply
    assert "130 to 110" not in reply


def test_search_stall_precedes_dispatch_and_summary_is_in_history_before_replan(turn):
    turn.catch.return_value = {"actions": [_search()]}

    def search(query):
        turn.events.append("search")
        return "User question: raw search snippets"

    def summarise(raw, cancel_check, *, stats):
        assert raw == "User question: raw search snippets"
        assert turn.active_watchdogs == [(turn.host.web_search_stall_cache, 2)]
        turn.events.append("summary")
        return "Grounded findings."

    def generate(**kwargs):
        assert turn.active_watchdogs == [(turn.host.replan_stall_cache, 0)]
        assert {"role": "tool", "name": "external_information", "content": "Grounded findings."} in kwargs["history"]
        assert "raw search snippets" not in json.dumps(kwargs["history"])
        turn.events.append("replan")
        return '{"reply": "Ungrounded replacement."}'

    turn.search.side_effect = search
    turn.host._summarise_search_result.side_effect = summarise
    turn.host._generate_with_context_recovery.side_effect = generate

    assert turn.loop.run("Find the latest news") == "Grounded findings."
    assert turn.events == ["play", "search", "summary", "replan"]
    assert turn.history[-1] == {"role": "assistant", "content": '{"reply": "Grounded findings."}'}
    turn.catch.assert_called_once_with("Find the latest news")
    turn.search.assert_called_once_with("latest news")
    assert turn.stats.tool_dispatches == 1


def test_translated_current_news_requires_search_before_answering(turn):
    query = "What was the news in Germany today? Tell me in German"
    _emissions(
        turn,
        {"reply": "Erfundene Nachrichten."},
        {"actions": [_search("today's news in Germany")]},
        {"reply": "Die bestätigten Nachrichten aus Deutschland."},
    )
    turn.host._summarise_search_result.return_value = "Verified news in Germany today."

    assert turn.loop.run(query) == "Die bestätigten Nachrichten aus Deutschland."
    turn.search.assert_called_once_with("today's news in Germany")
    assert turn.host._generate_with_context_recovery.call_count == 3
    assert any(item.get("name") == "live_fact_guard" for item in turn.history)
    assert not any("Erfundene Nachrichten" in str(item.get("content", "")) for item in turn.history)


def test_translated_current_news_does_not_return_guess_after_repair_fails(turn):
    _emissions(
        turn,
        {"reply": "Erfundene Nachrichten."},
        {"reply": "Noch mehr erfundene Nachrichten."},
        {"reply": "Noch mehr erfundene Nachrichten."},
    )

    result = turn.loop.run("What was the news in Germany today? Tell me in German")

    assert "couldn't verify" in result
    assert "Nachrichten" not in result
    turn.search.assert_not_called()


def test_current_research_acknowledgement_is_replaced_with_real_deep_think_dispatch(turn):
    query = "can you find latest info on trending local models with 9B parameters? Keep sources recent"
    queued = Mock(return_value="Research queued.")
    al.tool_registry.register_tool(queued, name="deep_think")
    _emissions(turn, {"reply": "I'll look into that and let you know when I'm done."})

    result = turn.loop.run(query)

    assert result == "Research queued."
    queued.assert_called_once_with(query)
    assert turn.stats.tool_dispatches == 1


@pytest.mark.parametrize("prompt", [
    "search web and cross check your information",
    "do a new search and check",
    "double check that",
])
def test_contextual_cross_check_request_dispatches_fresh_web_search(turn, prompt):
    topic = "what does the green C mean on the Harbour Example Cars timing screen?"
    turn.history.append({"role": "user", "content": topic})
    turn.host._generate_with_context_recovery.return_value = '{"reply":"Cross-checked results."}'

    assert turn.loop.run(prompt) == "Grounded findings."

    turn.search.assert_called_once_with(topic)
    assert turn.stats.tool_dispatches == 1


def test_unchanged_search_plan_stops_after_one_no_progress_correction(turn):
    from core.assistant import Assistant

    turn.host._record_spoken.side_effect = lambda spoken: Assistant._record_spoken(turn.host, spoken)
    repeated = {"actions": [_search("Harbour green C Example Cars timing") ]}
    _emissions(turn, *([repeated] * 8))

    result = turn.loop.run("Search web and cross-check the Harbour green C meaning")

    assert turn.search.call_count == 1
    assert turn.host._generate_with_context_recovery.call_count < 6
    assert "Grounded findings." in result
    assert "repeated without a new result" in result
    assert turn.host._emit_agent_event.call_args_list[-1].args[1]["intent"] == "plan_guard"
    assert turn.history.count({"role": "assistant", "content": json.dumps({"reply": result})}) == 1


def test_search_summary_survives_a_follow_up_note_write(turn):
    turn.catch.return_value = {"actions": [_search()]}
    _emissions(turn, {"actions": [{"intent": "append_to_today", "args": ["Grounded findings."]}]})

    assert turn.loop.run("Find news and save it") == "Grounded findings. Saved the note."
    turn.save.assert_called_once_with("Grounded findings.")
    turn.host._record_spoken.assert_called_once_with("Grounded findings. Saved the note.")


def test_search_summary_preserves_failed_note_write_on_reply_replan(turn):
    turn.catch.return_value = {"actions": [_search()]}
    turn.save.return_value = "Reactive question: Couldn't save the note."
    _emissions(
        turn,
        {"actions": [{"intent": "append_to_today", "args": ["Grounded findings."]}]},
        {"reply": "I've saved this to your notes."},
    )

    expected = "Grounded findings. Couldn't save the note."
    assert turn.loop.run("Find news and save it") == expected
    turn.save.assert_called_once_with("Grounded findings.")
    assert turn.host._generate_with_context_recovery.call_count == 2
    assert json.loads(turn.history[-1]["content"]) == {"reply": expected}


def test_search_preserves_bundled_goals_but_never_executes_stale_arguments(turn):
    turn.catch.return_value = {"actions": [
        _search(), {"intent": "append_to_today", "args": ["Unresearched guess"]},
    ]}
    turn.host._generate_with_context_recovery.return_value = '{"reply": "Done"}'

    answer = turn.loop.run("Find the news and save it")
    assert "Grounded findings." in answer
    assert "Not completed: append to today." in answer
    turn.save.assert_not_called()
    assert turn.host._generate_with_context_recovery.call_count == al.MAX_AGENT_CALLS_PER_TURN - 1
    assert '"needs_revision": true' in turn.host._generate_with_context_recovery.call_args.kwargs["history"][-1]["content"]


@pytest.mark.parametrize("query,dispatches", [(" Latest  NEWS! ", 1), ("weather tomorrow", 2)])
def test_search_cache_reuses_only_equivalent_queries(turn, query, dispatches):
    turn.catch.return_value = {"actions": [_search()]}
    turn.loop.on_slm_start = Mock()
    _emissions(turn, {"actions": [_search(query)]}, {"reply": "Done"})

    assert turn.loop.run("Find the news") == "Grounded findings."
    assert turn.search.call_args_list == [call("latest news")] + (
        [call(query)] if dispatches == 2 else []
    )
    assert turn.host._summarise_search_result.call_count == dispatches
    assert turn.host.play_chunks.call_count == dispatches
    assert turn.stats.tool_dispatches == dispatches
    assert turn.host._generate_with_context_recovery.call_count == 2
    turn.loop.on_slm_start.assert_called_once_with()


def test_search_cache_is_scoped_to_one_turn(turn):
    turn.catch.return_value = {"actions": [_search()]}
    _emissions(turn, {"reply": "Done"}, {"reply": "Done"})

    assert turn.loop.run("Find the news") == "Grounded findings."
    assert turn.loop.run("Find the news again") == "Grounded findings."
    assert turn.search.call_args_list == [call("latest news"), call("latest news")]
    assert turn.host._summarise_search_result.call_count == 2


@pytest.mark.parametrize("retry_query", ["latest news", "major headlines today"])
@pytest.mark.parametrize("first_status", ["rejected", "evidence"])
def test_failed_search_retry_returns_only_successful_summary(turn, retry_query, first_status):
    turn.catch.return_value = {"actions": [_search()]}
    turn.search.side_effect = [
        ThinkingResult("User question: no usable snippets", status=first_status, scope="Sources."),
        ThinkingResult("User question: useful snippets", status="evidence", scope="Sources found."),
    ]
    turn.host._summarise_search_result.side_effect = [
        "I'm not able to answer this. The snippets do not contain news.",
        "Today's headlines include a major discovery.",
    ]
    _emissions(turn, {"actions": [_search(retry_query)]},
               {"reply": "I'm not able to answer this. Today's headlines include a major discovery."})

    assert turn.loop.run("Summarise today's news") == "Today's headlines include a major discovery."
    assert turn.search.call_count == 2


def test_unresolved_search_failure_is_still_reported(turn):
    turn.catch.return_value = {"actions": [_search()]}
    turn.search.return_value = ThinkingResult(
        "User question: no usable snippets", status="rejected", scope="No sources."
    )
    turn.host._summarise_search_result.return_value = "I couldn't find any news."
    _emissions(turn, {"reply": "I couldn't find any news."})

    assert "couldn't find any news" in turn.loop.run("Summarise today's news")


def test_separate_failed_search_is_not_hidden_by_success(turn):
    turn.catch.return_value = {"actions": [_search("news"), _search("weather")]}
    turn.search.side_effect = [
        ThinkingResult("User question: no news", status="rejected", scope="No sources."),
        ThinkingResult("User question: weather", status="evidence", scope="Sources found."),
    ]
    turn.host._summarise_search_result.side_effect = [
        "I can't answer from these sources.", "The forecast is sunny.",
    ]
    _emissions(turn, {"actions": [_search("weather")]}, {"reply": "The forecast is sunny."})

    answer = turn.loop.run("Find news and weather")
    assert "can't answer" in answer
    assert "forecast is sunny" in answer


def test_cancellation_during_search_stall_prevents_dispatch(turn):
    turn.catch.return_value = {"actions": [_search()]}
    turn.host.play_chunks.side_effect = lambda *args, **kwargs: turn.session.stop()

    assert turn.loop.run("Find the news") == ""
    turn.search.assert_not_called()
    turn.host._summarise_search_result.assert_not_called()
    turn.host._generate_with_context_recovery.assert_not_called()


def test_cancellation_during_summary_does_not_publish_findings_or_replan(turn):
    turn.catch.return_value = {"actions": [_search()]}

    def summarise(*args, **kwargs):
        turn.session.stop()
        return "Cancelled findings."

    turn.host._summarise_search_result.side_effect = summarise
    assert turn.loop.run("Find the news") == ""
    assert not any(message["role"] == "tool" for message in turn.history)
    turn.host._generate_with_context_recovery.assert_not_called()
    assert turn.active_watchdogs == []


def test_search_call_cap_preserves_all_distinct_findings(turn):
    turn.catch.return_value = {"actions": [_search("first query")]}
    turn.host._summarise_search_result.side_effect = ["First findings.", "Latest findings."]
    _emissions(turn, *[
        {"actions": [_search("second query")]}
        for _ in range(al.MAX_AGENT_CALLS_PER_TURN - 1)
    ])

    result = turn.loop.run("Research the news")
    assert result.startswith("First findings. Latest findings.")
    assert "repeated without a new result" in result
    assert turn.search.call_count == 2
    assert turn.host._summarise_search_result.call_count == 2
    turn.host._record_spoken.assert_called_once_with(result)


def test_agent_generation_runs_inside_progress_watchdog(turn):
    turn.loop.on_slm_start = Mock()

    def generate(**kwargs):
        turn.loop.on_slm_start.assert_called_once_with()
        assert turn.active_watchdogs == [(turn.host.replan_stall_cache, 1)]
        return '{"reply": "An answer."}'

    turn.host._generate_with_context_recovery.side_effect = generate
    assert turn.loop.run("Explain clouds") == "An answer."
    assert turn.active_watchdogs == []
    assert turn.watchdogs == [(turn.host.replan_stall_cache, 1)]


def test_prose_emission_is_returned_as_reply(turn):
    _emissions(turn, "  A plain prose answer.  ")
    assert turn.loop.run("Explain clouds") == "A plain prose answer."
    assert turn.history[-1]["content"] == '{"reply": "A plain prose answer."}'


@pytest.mark.parametrize("emission", ["", '{"reply":', '[{"intent":'])
def test_empty_or_fragmented_emission_requests_clarification(turn, emission):
    _emissions(turn, emission)
    assert turn.loop.run("Explain clouds") in {"Sorry, can you repeat that", "I don't understand"}
    turn.search.assert_not_called()
    turn.save.assert_not_called()


def test_real_tool_result_replaces_bundled_confirmation(turn):
    _emissions(turn, {"actions": [
        {"intent": "append_to_today", "args": ["A fact"]},
        {"intent": "reply", "args": ["I've saved this to your notes."]},
    ]})

    assert turn.loop.run("Remember a fact") == "Saved the note."
    turn.save.assert_called_once_with("A fact")
    assert not any("I've saved this" in entry["content"] for entry in turn.history)
    turn.host._speak_tool_unavailable_fallback.assert_not_called()


@pytest.mark.parametrize("unknown_first", [False, True])
def test_unknown_tool_blocks_entire_batch_before_side_effects(turn, unknown_first):
    actions = [
        {"intent": "append_to_today", "args": ["A fact"]},
        {"intent": "invented_tool", "args": []},
    ]
    _emissions(turn, {"actions": list(reversed(actions)) if unknown_first else actions})

    answer = turn.loop.run("Do these tasks")
    assert answer.startswith("Tool unavailable.")
    assert "Not completed:" in answer
    turn.save.assert_not_called()
    turn.search.assert_not_called()
    turn.host._speak_tool_unavailable_fallback.assert_called_once_with(
        turn.session, "text", satellite_id=None,
    )
    assert turn.stats.tool_dispatches == 0


@pytest.mark.parametrize("args,expected", [
    (["  Today's News!  "], "today's news"),
    (["the   latest  news"], "the latest news"),
    ([], "__default__"),
    ([123], None),
    ({"query": "Latest News!"}, "latest news"),
    ({}, "__default__"),
    ("Today's News", "today's news"),
])
def test_normalise_search_query(args, expected):
    assert normalise_search_query(args) == expected


def test_search_and_unavailable_phrase_caches_have_dedicated_pools():
    from core.assistant import ACK_CACHE_ATTRS, STARTUP_CACHE_SPECS
    from utils.phrases import TOOL_UNAVAILABLE_PHRASES, WEB_SEARCH_PHRASES

    specs = {attr: pool for attr, pool, _ in STARTUP_CACHE_SPECS}
    assert "web_search_stall_cache" not in ACK_CACHE_ATTRS
    assert specs["web_search_stall_cache"] == WEB_SEARCH_PHRASES
    assert specs["tool_unavailable_cache"] == TOOL_UNAVAILABLE_PHRASES


@pytest.mark.parametrize("source,cached", [("voice", True), ("voice", False), ("text", True)])
def test_tool_unavailable_fallback_records_phrase_and_avoids_double_playback(source, cached):
    from core.assistant import Assistant
    from utils.phrases import TOOL_UNAVAILABLE_PHRASES

    session = TtsSession()
    host = SimpleNamespace(
        tool_unavailable_cache=[(["clip"], 24000)] if cached else [],
        _record_spoken=Mock(), _emit_turn_event=Mock(), play_chunks=Mock(),
    )
    result = Assistant._speak_tool_unavailable_fallback(host, session, source, "kitchen")
    phrase = TOOL_UNAVAILABLE_PHRASES[0]
    host._record_spoken.assert_called_once_with(phrase)
    if source == "voice" and cached:
        assert result == ""
        host.play_chunks.assert_called_once_with(["clip"], 24000, session=session)
        host._emit_turn_event.assert_called_once_with(
            "assistant", phrase, "voice", satellite_id="kitchen",
        )
    else:
        assert result == phrase
        host.play_chunks.assert_not_called()
        host._emit_turn_event.assert_not_called()
