"""Agent-loop behavior with deterministic model, search, and playback services."""

import json
from contextlib import contextmanager
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from core import agent_loop as al
from core.agent_search import (
    SearchTopicLedger,
    TurnSearch,
    dated_score_search,
    normalise_search_query,
    parse_summary_contract,
    search_cache_key,
)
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
    # No excerpt covers today: the fallback keeps yesterday's result and the
    # summary delivers it dated instead of rejecting the turn.
    ("2026-12-10", "The latest result I found is from 2026-12-10: Jazz 94, Lakers 109.",
     "The latest result I found is from 2026-12-10: Jazz 94, Lakers 109."),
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
    turn.host._summarise_search_result.assert_called_once()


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


def test_identical_failing_lookup_is_not_dispatched_a_third_time(turn):
    # A failed read is never cached, so every repeat looks like "new progress"
    # to the observation counter. The per-action dispatch count must stop the
    # third identical provider call even while observations keep growing.
    turn.search.return_value = ThinkingResult(
        "User question: no usable snippets", status="rejected", scope="No sources."
    )
    repeated = {"actions": [_search("Harbour green C Example Cars timing")]}
    _emissions(turn, repeated, repeated, repeated)

    result = turn.loop.run("Search web and cross-check the Harbour green C meaning")

    assert turn.search.call_count == 2
    assert "repeated without a new result" in result
    assert turn.host._generate_with_context_recovery.call_count == 3


def test_stuck_failing_lookup_offers_a_framed_answer_instead_of_a_blocker(turn):
    turn.search.return_value = ThinkingResult(
        "User question: no usable snippets", status="rejected", scope="No sources."
    )
    stuck = {"actions": [_search("Australia vs New Zealand test cricket")]}
    _emissions(
        turn,
        stuck, stuck, stuck,
        {"reply": "I can't confirm the result of that match yet."},
        {"reply": "I can't confirm the result — my memory says the series has been close, "
                  "but I have no current information to verify the latest play."},
    )

    result = turn.loop.run("What is the score of the Australia vs New Zealand test match today?")

    assert turn.search.call_count == 2
    assert "no current information" in result
    assert "repeated without a new result" not in result
    # The framing guard is per-call repair context: the retry sees it, the
    # live history does not.
    calls = [call.kwargs["history"] for call in turn.host._generate_with_context_recovery.call_args_list]
    assert any(any(item.get("name") == "live_fact_guard" for item in call) for call in calls)
    assert all(item.get("name") != "live_fact_guard" for item in turn.history)


def test_framed_draft_survives_the_final_iteration_without_canned_replacement(turn):
    # The production failure: a good, honestly caveated model reply on the last
    # iteration was replaced by the canned unverified-score text because the
    # repair/framing retries were exhausted. A framed draft must be delivered.
    turn.search.return_value = ThinkingResult(
        "User question: no usable snippets", status="rejected", scope="No sources."
    )
    _emissions(
        turn,
        {"actions": [_search("Australia test match")]},
        {"actions": [_search("New Zealand test cricket score")]},
        {"actions": [_search("Perth test match result")]},
        {"actions": [_search("Australia vs New Zealand latest")]},
        {"actions": [_search("test cricket today score")]},
        {"reply": "I can't confirm the latest score — I have no current information to verify it, "
                  "but the match was expected to be close."},
    )

    result = turn.loop.run("What is the score of the Australia vs New Zealand test match today?")

    assert turn.search.call_count == 5
    # The framed draft is delivered on the final iteration: the model's own
    # caveat survives, so the reply was not discarded in favour of the canned
    # unverified-score fallback. The failed-lookup notice may still precede the
    # answer — that disclosure (and its blocked-step surfacing) predates this
    # change and stays useful because it points to where to check.
    assert "the match was expected to be close" in result
    assert "no current information" in result
    assert turn.host._generate_with_context_recovery.call_count == al.MAX_AGENT_CALLS_PER_TURN


def test_premature_reply_with_only_pending_lookups_drops_the_incomplete_notice(turn):
    # An optional lookup that never ran must not append an incomplete-work
    # notice; the grounded findings already answer the question.
    turn.catch.return_value = {"actions": [
        _search("Harbour green C timing"), _search("Harbour green C meaning"),
    ]}
    turn.host._generate_with_context_recovery.return_value = '{"reply": "Done"}'

    result = turn.loop.run("Search web and cross-check the Harbour green C meaning")

    assert "Grounded findings." in result
    assert "couldn't finish the remaining steps" not in result
    assert "Not completed" not in result
    assert turn.search.call_count == 1


def test_sports_retry_explores_a_different_window_after_a_provider_miss(turn):
    # The user's explicit window governs the first plan; a retry may explore
    # another window, and a fresh result still verifies a current-ish request.
    scores = Mock(side_effect=[
        ThinkingResult("No verified score.", scope="Google Sports match observation.",
                       status="rejected", evidence={}),
        ThinkingResult("Jazz 94, Lakers 109.", scope="Google Sports match observation.",
                       status="evidence", evidence={"window": "latest", "matches": [{"id": "/g/game"}]}),
    ])
    al.tool_registry.register_tool(lambda query, when: scores(query, when), name="get_sports_scores")
    _emissions(
        turn,
        {"actions": [{"intent": "get_sports_scores", "args": ["Lakers", "today"]}]},
        {"actions": [{"intent": "get_sports_scores", "args": ["Lakers", "latest"]}]},
        {"reply": "The Lakers won 109 to 94."},
    )

    reply = turn.loop.run("What is the score of the Lakers game today?")

    assert scores.call_args_list == [call("Lakers", "today"), call("Lakers", "latest")]
    assert "109 to 94" in reply


def test_sports_provider_miss_can_escape_to_web_search_on_retry(turn):
    # A lone web-search retry must not be rewritten back into the provider
    # that just failed; a successful web lookup verifies the score too.
    scores = Mock(return_value=ThinkingResult(
        "No verified score.", scope="Google Sports match observation.",
        status="rejected", evidence={},
    ))
    al.tool_registry.register_tool(lambda query, when: scores(query, when), name="get_sports_scores")
    turn.host._summarise_search_result.return_value = "Latest reports say the Lakers won 109 to 94."
    _emissions(
        turn,
        {"actions": [{"intent": "get_sports_scores", "args": ["Lakers", "today"]}]},
        {"actions": [_search("Lakers game result")]},
        {"reply": "The Lakers won 109 to 94."},
    )

    reply = turn.loop.run("What is the score of the Lakers game today?")

    scores.assert_called_once_with("Lakers", "today")
    turn.search.assert_called_once_with("Lakers game result")
    assert "109 to 94" in reply


def test_search_stall_precedes_dispatch_and_answered_summary_delivers_directly(turn):
    turn.catch.return_value = {"actions": [_search()]}

    def search(query):
        turn.events.append("search")
        return "User question: raw search snippets"

    def summarise(raw, cancel_check, *, stats):
        assert raw == "User question: raw search snippets"
        assert turn.active_watchdogs == [(turn.host.web_search_stall_cache, 2)]
        turn.events.append("summary")
        return "Grounded findings."

    turn.search.side_effect = search
    turn.host._summarise_search_result.side_effect = summarise

    assert turn.loop.run("Find the latest news") == "Grounded findings."
    assert turn.events == ["play", "search", "summary"]
    turn.catch.assert_called_once_with("Find the latest news")
    turn.search.assert_called_once_with("latest news")
    assert turn.stats.tool_dispatches == 1
    # Phase 6: a lone answered lookup delivers its summary directly instead of
    # spending a replan generation paraphrasing it. The summarised answer is
    # the history entry; the raw snippets never reach the model view.
    turn.host._generate_with_context_recovery.assert_not_called()
    turn.host._record_spoken.assert_called_once_with("Grounded findings.")
    assert {"role": "tool", "name": "external_information", "content": "Grounded findings."} in turn.history
    assert "raw search snippets" not in json.dumps(turn.history)


def test_conflicting_summary_keeps_the_replan_generation(turn):
    """Phase 6: contradictory sources still hand control back to the agent."""
    turn.catch.return_value = {"actions": [_search()]}
    turn.host._summarise_search_result.return_value = (
        '{"status": "conflicting", "answer": "The sources disagree on this."}'
    )
    _emissions(turn, {"reply": "The sources disagree, so I can't confirm either."})

    assert turn.loop.run("Find the latest news") == "The sources disagree, so I can't confirm either."
    turn.host._generate_with_context_recovery.assert_called_once()
    # The conflicting answer still reaches the model view; it is never cached.
    assert {"role": "tool", "name": "external_information", "content": "The sources disagree on this."} in turn.history


def test_medical_lookup_flags_the_summariser_for_deliberate_mode(turn):
    """The medical live-fact requirement must reach the summariser call: it is
    the signal for thinking mode + the larger token budget that weighs snippets
    against clinical source authority."""
    seen = []

    def summarise(raw, cancel_check, *, stats):
        seen.append(al.current_medical_lookup.get())
        return "Grounded findings."

    turn.catch.return_value = {"actions": [_search("fear of glitter phobia name")]}
    turn.host._summarise_search_result.side_effect = summarise

    assert turn.loop.run("Is there a name for people who have a fear of glitter?") == "Grounded findings."
    assert seen == [True]


def test_ordinary_lookup_leaves_the_summariser_context_untouched(turn):
    seen = []

    def summarise(raw, cancel_check, *, stats):
        seen.append(al.current_medical_lookup.get())
        return "Grounded findings."

    turn.catch.return_value = {"actions": [_search()]}
    turn.host._summarise_search_result.side_effect = summarise

    assert turn.loop.run("Find the latest news") == "Grounded findings."
    assert seen == [False]


def _record_events(monkeypatch):
    events = []
    monkeypatch.setattr(al, "telemetry_event", lambda kind, **fields: events.append((kind, fields)))
    return events


def test_search_summary_event_records_status_chars_and_cache_reuse(turn, monkeypatch):
    events = _record_events(monkeypatch)
    _emissions(
        turn,
        {"actions": [_search("latest news"), {"intent": "append_to_today", "args": ["summary"]}]},
        {"actions": [_search("latest news")]},
        {"reply": "Done."},
    )
    turn.loop.run("Find the news and save it")

    summaries = [fields for kind, fields in events if kind == "search_summary"]
    assert len(summaries) == 2
    fresh, cached = summaries
    # Fresh lookup: contract status and the delivered answer length.
    assert fresh["cache"] is False
    assert fresh["status"] == "answered"
    assert fresh["chars"] == len("Grounded findings.")
    # The repeated query is served from the turn cache: no second search or
    # summarise call, and the event flags the reuse.
    assert cached["cache"] is True
    assert cached["status"] == "answered"
    assert cached["chars"] == fresh["chars"]
    assert turn.search.call_count == 1
    assert turn.host._summarise_search_result.call_count == 1


def test_reply_finalized_event_carries_work_counters(turn, monkeypatch):
    events = _record_events(monkeypatch)
    _emissions(turn, {"actions": [_search("BBC latest news")]}, {"reply": "Fresh findings."})
    # Not a research-routed prompt: the model-authored plan dispatches in the
    # foreground loop (a lone answered lookup then delivers directly).
    turn.loop.run("What is the latest news from the BBC?")

    finalized = next(fields for kind, fields in events if kind == "reply_finalized")
    # One event now answers "how much work did this turn take?" without
    # joining llm_start/tool_dispatch events.
    assert {"llm_calls", "dispatches", "prompt_profile"} <= set(finalized)
    assert finalized["dispatches"] == 1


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
    calls = [call.kwargs["history"] for call in turn.host._generate_with_context_recovery.call_args_list]
    assert any(any(item.get("name") == "live_fact_guard" for item in call) for call in calls)
    assert all(item.get("name") != "live_fact_guard" for item in turn.history)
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

    # "save it" keeps the request on the replan path (a lone answered lookup
    # would now deliver directly), so the repeated-plan guard stays exercised.
    result = turn.loop.run("Search web and cross-check the Harbour green C meaning and save it")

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
    # The save never ran: the canned honesty notice says so, and no
    # "Not completed" bookkeeping note is tagged onto the reply.
    assert "couldn't finish the remaining steps" in answer
    assert "Not completed" not in answer
    turn.save.assert_not_called()
    # The premature reply earns one targeted correction (via plan_progress
    # guidance); a second unchanged "Done" finalizes instead of burning the
    # whole call budget re-asking with unchanged evidence.
    assert turn.host._generate_with_context_recovery.call_count == 2
    assert '"needs_revision": true' in turn.host._generate_with_context_recovery.call_args.kwargs["history"][-1]["content"]
    assert "guidance" in turn.host._generate_with_context_recovery.call_args.kwargs["history"][-1]["content"]


@pytest.mark.parametrize("query,dispatches", [(" Latest  NEWS! ", 1), ("weather tomorrow", 2)])
def test_search_cache_reuses_only_equivalent_queries(turn, query, dispatches):
    turn.catch.return_value = {"actions": [_search()]}
    turn.loop.on_slm_start = Mock()
    _emissions(turn, {"actions": [_search(query)]}, {"reply": "Done"})

    # "save it" keeps the request on the replan path, so the second emission
    # reaches the cache (a lone answered lookup would now deliver directly).
    assert turn.loop.run("Find the news and save it") == "Grounded findings."
    assert turn.search.call_args_list == [call("latest news")] + (
        [call(query)] if dispatches == 2 else []
    )
    assert turn.host._summarise_search_result.call_count == dispatches
    assert turn.host.play_chunks.call_count == dispatches
    assert turn.stats.tool_dispatches == dispatches
    assert turn.host._generate_with_context_recovery.call_count == 2
    turn.loop.on_slm_start.assert_called_once_with()


def test_search_cache_is_shared_across_turns_for_follow_ups(turn):
    turn.catch.return_value = {"actions": [_search()]}
    _emissions(turn, {"reply": "Done"}, {"reply": "Done"})

    assert turn.loop.run("Find the news") == "Grounded findings."
    assert turn.loop.run("Find the news again") == "Grounded findings."
    # A follow-up turn reuses the answered lookup instead of paying for
    # another SearXNG round-trip and summariser call.
    assert turn.search.call_args_list == [call("latest news")]
    assert turn.host._summarise_search_result.call_count == 1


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

    # "save it" keeps the request on the replan path so the call cap and the
    # accumulation of distinct findings stay exercised.
    result = turn.loop.run("Research the news and save it")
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


@pytest.mark.parametrize("draft", [
    "From the search results, there are no travel alerts.",
    {"reply": "I don't have a web search tool available right now."},
])
def test_web_follow_up_reprompts_unconstrained_model_with_original_topic(turn, draft):
    topic = "Any issues with travelling to Fiji in April next year?"
    turn.history.extend([
        {"role": "user", "content": topic},
        {"role": "assistant", "content": "April is the end of cyclone season."},
        {"role": "user", "content": "Any current events that could affect travel?"},
        {"role": "assistant", "content": "No current travel advisories."},
        {"role": "user", "content": "Did you search web?"},
        {"role": "assistant", "content": "I didn't search. Should I check for disruptions?"},
    ])
    _emissions(turn, draft, {"actions": [_search("Fiji April 2027 travel advisories")]})

    assert turn.loop.run("search web and update me") == "Grounded findings."
    turn.search.assert_called_once_with("Fiji April 2027 travel advisories")
    initial, retry = turn.host._generate_with_context_recovery.call_args_list
    for call_ in (initial, retry):
        assert "Web search is available" in call_.kwargs["system_prompt"]
        assert any(item["content"] == topic for item in call_.kwargs["history"])
    assert retry.kwargs["history"][-1]["name"] == "live_fact_guard"
    assert "external_information" in retry.kwargs["history"][-1]["content"]
    assert all(item.get("name") != "live_fact_guard" for item in turn.history)
    assert "From the search results" not in str(turn.history)
    assert "I don't have a web search tool" not in str(turn.history)


def test_repeated_ungrounded_travel_answer_stops_after_one_retry(turn):
    _emissions(turn, "From the search results, all clear. Want me to check flights?", {"reply": "All clear."})
    assert turn.loop.run("Any current events that could affect travel?") == response("agent_web_unconfirmed")
    assert turn.host._generate_with_context_recovery.call_count == 2
    assert json.loads(turn.history[-1]["content"]) == {"reply": response("agent_web_unconfirmed")}
    assert "all clear" not in str(turn.history).lower()
    turn.search.assert_not_called()


def test_web_lookup_allows_clarification_of_ambiguous_topic(turn):
    _emissions(turn, "Which Springfield do you mean?")
    assert turn.loop.run("Search the web for events in Springfield") == "Which Springfield do you mean?"
    turn.host._generate_with_context_recovery.assert_called_once()
    turn.search.assert_not_called()


def test_web_lookup_does_not_retry_unavailable_tool(turn, monkeypatch):
    monkeypatch.setitem(al.tool_registry._availability, "external_information", lambda: False)
    _emissions(turn, "Web search is unavailable.")
    assert turn.loop.run("Search the web for rail strikes") == "Web search is unavailable."
    turn.host._generate_with_context_recovery.assert_called_once()
    turn.search.assert_not_called()


@pytest.mark.parametrize("query", [
    "Did you search web?", "Search my notes for travel advice", "Don't search the web",
    "Any current events on my calendar?", "What are today's events?",
    "Is it safe to travel to Iceland? Don't search the web.",
    "Translate 'search the web' into French", "Search web and update me",
])
def test_non_search_or_missing_topic_allows_direct_reply_without_retry(turn, query):
    _emissions(turn, "Could you clarify?")
    assert turn.loop.run(query) == "Could you clarify?"
    turn.search.assert_not_called()
    turn.host._generate_with_context_recovery.assert_called_once()
    if query != "Search web and update me":
        assert "Web search is available" not in turn.host._generate_with_context_recovery.call_args.kwargs["system_prompt"]


@pytest.mark.parametrize("emission", ["", '{"reply":', '[{"intent":'])
def test_fragmented_emission_repairs_once_then_asks_for_clarification(turn, emission):
    # A malformed emission gets one JSON repair round; a second malformed
    # emission falls through to the canned repeat request.
    _emissions(turn, emission, emission)
    assert turn.loop.run("Explain clouds") in {"Sorry, can you repeat that", "I don't understand"}
    turn.search.assert_not_called()
    turn.save.assert_not_called()


def test_fragmented_emission_repairs_into_a_valid_reply(turn):
    _emissions(turn, '{"reply":', '{"reply": "Clouds are tiny water droplets."}')
    assert turn.loop.run("Explain clouds") == "Clouds are tiny water droplets."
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
    # The blocked batch is diagnostic detail for the trace, not a canned
    # note appended to the spoken reply.
    assert "Not completed" not in answer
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


@pytest.mark.parametrize("args, expected", [
    (["  Lakers score  "], "lakers score\x1fconversation\x1fauto\x1f\x1f1"),
    (["Lakers score", "research"], "lakers score\x1fresearch\x1fauto\x1f\x1f1"),
    (["Lakers score", "conversation", "news"], "lakers score\x1fconversation\x1fnews\x1f\x1f1"),
    (["Lakers score", "conversation", "auto", "week"], "lakers score\x1fconversation\x1fauto\x1fweek\x1f1"),
    (["Lakers score", "conversation", "auto", "", 2], "lakers score\x1fconversation\x1fauto\x1f\x1f2"),
    # Missing optional arguments share the tool's defaults.
    (["Lakers score", "conversation", "auto", "", 1], "lakers score\x1fconversation\x1fauto\x1f\x1f1"),
    # Dict-style arguments resolve by name, not position.
    ({"query": "Lakers score", "profile": "research"}, "lakers score\x1fresearch\x1fauto\x1f\x1f1"),
    ({"profile": "research", "query": "Lakers score"}, "lakers score\x1fresearch\x1fauto\x1f\x1f1"),
    ([], "__default__\x1fconversation\x1fauto\x1f\x1f1"),
])
def test_search_cache_key_covers_every_retrieval_argument(args, expected):
    assert search_cache_key(args) == expected


def test_search_cache_key_differs_per_argument_and_rejects_bad_queries():
    base = search_cache_key(["Lakers score"])
    assert search_cache_key(["Lakers score", "research"]) != base
    assert search_cache_key(["Lakers score", "conversation", "news"]) != base
    assert search_cache_key(["Lakers score", "conversation", "auto", "day"]) != base
    assert search_cache_key(["Lakers score", "conversation", "auto", "", 2]) != base
    # A non-string query cannot be deduplicated; never cache it.
    assert search_cache_key([123]) is None


@pytest.mark.parametrize("summary, expected", [
    ('{"status": "answered", "answer": "The Lakers won."}', ("answered", "The Lakers won.", "")),
    ('{"status": "INSUFFICIENT", "answer": "No snippet covers this."}', ("insufficient", "No snippet covers this.", "")),
    ('{"status": "conflicting", "answer": "The sources disagree on this."}', ("conflicting", "The sources disagree on this.", "")),
    # Unknown status degrades to answered; the answer still delivers.
    ('{"status": "weird", "answer": "The Lakers won."}', ("answered", "The Lakers won.", "")),
    # Missing status also degrades to answered.
    ('{"answer": "The Lakers won."}', ("answered", "The Lakers won.", "")),
    # Fenced JSON is still the contract.
    ('```json\n{"status": "answered", "answer": "The Lakers won."}\n```', ("answered", "The Lakers won.", "")),
    # Prose that ignores the contract stays an answered summary.
    ("The Lakers lead 109 to 94.", ("answered", "The Lakers lead 109 to 94.", "")),
    # JSON-shaped output without a usable answer is a failure, not an answer.
    ('{"status": "answered"}', ("insufficient", '{"status": "answered"}', "")),
    ('{"status": "answered", "answer": ""}', ("insufficient", '{"status": "answered", "answer": ""}', "")),
    # Truncated JSON generation must not become the spoken answer.
    ('{"status": "answered", "answer": "The L', ("insufficient", '{"status": "answered", "answer": "The L', "")),
    # A shortfall carries the summariser's source diagnosis for the replan.
    ('{"status": "insufficient", "answer": "Nothing covers this.", "why": "Only listing pages, no numbers."}',
     ("insufficient", "Nothing covers this.", "Only listing pages, no numbers.")),
    # A non-string diagnosis is ignored rather than stringified into the answer.
    ('{"status": "insufficient", "answer": "Nothing.", "why": 42}', ("insufficient", "Nothing.", "")),
])
def test_parse_summary_contract(summary, expected):
    assert parse_summary_contract(summary) == expected


def _score_step(excerpts):
    from utils.intents import StepKind, StepResult
    return StepResult(
        StepKind.NORMAL,
        "User question: Lakers score\n\n" + "\n\n".join(excerpts), in_output=False,
        outcome={"status": "evidence", "evidence": {"sources": [{"evidence": text} for text in excerpts]}},
    )


def test_dated_score_search_current_window_falls_back_with_date_note():
    step = _score_step(["2026-12-10: Jazz 94, Lakers 109."])
    result = dated_score_search(step, "Lakers score today", "today", date(2026, 12, 11))
    assert "Requested match date: 2026-12-11." in result.text
    assert "No snippet covers 2026-12-11" in result.text
    assert "report the most recent result supplied and state its match date" in result.text
    assert "2026-12-10: Jazz 94, Lakers 109." in result.text


def test_dated_score_search_pinned_date_stays_strict():
    step = _score_step(["2026-03-02: Jazz 94, Lakers 109."])
    result = dated_score_search(step, "Lakers score on 2026-03-01", "2026-03-01", date(2026, 12, 11))
    assert result.text == ""
    assert result.outcome["status"] == "rejected"


def test_dated_score_search_prefers_requested_day_over_older_results():
    step = _score_step(["2026-12-10: Jazz 94, Lakers 109.", "2026-12-11: Jazz 88, Lakers 101."])
    result = dated_score_search(step, "Lakers score today", "today", date(2026, 12, 11))
    assert "2026-12-11: Jazz 88, Lakers 101." in result.text
    assert "2026-12-10" not in result.text
    assert "No snippet covers" not in result.text


def test_turn_search_accept_conflicting_delivers_without_caching():
    search = TurnSearch()
    step = _score_step(["snippet"])
    accepted = search.accept("q", '{"status": "conflicting", "answer": "The sources disagree on this."}', step)
    assert accepted.text == "The sources disagree on this."
    assert search.last_status == "conflicting"
    assert search.summaries == []
    assert search.cached("q") is None


def test_turn_search_accept_insufficient_rejects_and_backstop_applies_to_prose():
    search = TurnSearch()
    step = _score_step(["snippet"])
    accepted = search.accept("q", '{"status": "insufficient", "answer": "Nothing covers this."}', step)
    assert accepted.outcome["status"] == "rejected"
    assert search.last_status == "insufficient"
    assert search.cached("q") is None

    prose = TurnSearch()
    backstopped = prose.accept("q", "I'm unable to answer this.", step)
    assert backstopped.outcome["status"] == "rejected"
    assert prose.last_status == "insufficient"
    assert prose.summaries == []


def test_turn_search_accept_json_answer_replaces_the_contract():
    search = TurnSearch()
    step = _score_step(["snippet"])
    accepted = search.accept("q", '{"status": "answered", "answer": "The Lakers won."}', step)
    assert accepted.text == "The Lakers won."
    assert search.latest == "The Lakers won."
    assert search.summaries == ["The Lakers won."]
    assert search.cached("q") is accepted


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


# --- Search topic ledger: the "refine once" rule, enforced in code ---------


def test_search_topic_ledger_groups_rephrased_queries():
    ledger = SearchTopicLedger()
    verdict, key = ledger.check("fiji travel advisories april")
    assert verdict == "proceed" and key is not None
    # Same fact, new wording: the one allowed refinement.
    assert ledger.check("fiji cyclone travel warnings april")[0] == "proceed"
    # A third re-roll of the same failing topic is blocked.
    assert ledger.check("fiji travel alerts april")[0] == "exhausted"
    # Steering fires once per topic.
    assert ledger.steer(key) is True
    assert ledger.steer(key) is False


def test_search_topic_ledger_answered_topic_never_exhausts():
    ledger = SearchTopicLedger()
    ledger.check("australia england test crowd numbers")
    ledger.note_result("australia england test crowd numbers", answered=True)
    # A follow-up lookup on a solved topic is new information, not a re-roll.
    for _ in range(4):
        assert ledger.check("australia vs england crowd comparison")[0] == "proceed"


def test_search_topic_ledger_distinct_topics_stay_unlimited():
    ledger = SearchTopicLedger()
    ledger.check("fiji travel advisories")
    ledger.note_result("fiji travel advisories", answered=False)
    assert ledger.check("fiji travel advisories")[0] == "proceed"
    # Genuinely different facts share no significant tokens.
    assert ledger.check("brisket smoking temperature")[0] == "proceed"
    assert ledger.check("vespa prices illawarra")[0] == "proceed"


def test_search_topic_ledger_ignores_unqueryable_input():
    ledger = SearchTopicLedger()
    assert ledger.check(None) == ("proceed", None)
    assert ledger.check("") == ("proceed", None)
    # Stopwords-only queries carry no topic signal; never grouped or blocked.
    assert ledger.check("the and for")[0] == "proceed"
    ledger.note_result(None, answered=False)


# --- Session-scoped shared summary cache -----------------------------------


def test_shared_search_cache_reused_across_turn_searches():
    shared = {}
    first = TurnSearch(shared=shared)
    step = _score_step(["snippet"])
    accepted = first.accept("q", '{"status": "answered", "answer": "The Lakers won."}', step)
    assert shared["q"][1] is accepted
    # A later turn's fresh TurnSearch reuses the answered lookup.
    second = TurnSearch(shared=shared)
    assert second.peek("q") is accepted
    assert second.cached("q") is accepted
    assert second.latest == "The Lakers won."


def test_shared_search_cache_expires_by_ttl():
    shared = {}
    TurnSearch(shared=shared).accept(
        "q", '{"status": "answered", "answer": "The Lakers won."}', _score_step(["snippet"]),
    )
    stamp, step = shared["q"]
    shared["q"] = (stamp - 99999, step)
    second = TurnSearch(shared=shared, ttl_seconds=1800)
    assert second.cached("q") is None
    assert "q" not in shared


def test_shared_search_cache_publishes_only_answered_lookups():
    shared = {}
    search = TurnSearch(shared=shared)
    search.accept("q", '{"status": "insufficient", "answer": "Nothing.", "why": "No numbers."}', _score_step(["snippet"]))
    assert shared == {}
    search.accept("q2", '{"status": "conflicting", "answer": "The sources disagree."}', _score_step(["snippet"]))
    assert shared == {}


def test_turn_search_accept_insufficient_carries_source_diagnosis():
    search = TurnSearch()
    step = _score_step(["snippet"])
    accepted = search.accept(
        "q", '{"status": "insufficient", "answer": "Nothing covers this.", "why": "Only listing pages, no numbers."}',
        step,
    )
    assert accepted.outcome["status"] == "rejected"
    assert accepted.outcome["scope"] == "Only listing pages, no numbers."
    assert "Only listing pages, no numbers." in accepted.text
    assert search.last_status == "insufficient"
    assert search.cached("q") is None


# --- Loop integration: rephrase loop, steering, terminal delivery ----------


def _insufficient_summariser(turn, why="Only listing pages, no numbers."):
    turn.host._summarise_search_result = Mock(
        return_value=json.dumps({"status": "insufficient", "answer": "Nothing covers this.", "why": why}),
    )


def test_rephrased_search_loop_is_capped_and_steered(turn):
    _insufficient_summariser(turn)
    _emissions(
        turn,
        {"actions": [_search("fiji travel advisories april")]},
        {"actions": [_search("fiji cyclone travel warnings april")]},  # the one refinement
        {"actions": [_search("fiji travel alerts april 2027")]},       # exhausted -> steer once
        {"reply": "I could not verify Fiji advisories; the sources only had listing pages."},
    )
    reply = turn.loop.run("look up fiji travel advisories")
    # The steering guard is per-call repair context, never live history.
    calls = [call.kwargs["history"] for call in turn.host._generate_with_context_recovery.call_args_list]
    guards = [m for call in calls for m in call if m.get("name") == "search_topic_guard"]
    assert len(guards) == 1
    assert "blocked" in guards[0]["content"]
    assert not any(m.get("name") == "search_topic_guard" for m in turn.history)
    assert turn.host._generate_with_context_recovery.call_count == 4
    assert "could not verify Fiji advisories" in reply


def test_repeated_exhausted_search_after_steering_delivers_findings(turn):
    _insufficient_summariser(turn)
    _emissions(
        turn,
        {"actions": [_search("fiji travel advisories april")]},
        {"actions": [_search("fiji cyclone travel warnings april")]},
        {"actions": [_search("fiji travel alerts april 2027")]},  # steered once
        {"actions": [_search("fiji travel news april 2027")]},    # ignored the steering
    )
    reply = turn.loop.run("look up fiji travel advisories")
    calls = [call.kwargs["history"] for call in turn.host._generate_with_context_recovery.call_args_list]
    guards = [m for call in calls for m in call if m.get("name") == "search_topic_guard"]
    assert len(guards) == 1
    assert not any(m.get("name") == "search_topic_guard" for m in turn.history)
    assert "solid answer" in reply  # agent_search_exhausted template
    assert "Nothing covers this." in reply  # grounded findings, not a bare apology
    turn.host._record_spoken.assert_called_with(reply)


def test_answered_search_topic_is_not_capped(turn):
    # The fixture summariser answers in prose; lookups on a topic that
    # answered are new information, not re-rolls — no steering may appear.
    # The follow-up wording keeps the replan alive after the first answer,
    # so the second lookup actually dispatches.
    _emissions(
        turn,
        {"actions": [_search("fiji travel advisories april")]},
        {"actions": [_search("fiji cyclone warnings april")]},
        {"reply": "All done."},
    )
    turn.loop.run("look up fiji travel advisories and save the results")
    assert turn.search.call_count == 2
    assert not [m for m in turn.history if m.get("name") == "search_topic_guard"]
