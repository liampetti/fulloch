"""Narrow live-fact guards guide the agent without dispatching a fast path."""

from datetime import datetime, timezone

import pytest

from core.live_fact_guard import date_time_conflict, live_fact_requirement, memory_framed


@pytest.mark.parametrize("prompt,tools,clock_intent", [
    ("what time is it in french", ("get_current_time",), "HassGetCurrentTime"),
    ("what day is it? in german", ("get_current_time",), "HassGetCurrentDate"),
    ("what day is tomorrow?", ("date_of",), None),
    ("what day of the week is 2026-12-05?", ("date_of",), None),
    ("how many days until Christmas?", ("days_between",), None),
    ("What was the news in Germany today? Tell me in German", ("external_information",), None),
    ("Was sind die neuesten Nachrichten heute? Auf Französisch", ("external_information",), None),
    ("Quelles sont les actualités aujourd'hui? En allemand", ("external_information",), None),
    ("What's the weather today in French?", ("get_weather_forecast", "external_information"), None),
    ("Wie ist das Wetter heute auf Englisch?", ("get_weather_forecast", "external_information"), None),
    ("what is 2 plus 2 in French?", ("calculate",), None),
    ("calculate 8 * 4", ("calculate",), None),
    ("what is 8 - 4?", ("calculate",), None),
])
def test_clear_live_questions_require_relevant_tool(prompt, tools, clock_intent):
    requirement = live_fact_requirement(prompt)
    assert requirement.tools == tools
    assert requirement.clock_intent == clock_intent


@pytest.mark.parametrize("prompt", [
    "tell me a joke about the news", "what does the word news mean?",
    "what time is it in London", "what time is the game on today?",
    "translate the words two plus two into French", "play French music",
    "how many days to finish the book?",
])
def test_guard_does_not_expand_ambiguous_or_nonlive_requests(prompt):
    assert live_fact_requirement(prompt) is None


@pytest.mark.parametrize("prompt", [
    "Is there a name for people who have a fear of glitter?",
    "What are the DSM-5 criteria for social anxiety disorder?",
    "What are the side effects of sertraline?",
    "Is diabetes curable?",
    "Tell me about the symptoms of bipolar disorder",
    "What does ADHD mean?",
    "Could depression cause insomnia?",
    "Do I need a prescription for that medication?",
])
def test_medical_questions_require_a_verifiable_cross_reference(prompt):
    requirement = live_fact_requirement(prompt)
    assert requirement is not None
    assert requirement.tools == ("external_information",)
    assert "external_information" in requirement.guidance
    assert "DSM-5" in requirement.guidance
    # A popular-only result must be framed as unverified, never as established
    # fact (the live glitter incident: a phobia-list site's claim was delivered
    # verbatim as the answer).
    assert "not an officially recognised diagnosis" in requirement.guidance


@pytest.mark.parametrize("prompt", [
    "The kitchen is very clinical and white",
    "My medication is on the kitchen counter",
    "I'm feeling a bit down today",
    "Turn on the bedroom light",
    "What's the weather in Berlin?",
])
def test_declarative_statements_do_not_trigger_the_medical_guard(prompt):
    assert live_fact_requirement(prompt) is None


def test_only_the_medical_requirement_flags_deliberate_summarisation():
    # The flag switches the inline summariser to thinking mode with a larger
    # budget; no other live-fact domain pays that latency.
    medical = live_fact_requirement("Is there a name for people who have a fear of glitter?")
    assert medical is not None and medical.medical

    news = live_fact_requirement("What was the news in Germany today? Tell me in German")
    assert news is not None and not news.medical

    weather = live_fact_requirement("What's the weather today in French?")
    assert weather is not None and not weather.medical


def test_multilingual_translated_clock_uses_existing_matcher(monkeypatch):
    from pathlib import Path

    from tools import ha_client
    from utils.hassil_fastpath import HassilFastPath

    monkeypatch.setattr(ha_client, "_loaded", False)
    monkeypatch.setattr(ha_client, "HA_TOKEN", "")
    matcher = HassilFastPath(["de"], str(Path(__file__).parent / "fixtures/hassil"))
    requirement = live_fact_requirement("wie spät ist es auf französisch", matcher)
    assert requirement.tools == ("get_current_time",)
    assert requirement.clock_intent == "HassGetCurrentTime"


@pytest.mark.parametrize("reply,problem", [
    ("Tomorrow is Thursday.", "tomorrow is Saturday"),
    ("Tomorrow is 2026-12-06.", "tomorrow is Saturday"),
    ("The forecast is for Thursday, 5 December 2026.", "2026-12-05 is Saturday"),
    ("Your local time is 8:25 a.m.", "09:54"),
    ("Tomorrow, Saturday, will be cooler.", None),
    ("As of today, the meeting is on Saturday.", None),
    ("In London the time is 8:25 a.m.", None),
])
def test_calendar_guard_checks_explicit_links_without_changing_other_dates(reply, problem):
    clock = datetime(2026, 12, 4, 9, 54, tzinfo=timezone.utc)
    conflict = date_time_conflict(reply, "", clock)
    if problem is None:
        assert conflict is None
    else:
        assert problem in conflict


@pytest.mark.parametrize("reply", [
    "The Lakers lead 109 to 94, but I have no current information to verify that.",
    "I can't verify today's score from what I remember of last season.",
    "Based on my memory they were strong last season; the result may be outdated.",
    "Ich habe keine aktuellen Informationen, um das zu überprüfen.",
    "Je ne peux pas vérifier ce score; il pourrait être obsolète.",
    "No puedo verificar el marcador de hoy.",
])
def test_memory_framed_accepts_explicit_caveats(reply):
    assert memory_framed(reply)


@pytest.mark.parametrize("reply", [
    "",
    "The Lakers lead 109 to 94.",
    "Tomorrow is Saturday.",
])
def test_memory_framed_rejects_unframed_claims(reply):
    assert not memory_framed(reply)
