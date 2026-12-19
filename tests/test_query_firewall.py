"""Tests for the query firewall (core/query_firewall.py + Assistant routing).

A room full of conversation transcribes continuously, and a wakeword homophone
inside the noise ("buy atticus", a bias-prompt "hey atticus" glued onto school-
report narration) can open a full agent turn on ambient speech. The firewall
rejects only obviously-not-a-query transcripts and pairs the rejection with a
stand-down so room chatter cannot keep opening turns until a fresh wakeword.
"""

from unittest.mock import MagicMock, patch

import pytest

from core.query_firewall import RepeatGate, has_request_signal, screen_query
from core.satellite import SatelliteSession

# --- screen_query: the pure text screen ---------------------------------------


class TestScreenQuery:
    def test_filler_only_is_rejected(self):
        # Voiced non-speech the decoder still turns into words.
        assert not screen_query("uh").allow
        assert not screen_query("mm hmm").allow
        assert not screen_query("oh").allow
        assert not screen_query("hmm hmm").allow

    def test_short_clips_are_allowed(self):
        # Clipped commands and short questions stay allowed even without a
        # marker: "lights off downstairs" has no keyword but is a command.
        assert screen_query("lights off").allow
        assert screen_query("lights off downstairs").allow
        assert screen_query("what time is it").allow
        assert screen_query("okay thanks").allow

    def test_empty_and_number_only_are_not_the_firewalls_call(self):
        # Empty/numeric text belongs to the bare-wakeword and
        # "nothing in utterance" paths, not the screen.
        assert screen_query("").allow
        assert screen_query("42").allow

    def test_ambient_narration_is_rejected(self):
        # The field evidence: a school report read aloud in the room.
        text = ("Robin consistently displays respectful behavior towards "
                "teachers and classmates during the school day")
        verdict = screen_query(text)
        assert not verdict.allow
        assert "narration" in verdict.reason

    def test_narration_with_question_mark_is_allowed(self):
        text = ("the teacher explained that the report was finished "
                "yesterday afternoon?")
        assert screen_query(text).allow

    def test_narration_with_command_marker_is_allowed(self):
        assert screen_query("the teacher told the class to turn on the lights").allow
        assert screen_query("she wants to play the report again this evening").allow

    def test_narration_with_addressee_pronoun_is_allowed(self):
        # An indirect query about the speaker's own state must never be cut.
        text = "I have been feeling really cold in this room tonight"
        assert screen_query(text).allow

    def test_leading_question_auxiliary_is_allowed(self):
        text = "is the report that robin wrote about respectful behavior"
        assert screen_query(text).allow

    def test_contraction_expansion_keeps_indirect_queries(self):
        # "it's" expands to "it is"; the short result stays an allowed
        # indirect query, while a long third-person narration is still cut.
        assert screen_query("it's really cold in here tonight").allow
        assert not screen_query("she's reading the school report out loud again").allow

    def test_third_person_pronoun_does_not_rescue_narration(self):
        # "she/her/they" describe the world; only first/second person marks
        # the speaker as the addressee.
        text = "her teachers praised her achievements during the assembly today"
        assert not screen_query(text).allow


@pytest.mark.parametrize("text", [
    "where should we go",
    "what happened last night",
    "could you check the weather for Perth",
    "please turn down the living room speakers",
    "Shuffle the Best Discovers playlist.",
    "Shuffle Best Discovers Playlist.",
    "explain how solar panels work",
    "summarise the differences between solar thermal panels and photovoltaic arrays",
    "write a short bedtime story for a five year old",
    "translate good morning into Japanese",
    "recommend a good book about space",
])
def test_request_forms_pass_both_screens(text):
    assert has_request_signal(text)
    assert screen_query(text).allow


@pytest.mark.parametrize("text", [
    "when I get home",
    "what they were doing",
    "will do",
    "could be any day now",
    "she told me to turn the volume down",
    "she told me to shuffle the best discovers playlist",
    "the report was about something like that",
])
def test_unprompted_fragments_are_not_directed_requests(text):
    assert not has_request_signal(text)


@pytest.mark.parametrize("text,prompt,expected", [
    ("yes please go ahead", "Do you want me to save this?", True),
    ("no use the upstairs one", "Did you mean the kitchen light?", True),
    ("the kitchen", "Would you like the bedroom or the kitchen?", True),
    ("the kitchen", "The options are the bedroom or kitchen. Is the fan on?", False),
    ("42", "How many should I add?", True),
    ("and tomorrow", "It will be warm today.", True),
    ("and tomorrow", "", False),
])
def test_short_answers_depend_on_prompt_context(text, prompt, expected):
    assert has_request_signal(text, reply_to=prompt) is expected


# --- RepeatGate: the same transcript over and over ----------------------------


class TestRepeatGate:
    def test_third_identical_transcript_is_flagged(self):
        gate = RepeatGate(window_seconds=60.0, max_hits=3)
        assert gate.hit("Got it.", now=1000.0) is False
        assert gate.hit("got it.", now=1005.0) is False  # case-insensitive
        assert gate.hit("GOT  IT.", now=1010.0) is True  # punctuation/whitespace-insensitive

    def test_hits_age_out_of_the_window(self):
        gate = RepeatGate(window_seconds=60.0, max_hits=3)
        assert gate.hit("got it.", now=0.0) is False
        assert gate.hit("got it.", now=30.0) is False
        # The first two hits aged out; a fresh count starts.
        assert gate.hit("got it.", now=100.0) is False
        assert gate.hit("got it.", now=101.0) is False
        assert gate.hit("got it.", now=102.0) is True

    def test_distinct_transcripts_do_not_collide(self):
        gate = RepeatGate(window_seconds=60.0, max_hits=3)
        for i in range(10):
            assert gate.hit(f"turn on the light {i}", now=float(i)) is False


# --- Assistant._query_firewall_reject: the routing decision -------------------


@pytest.fixture
def assistant():
    with patch("core.assistant.AudioCapture") as mock_ac:
        mock_ac.return_value = MagicMock()
        from core.assistant import Assistant

        a = Assistant(
            wakeword="atticus",
            barge_in="wakeword",
            asr_context_hint=True,
        )
        a.asr_pipe = MagicMock()
        return a


def _wake_match(assistant, text):
    matches = list(assistant._wakeword_re.finditer(text.lower()))
    return matches[-1] if matches else None


class TestQueryFirewallRouting:
    def test_real_query_passes(self, assistant):
        sat = SatelliteSession(id="sat-a")
        assert assistant._query_firewall_reject(sat, "what time is it", "what time is it", None) is None

    def test_ambient_narration_turn_is_rejected(self, assistant):
        sat = SatelliteSession(id="sat-a")
        text = ("robin consistently displays respectful behavior towards "
                "teachers and classmates during the school day")
        reason = assistant._query_firewall_reject(sat, text, text, None)
        assert reason is not None
        assert "narration" in reason

    def test_repeated_transcript_is_rejected_on_the_third_hit(self, assistant):
        sat = SatelliteSession(id="sat-a")
        text = "explain why the sky looks red"
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is not None

    def test_provisionals_do_not_advance_the_repeat_counter(self, assistant):
        # One utterance arrives as rolling partials and then as its hard
        # endpoint; only the hard endpoint may count toward the gate, or a
        # single command would be double-counted and a legitimate second
        # repetition wrongly rejected.
        sat = SatelliteSession(id="sat-a")
        text = "explain why the sky looks red"
        for _ in range(5):
            assert assistant._query_firewall_reject(
                sat, text, text, None, provisional=True) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is not None

    def test_repeat_tracker_is_per_satellite(self, assistant):
        sat_a = SatelliteSession(id="sat-a")
        sat_b = SatelliteSession(id="sat-b")
        text = "explain why the sky looks red"
        for _ in range(2):
            assistant._query_firewall_reject(sat_a, text, text, None)
        # sat-b's identical chatter must not inherit sat-a's history.
        assert assistant._query_firewall_reject(sat_b, text, text, None) is None

    def test_wakeword_glued_to_narration_tail_is_rejected(self, assistant):
        sat = SatelliteSession(id="sat-a")
        text = ("robin consistently displays respectful behavior towards "
                "teachers and classmates hey atticus")
        match = _wake_match(assistant, text)
        assert match is not None
        # The loop strips everything after the (trailing) wakeword: empty prompt.
        reason = assistant._query_firewall_reject(sat, text.lower(), "", match)
        assert reason is not None
        assert "embedded in other speech" in reason

    def test_wakeword_with_real_command_passes(self, assistant):
        sat = SatelliteSession(id="sat-a")
        text = "hey atticus what time is it"
        match = _wake_match(assistant, text)
        assert match is not None
        prompt = text[match.end():].strip()
        assert assistant._query_firewall_reject(sat, text, prompt, match) is None

    def test_recognized_command_can_use_fragment_form(self, assistant, monkeypatch):
        sat = SatelliteSession(id="sat-a")
        monkeypatch.setattr(assistant, "_catches_deterministic_command", lambda sat, text: text == "lamp off")
        assert assistant._query_firewall_reject(
            sat, "lamp off", "lamp off", None,
        ) is None

    def test_declaring_speaker_intent_is_not_a_request(self, assistant):
        sat = SatelliteSession(id="sat-a")
        text = "I want to go home"
        assert assistant._query_firewall_reject(sat, text.lower(), text, None)

    def test_conversation_mode_skips_every_firewall_check(self, assistant):
        sat = SatelliteSession(id="sat-a", conversation_mode=True)
        text = ("robin consistently displays respectful behavior towards "
                "teachers and classmates during the school day")
        for _ in range(4):
            assert assistant._query_firewall_reject(sat, text, text, None) is None

    def test_deterministic_matcher_overrides_narration_rejection(self, assistant, monkeypatch):
        # The screen's marker vocabulary is English-only. A command in another
        # supported language that the deterministic (multilingual) matcher
        # recognises must never be rejected as narration.
        sat = SatelliteSession(id="sat-a")
        text = "règle la luminosité de la lumière de la cuisine à 25 pour cent"
        assert screen_query(text).allow is False  # the English screen would cut it
        monkeypatch.setattr(assistant, "_catches_deterministic_command",
                            lambda s, p: True)  # ...the matcher knows it
        assert assistant._query_firewall_reject(sat, text, text, None) is None

    def test_repeated_command_is_not_blocked_when_matcher_recognises_it(self, assistant, monkeypatch):
        sat = SatelliteSession(id="sat-a")
        text = "turn on the kitchen lights"
        monkeypatch.setattr(assistant, "_catches_deterministic_command",
                            lambda s, p: True)
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        # Third hit trips the repeat gate, but the matcher override lets it through.
        assert assistant._query_firewall_reject(sat, text, text, None) is None

    def test_repeated_garbage_is_still_blocked_when_matcher_misses(self, assistant, monkeypatch):
        sat = SatelliteSession(id="sat-a")
        text = "explain why the sky looks red"
        monkeypatch.setattr(assistant, "_catches_deterministic_command",
                            lambda s, p: False)
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is None
        assert assistant._query_firewall_reject(sat, text, text, None) is not None
