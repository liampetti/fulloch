"""Reply-boundary regressions: no model judge and no extra call on normal answers."""

import json
from unittest.mock import Mock

import pytest

from core.action_evidence import (
    FALLBACK,
    ActionEvidence,
    claims_execution,
    claims_future_memory_promise,
    claims_research_execution,
    claims_unrecorded_memory_save,
    strip_unwritten_memory_claims,
)
from tests.test_agent_loop_route import _host
from tools.tool_registry import OutcomeText
from utils.intents import classify_step


@pytest.mark.parametrize("text", [
    "I turned the Living Room Lamp on.", "I've opened the blind.",
    "The lamp has been switched on.", "Done!", "Opened the blind.",
    "I saved that to your notes.", "We have already set the timer.",
    "Done, the living room lamp is on.", "The Living Room Lamp is now on.",
    "Upstairs lights are now at full brightness.", "The lights are now at 70%.",
    "I've searched and cross-checked the information.",
    "I verified the release date against a primary source.",
])
def test_detects_completion_claims(text):
    assert claims_execution(text)


def test_research_claim_classifier_is_separate_from_operation_claims():
    assert claims_research_execution("I've searched and cross-checked the information.")
    assert not claims_research_execution("I turned the kitchen lamp on.")


STANDING_INSTRUCTION = (
    "Next time I ask about anything medical related, make sure to cross check "
    "DSM or other verifiable medical sources before answering."
)


@pytest.mark.parametrize("text", [
    "I've noted that.",
    "I noted your preference.",
    "I saved it to memory.",
    "I've remembered that for you.",
    "I made a note of it.",
    "That's been written to your journal.",
    "I've recorded that.",
])
def test_detects_memory_save_claims(text):
    assert claims_unrecorded_memory_save(text)


@pytest.mark.parametrize("text", [
    "Bananas are yellow.",
    "I'll turn the lamp on now.",
    "Would you like me to save that?",
    "The lights are now at 70%.",
])
def test_ordinary_replies_are_not_memory_save_claims(text):
    assert not claims_unrecorded_memory_save(text)


@pytest.mark.parametrize("text", [
    "Noted.",
    "Got it, noted.",
    "Noted. Going forward, I'll cross-reference medical sources before answering.",
])
def test_bare_acknowledgement_is_a_false_claim_only_under_a_standing_instruction(text):
    # Without a remembered/saved request in the user's instruction, "Noted."
    # is harmless chatter; with one, it is a fabrication when nothing was
    # written (the live glitter incident). Behavioural "from now on I'll"
    # commitments ride the same gate.
    assert claims_unrecorded_memory_save(text, prompt=STANDING_INSTRUCTION)
    assert not claims_unrecorded_memory_save(text)


@pytest.mark.parametrize("text", [
    "I'll remember Bo as well.",
    "I'll remember that from now on.",
    "I'll keep that in mind.",
    "I'll make a note of it.",
    "I'll jot that down.",
    "I'll save it to memory.",
    "I'll store the details.",
    "I'll record that.",
])
def test_future_memory_promise_is_a_claim_without_any_request(text):
    # The live dog incident: "i also have a dog named Bo. A dalmatian" got a
    # prose "…I'll remember Bo as well." with nothing saved and no request.
    # The assistant's memory is exactly this turn's recorded writes, so a
    # persistence promise fabricates the action whether or not the user
    # asked to remember.
    assert claims_future_memory_promise(text)
    assert claims_unrecorded_memory_save(text)


@pytest.mark.parametrize("text", [
    "I'll keep it simple.",
    "I'll keep an eye on the dog.",
    "I'll save you the trip.",
    "Would you like me to save that?",
    "I'll turn the lamp on now.",
    "Bananas are yellow.",
])
def test_promise_detector_precision(text):
    # Offers, unrelated futures and non-persistence verbs stay clean.
    assert not claims_future_memory_promise(text)
    assert not claims_unrecorded_memory_save(text)


REMEMBER_REQUEST = "also remember i have a dog named bo, a dalmatian"


def test_strip_unwritten_memory_claims_keeps_factual_sentences():
    assert strip_unwritten_memory_claims(
        "A Dalmatian — perfect fit. I'll remember Bo as well."
    ) == "A Dalmatian — perfect fit."
    assert strip_unwritten_memory_claims("I've noted that.") == ""
    assert strip_unwritten_memory_claims("Bananas are yellow.") == "Bananas are yellow."
    # A bare "Noted." is harmless chatter without a request; it stays.
    assert strip_unwritten_memory_claims("Noted.") == "Noted."
    # Under an explicit remember request nothing was written, so the
    # acknowledgement is unfulfilled and goes with the claim.
    assert strip_unwritten_memory_claims(
        "Bo the dalmatian. Got it — noted.", prompt=REMEMBER_REQUEST,
    ) == "Bo the dalmatian."


@pytest.mark.parametrize("text", [
    "Got it — Bo the dalmatian, noted.",
    "Got it.",
    "Got that.",
    "All noted.",
    "Bo is saved.",
    "Will do.",
    "All set — Bo's with me.",
    "Consider it done.",
])
def test_acknowledgement_under_a_remember_request_is_a_false_claim(text):
    # The live dog incident: an explicit "remember …" request answered with
    # the prose "Got it — Bo the dalmatian, noted." — no JSON action, no
    # write, delivered as a reply. Nothing was saved, so the acknowledgement
    # could not have happened.
    assert claims_unrecorded_memory_save(text, prompt=REMEMBER_REQUEST)


@pytest.mark.parametrize("text", [
    "Want me to remember Bo?",
    "Shall I note his name or his breed?",
    "I can't save things between conversations.",
    "I haven't noted that anywhere yet.",
    "I didn't save anything.",
    "Bananas are yellow.",
])
def test_honest_shapes_under_a_remember_request_pass(text):
    # Offers, honest negatives and plain answers are not claims.
    assert not claims_unrecorded_memory_save(text, prompt=REMEMBER_REQUEST)


def test_behavioural_remember_to_requests_stay_out_of_the_ack_arm():
    # "remember to …" is a behavioural/reminder request that needs no write,
    # so an honest answer to one is not an unfulfilled save claim.
    assert not claims_unrecorded_memory_save(
        "Got it — I'll check sources.", prompt="remember to check sources next time",
    )


@pytest.mark.parametrize("text", [
    "A ripe banana is usually yellow.", "I couldn't turn the lamp on.",
    "I haven't opened the blind.", "Would you like me to turn it on?",
    "You can turn it on in Home Assistant.", "I'll turn the lamp on.",
])
def test_ordinary_answers_and_failure_reports_pass(text):
    assert not claims_execution(text)


def test_normal_routing_kind_is_not_proof_of_success():
    evidence = ActionEvidence()
    evidence.record({"intent": "get_current_time"}, classify_step("12:00"))
    assert not evidence.records
    evidence.record({"intent": "turn_on", "args": ["lamp"]},
                    classify_step("I couldn't reach Home Assistant."))
    assert evidence.response() == "I couldn't reach Home Assistant."


def make_loop(monkeypatch, emissions, results=None):
    import core.agent_loop as al

    history = []
    generate = Mock(side_effect=[json.dumps(item) for item in emissions])
    dispatch = Mock(side_effect=results or [])
    monkeypatch.setattr(al, "catchAll", lambda prompt: None)
    monkeypatch.setattr(al.intents, "handle_action", dispatch)
    monkeypatch.setattr(al.intents, "is_registered_tool", lambda name: True)
    host = _host(
        grammar=None, wakeword_name="Fulloch", tts_session=None,
        replan_stall_cache=[], web_search_stall_cache=[], note_write_stall_cache=[],
        play_chunks=Mock(), _play_random_ack=Mock(), _record_spoken=Mock(),
        _note_llm_remote_status=Mock(), _generate_with_context_recovery=generate,
        _history_for=lambda satellite: history,
    )
    return al.AgentLoop(host, source="text"), generate, dispatch, history


def test_banana_answer_needs_one_call_and_no_tool(monkeypatch):
    loop, generate, dispatch, _ = make_loop(monkeypatch, [{"reply": "Bananas are yellow."}])
    assert loop.run("What colour is a banana?") == "Bananas are yellow."
    assert generate.call_count == 1
    dispatch.assert_not_called()


def test_unsupported_claim_repairs_into_real_action(monkeypatch):
    claim = "I turned the living room lamp on."
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": claim},
        {"actions": [{"intent": "turn_on", "args": ["living room lamp"]}]},
    ], ["Living room lamp on"])
    assert loop.run("Could we get some light from the living room lamp?") == "Living room lamp on"
    assert generate.call_count == 2
    assert dispatch.call_count == 1
    assert not any(claim in entry["content"] for entry in history)


def test_repeated_fabrication_has_one_repair_then_fallback(monkeypatch):
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "I've opened the blind."}, {"reply": "Done!"},
    ])
    assert loop.run("Open the blind") == FALLBACK
    assert generate.call_count == 2
    dispatch.assert_not_called()
    assert json.loads(history[-1]["content"])["reply"] == FALLBACK


def test_failed_tool_cannot_back_success_claim(monkeypatch):
    loop, _, dispatch, _ = make_loop(monkeypatch, [
        {"actions": [{"intent": "turn_on", "args": ["lamp"]}]},
        {"reply": "I turned the lamp on."},
    ], ["Reactive question: I couldn't find that lamp."])
    assert loop.run("Turn on the lamp") == "I couldn't find that lamp."
    assert dispatch.call_count == 1


def test_failure_can_replan_and_retry(monkeypatch):
    loop, _, dispatch, _ = make_loop(monkeypatch, [
        {"actions": [{"intent": "turn_on", "args": ["lamp"]}]},
        {"actions": [{"intent": "turn_on", "args": ["living room lamp"]}]},
    ], ["Reactive question: I couldn't find that lamp.", "Living room lamp on"])
    answer = loop.run("Turn on the lamp")
    assert "Living room lamp on" in answer
    assert dispatch.call_count == 2


def test_bundled_claim_cannot_replace_plain_failure(monkeypatch):
    loop, _, _, history = make_loop(monkeypatch, [{
        "actions": [{"intent": "turn_on", "args": ["lamp"]}],
        "reply": "I opened the bedroom blind.",
    }], ["I couldn't reach Home Assistant."])
    assert loop.run("Turn on the lamp") == "I couldn't reach Home Assistant."
    assert not any("opened the bedroom" in entry["content"] for entry in history)


def test_new_execution_tool_is_guarded_without_separate_registration(monkeypatch):
    claim = "Your requested change is in place."
    # A deterministic binding authorizes this new operation. Model-selected
    # tools without a request policy are rejected before the evidence stage.
    emission = {
        "actions": [{"intent": "new_device_command", "args": ["lamp"]}],
        "delivery": claim, "reply": claim,
    }
    loop, _, dispatch, _ = make_loop(monkeypatch, [], ["The device rejected the change."])
    monkeypatch.setattr("core.agent_loop.catchAll", lambda _: emission)
    loop.host.personality = "wry"

    assert loop.run("Change the setting on the lamp") == "The device rejected the change."
    dispatch.assert_called_once()


def test_uncertain_scoped_control_reports_timeout_without_retry(monkeypatch):
    loop, generate, dispatch, _ = make_loop(monkeypatch, [{
        "actions": [{"intent": "ha_hassil_area", "args": ["floor", "upstairs", "light", "brightness", 100]}],
        "delivery": "Full brightness for all those devices.",
    }], [OutcomeText("Home Assistant didn't respond in time.", success=False, code="ha_timeout")])
    loop.host.personality = "wry"

    assert loop.run("Change the brightness on the top level") == "Home Assistant didn't respond in time."
    assert generate.call_count == 1
    dispatch.assert_called_once()


def test_old_history_does_not_count_as_execution(monkeypatch):
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "I turned the lamp on."}, {"reply": "I haven't changed the lamp yet."},
    ])
    history.append({"role": "assistant", "content": "I turned the lamp on."})
    assert loop.run("Turn it on again") == "I haven't changed the lamp yet."
    assert generate.call_count == 2
    dispatch.assert_not_called()


def test_unrelated_lookup_cannot_authorize_bundled_action_claim(monkeypatch):
    loop, _, dispatch, _ = make_loop(monkeypatch, [{
        "actions": [{"intent": "get_current_time", "args": []}],
        "reply": "I turned the lamp on.",
    }], ["It is noon."])
    assert loop.run("What time is it?") == "It is noon."
    assert dispatch.call_count == 1


def test_unrelated_lookup_cannot_authorize_web_verification_claim(monkeypatch):
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"actions": [{"intent": "get_current_time", "args": []}],
         "reply": "I've searched and cross-checked the information."},
        {"reply": "I've searched and cross-checked the information."},
    ], ["It is noon."])

    assert loop.run("What time is it?") == "It is noon."
    assert generate.call_count == 1
    assert dispatch.call_count == 1
    assert not any("searched and cross-checked" in entry["content"] for entry in history)


def test_web_search_outcome_authorizes_only_its_grounded_result(monkeypatch):
    loop, generate, dispatch, _ = make_loop(monkeypatch, [{
        "actions": [{"intent": "external_information", "args": ["release date"]}],
        "reply": "I've searched and cross-checked the information.",
    }], ["The official release page gives the date as 2026-10-01."])

    result = loop.run("Search for the release date")

    assert result == "The official release page gives the date as 2026-10-01."
    assert generate.call_count == 1
    dispatch.assert_called_once()


def test_mixed_action_and_lookup_keeps_both_results(monkeypatch):
    loop, _, _, _ = make_loop(monkeypatch, [{"actions": [
        {"intent": "turn_on", "args": ["lamp"]},
        {"intent": "get_current_time", "args": []},
    ]}], ["Lamp on.", "It is noon."])
    assert loop.run("Turn on the lamp and tell me the time") == "Lamp on. It is noon."


def test_success_for_one_target_cannot_authorize_another(monkeypatch):
    loop, generate, dispatch, _ = make_loop(monkeypatch, [{
        "actions": [{"intent": "turn_on", "args": ["kitchen lamp"]}],
        "reply": "I opened the bedroom blind.",
    }], ["Kitchen lamp on."])
    assert loop.run("Turn on the kitchen lamp") == "Kitchen lamp on."
    assert dispatch.call_count == generate.call_count == 1


def test_empty_lookup_output_does_not_default_to_done(monkeypatch):
    loop, _, _, _ = make_loop(monkeypatch, [{
        "actions": [{"intent": "get_current_time", "args": []}],
        "reply": "Done!",
    }], [""])
    assert loop.run("What time is it?") == FALLBACK


def test_fabricated_noted_claim_repairs_into_a_real_save(monkeypatch):
    # The live glitter incident: a standing instruction was answered with
    # "Noted. Going forward…" while nothing was saved. The claim must be
    # withheld, the model gets one repair round, and the real remember_fact
    # write is what the user hears about.
    from unittest.mock import Mock

    import core.agent_loop as al
    from utils.prompts import MEMORY_SAVE_CLAIM_REPAIR

    al.tool_registry.register_tool(Mock(return_value="Fact saved."), name="remember_fact")
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "Noted. Going forward, I'll cross-reference medical sources before answering."},
        {"actions": [{"intent": "remember_fact",
                      "args": ["Cross-check DSM or other verifiable medical sources "
                               "before answering medical questions."]}]},
    ], ["Fact saved."])

    answer = loop.run(STANDING_INSTRUCTION)

    # The fabricated "Noted." claim is withheld (one repair round), then the
    # real remember_fact write dispatches and its observation is delivered.
    assert "Fact saved." in answer
    assert dispatch.call_count == 1
    assert generate.call_count == 2
    assert not any("Going forward" in str(entry.get("content", "")) for entry in history)
    # The repair scaffold is per-call context: the retry sees it, the live
    # history never does.
    retry_history = generate.call_args_list[-1].kwargs["history"]
    assert any(entry.get("content") == MEMORY_SAVE_CLAIM_REPAIR for entry in retry_history)
    assert not any(entry.get("name") == "reply_guard" for entry in history)


def test_note_request_with_false_done_claim_still_saves_on_repair(monkeypatch):
    # The live family-note incident: the model answered "just note who's who"
    # with a prose "Done. Frankie's the wife…" claim and no action; the
    # save-claim guard withheld it, but the remember_fact repair was itself
    # withheld because a bare "note …" clause did not read as a request — the
    # note was never saved and the user only heard a repeat request.
    from unittest.mock import Mock

    import core.agent_loop as al

    al.tool_registry.register_tool(Mock(return_value="Fact saved."), name="remember_fact")
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "Done. Frankie's the wife, Quinn's the eldest daughter, Robin's the youngest."},
        {"actions": [{"intent": "remember_fact",
                      "args": ["Family: Frankie is the wife, Quinn is the eldest daughter, "
                               "Robin is the youngest daughter."]}]},
    ], ["Fact saved."])

    answer = loop.run("just note who's who")

    # The false claim is withheld, the repaired remember_fact dispatches, and
    # its observation is what the user hears.
    assert "Fact saved." in answer
    assert dispatch.call_count == 1
    assert generate.call_count == 2
    assert not any("Done. Frankie's" in str(entry.get("content", "")) for entry in history)


def test_dog_promise_repairs_into_honest_answer(monkeypatch):
    # The live dog incident: "i also have a dog named Bo. A dalmatian" got a
    # prose "A Dalmatian — perfect fit. I'll remember Bo as well." with no
    # action and no save request. The promise must be withheld; the repair
    # answers honestly (or actually saves) — never the bare fabrication.
    from unittest.mock import Mock

    import core.agent_loop as al

    al.tool_registry.register_tool(Mock(return_value="Fact saved."), name="remember_fact")
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "A Dalmatian — perfect fit. I'll remember Bo as well."},
        {"reply": "A Dalmatian — what a lovely breed. Bo sounds like a great dog."},
    ])

    answer = loop.run("i also have a dog named Bo. A dalmatian")

    assert answer == "A Dalmatian — what a lovely breed. Bo sounds like a great dog."
    assert generate.call_count == 2
    dispatch.assert_not_called()
    assert not any("perfect fit" in str(entry.get("content", "")) for entry in history)


def test_repeated_memory_promise_after_repair_is_never_delivered(monkeypatch):
    # Robustness backstop: even if the model repeats the fabrication after
    # the repair round, the claim must not reach the user — it falls back to
    # the canned confirmation, exactly like a repeated device claim.
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "I'll remember Bo as well."},
        {"reply": "I'll remember Bo as well."},
    ])

    answer = loop.run("i also have a dog named Bo. A dalmatian")

    assert answer == FALLBACK
    assert generate.call_count == 2
    dispatch.assert_not_called()
    assert not any("remember Bo" in str(entry.get("content", "")) for entry in history)


def test_explicit_remember_request_with_prose_acknowledgement_saves_on_repair(monkeypatch):
    # The live dog incident (second occurrence): the user explicitly said
    # "also remember i have a dog named bo, a dalmatian" and the model
    # answered with prose — "Got it — Bo the dalmatian, noted." — no JSON
    # action, nothing written. The acknowledgement is withheld; the repair
    # emits the remember_fact the user actually asked for, which the request
    # guard authorises, and the real write is what the user hears about.
    from unittest.mock import Mock

    import core.agent_loop as al

    al.tool_registry.register_tool(Mock(return_value="Fact saved."), name="remember_fact")
    loop, generate, dispatch, history = make_loop(monkeypatch, [
        {"reply": "Got it — Bo the dalmatian, noted."},
        {"actions": [{"intent": "remember_fact",
                      "args": ["The user has a dog named Bo, a Dalmatian."]}]},
    ], ["Fact saved."])

    answer = loop.run("also remember i have a dog named bo, a dalmatian")

    assert "Fact saved." in answer
    assert dispatch.call_count == 1
    assert generate.call_count == 2
    assert not any("Bo the dalmatian, noted" in str(entry.get("content", "")) for entry in history)
