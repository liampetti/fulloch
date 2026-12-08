"""Thinking prompt contracts and bounded observation helpers."""

import pytest

from core.text_utils import clean_for_tts
from tools.thinking_playbooks import matching_playbooks
from utils.prompts import (
    FOREGROUND_HISTORY_MESSAGES,
    assemble_foreground_history,
    get_thinking_report_answer_prompt,
)


def test_clean_for_tts_strips_think_blocks():
    raw = (
        "<think>OK so they're asking about cars. Let me weigh the options...</think>"
        "Electric cars are probably worth it if you have home charging."
    )
    cleaned = clean_for_tts(raw)
    assert "<think>" not in cleaned and "weigh the options" not in cleaned
    assert "Electric cars" in cleaned


def test_foreground_history_is_copied_and_bounded():
    history = [
        {"role": "user", "content": "x" * 1000} for _ in range(FOREGROUND_HISTORY_MESSAGES + 1)
    ]
    compact = assemble_foreground_history(history)
    assert len(compact) == FOREGROUND_HISTORY_MESSAGES
    assert compact[0] is not history[1]
    assert len(compact[0]["content"]) < 1000
    assert compact[-1]["content"] == history[-1]["content"]


def test_thinking_playbook_requires_an_enabled_capability():
    import tools.travel  # noqa: F401

    assert matching_playbooks("Find flights to Tokyo", {"calculate"}) == []


@pytest.mark.parametrize(
    "prompt",
    [
        "I want to go somewhere for lunch.",
        "I want to go somewhere to see the sunset.",
        "I want to go somewhere and fly overnight.",
        "I want to catch an early plane to somewhere so I arrive in time for dinner.",
    ],
)
def test_travel_playbook_matches_movement_not_meal_words(prompt):
    import tools.travel  # noqa: F401

    capabilities = {"plan_travel", "search_flights", "assess_itinerary"}
    assert [playbook.name for playbook in matching_playbooks(prompt, capabilities)] == [
        "travel planning"
    ]
    assert matching_playbooks("What should I have for dinner?", capabilities) == []


def test_report_answer_prompt_is_grounded_to_one_completed_report():
    prompt = get_thinking_report_answer_prompt(
        "The installed price is $4,000.", {"artifacts": {"artifact-001": {"price": 4000}}}
    )
    for instruction in (
        "only the completed report",
        '"The report does not answer that."',
        "The installed price is $4,000.",
    ):
        assert instruction in prompt
    assert "artifact-001" not in prompt
