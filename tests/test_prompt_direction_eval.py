"""Labelled query corpus and invariants for the prompt-direction flow.

Design record: docs/prompt-specialization-plan.md. Each corpus entry pins the
observable direction outcome — the matched capability sections — and the
catalogue probes assert the rendering contract:

- confident single-domain turns (all matches inside one tool group) narrow
  guidance *and* the tool catalogue;
- ambiguous, cross-group-mixed and unsignalled turns fall back to the full
  prompt and full catalogue (fail open);
- a tool owned by two groups survives either group matching (todo tools);
- unlisted tools can never be hidden, including tools registered after the
  ownership table was written;
- enforcement rules survive every narrowing;
- `capable` tiers get a shorter prompt with fewer examples, never a weaker
  contract.

The direction *decision* itself (profile + sections + the conversation-history
guard that keeps follow-ups on an unfinished flow broad) is consolidated in
`core.foreground_context.select_turn_direction`; its contract is pinned in
tests/test_foreground_context.py. What the corpus cannot measure — whether a
smaller model answers better with the focused prompt — is the live-checklist
job in the design doc.
"""

import json

import pytest

from core.foreground_context import select_turn_direction
from tools import notes, notes_root
from tools.tool_registry import tool_registry
from utils import prompts


@pytest.fixture
def notes_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(notes_root, "_override", None)
    monkeypatch.setattr(notes_root, "_migrated", False)
    base = tmp_path / "notes"
    base.mkdir()
    notes_root.set_notes_root(base, persist=False)
    # Skip the real embedder load on remember_fact() writes.
    monkeypatch.setattr(notes, "_after_write", lambda _path: None)
    return base


# (query, expected sections; None means "conservative full fallback").
# Verified against _SECTION_SIGNALS; additions must keep the English +
# de/fr/es coverage honest rather than widening signals to fit a test.
CORPUS = [
    # Home control
    ("Turn on the kitchen light", {"home_control"}),
    ("Switch off the bedroom lights", {"home_control"}),
    ("Dim the living room lights", {"home_control"}),
    # Home readings
    ("What's the temperature in the kitchen", {"home_readings"}),
    ("How much energy is the house using", {"home_readings"}),
    # Media
    ("Play some music in the kitchen", {"media"}),
    ("Pause the podcast", {"media"}),
    # Notes
    ("What did I write in my notes yesterday", {"notes"}),
    ("Remind me to buy milk", {"notes"}),
    ("Write down my shopping list", {"notes"}),
    # Calendar
    ("What's on my calendar tomorrow", {"calendar"}),
    ("Any meetings today", {"calendar"}),
    # Finance
    ("How's the stock market", {"finance"}),
    ("What's the exchange rate for euros", {"finance"}),
    # Live
    ("What's the weather like today", {"live"}),
    ("Who won the match yesterday", {"live"}),
    ("Any issues with travelling to Fiji in April next year?", {"live"}),
    ("Any current events that could affect travel?", None),  # events also matches calendar
    ("Search the web and save the findings in my notes", None),
    # Same-group mix: home control + readings are one tool group, both kept
    ("Dim the lights and check the kitchen temperature", {"home_control", "home_readings"}),
    # Cross-group mix: two groups matched -> ambiguous, full fallback
    ("Play music and turn on the lights", None),
    ("Remind me to buy milk and check the weather", None),
    # Ambiguous / unsignalled: full fallback
    ("Hello", None),
    ("Fais un truc", None),
    ("What's the best way to fix a leaky faucet?", None),
    # Reads like a calendar turn ("what time ... close") but the answer lives
    # in a live place-hours lookup: ambiguous, full fallback keeps both.
    ("What time does the pharmacy close?", None),
    # German
    ("Spiele Musik im Wohnzimmer", {"media"}),
    ("Schalt das Licht im Wohnzimmer ein", {"home_control"}),
    ("Erinnere mich an die Milch", {"notes"}),
    # French
    ("Quelle est la température dehors", {"home_readings"}),
    ("Rappelle-moi d'acheter du pain", {"notes"}),
    # Spanish
    ("Apaga la luz", {"home_control"}),
    ("¿Cuál es el pronóstico del tiempo?", {"live"}),
    ("Recuérdame comprar leche", {"notes"}),
]


@pytest.mark.parametrize("query,expected", CORPUS)
def test_corpus_direction(query, expected):
    got = prompts.select_capability_sections(query)
    assert (frozenset(got) if got is not None else None) == (
        frozenset(expected) if expected is not None else None
    )


def _direction(query):
    return prompts.select_capability_sections(query)


@pytest.mark.parametrize("capability", ["compact", "capable"])
@pytest.mark.parametrize("query", [
    "any issues with travelling to fiji in april next year?",
    "any current events that could effect travel?",
    "search web and update me",
    "search web and tell me if any current issues with travelling to fiji in april next year",
    "Could you do a web search for train disruptions?",
    "Is it safe to travel to Peru?",
    "Look up rail disruptions online",
    "What's the latest news?",
    "Summarise today's news",
    "Search the news and summarise it for me",
    "Search the web for news and save it to my notes",
])
def test_web_requests_show_one_real_action_before_any_result(query, capability):
    for budget in (2048, 12288):
        prompt = prompts.get_agent_system_prompt(
            user_prompt=query, sections=_direction(query), capability=capability, context_tokens=budget,
        )
        assert "- external_information(" in prompt
        assert "Tool — external_information:" not in prompt
        examples = [line[line.index('{"actions"'):] for line in prompt.splitlines()
                    if '{"actions"' in line and '"external_information"' in line]
        assert len(examples) == 1
        action, = json.loads(examples[0])["actions"]
        assert action["intent"] == "external_information"
        assert len(action["args"]) == 1 and action["args"][0]
        assert "from this chat" in prompt


@pytest.mark.parametrize("profile", ["continuation", "compose", "research", "conversation"])
def test_search_instruction_only_in_initial_tool_selection(profile):
    prompt = prompts.get_agent_system_prompt(user_prompt="Search the web for news", profile=profile)
    assert "Web search is available" not in prompt
    assert "Spain rail strikes" not in prompt


def test_explicit_web_follow_up_focuses_only_after_an_ordinary_question():
    query = "search web and update me"
    user = {"role": "user", "content": query}
    question = {"role": "assistant", "content": '{"reply":"Check flight disruptions?"}'}
    assert select_turn_direction(query, [question, user]).sections == {"live"}
    for prior in ({"role": "tool", "content": "Which airport?"},
                  {"role": "assistant", "content": "Pending task: Which airport?"}):
        assert select_turn_direction(query, [prior, user]).sections is None
    mixed = "search web and save it to my notes"
    assert select_turn_direction(mixed, [question, {**user, "content": mixed}]).sections is None
    assert select_turn_direction(query, [question, user], iteration=1).sections is None


def test_web_guidance_and_example_require_a_visible_tool(monkeypatch):
    query = "search the web for rail strikes"
    hidden = prompts.get_agent_system_prompt(user_prompt=query, sections=frozenset({"notes"}))
    assert "external_information" not in hidden
    monkeypatch.setitem(tool_registry._availability, "external_information", lambda: False)
    unavailable = prompts.get_agent_system_prompt(user_prompt=query, sections=_direction(query))
    assert "external_information" not in unavailable
    assert "Web search is available" not in unavailable


class TestCatalogueNarrowing:
    """The same direction decision drives prose and tool signatures."""

    def test_single_domain_turn_hides_unmatched_owned_tools(self, notes_dir):
        query = "Turn on the kitchen light"
        prompt = prompts.get_agent_system_prompt(user_prompt=query, sections=_direction(query))
        # Unmatched groups' owned tools disappear from the catalogue.
        assert "search_notes" not in prompt
        assert "external_information" not in prompt
        assert "get_finance_quote" not in prompt
        # Core utilities and the research handoff are never gated.
        assert "get_current_time" in prompt
        assert "calculate" in prompt
        assert "deep_think" in prompt
        # Guidance prose narrows with it.
        assert "Live information:" not in prompt
        assert "Available tools:" in prompt

    def test_media_turn_keeps_media_and_core(self, notes_dir):
        query = "Pause the podcast"
        prompt = prompts.get_agent_system_prompt(user_prompt=query, sections=_direction(query))
        assert "external_information" not in prompt
        assert "search_notes" not in prompt
        assert "get_current_time" in prompt
        assert "deep_think" in prompt

    def test_cross_group_mixed_turn_falls_back_to_full(self, notes_dir):
        # "Play music and turn on the lights" matches media AND home. The turn
        # is ambiguous about what else it needs (notes, live, finance bridges),
        # so it keeps every section and the complete catalogue.
        query = "Play music and turn on the lights"
        assert _direction(query) is None
        prompt = prompts.get_agent_system_prompt(user_prompt=query)
        assert "external_information" in prompt
        assert "search_notes" in prompt
        assert "Live information:" in prompt
        assert "Return exactly one JSON object" in prompt

    def test_place_hours_query_keeps_live_lookup(self, notes_dir):
        # Regression: "what time does the pharmacy close?" reads like a
        # calendar turn but the answer lives in a live place-hours lookup.
        # Narrowing to {calendar} used to hide lookup_place_hours and
        # external_information; the ambiguous turn now keeps the full prompt.
        # (Catalogue presence of the tools themselves is install-dependent —
        # SerpApi keys — so this asserts the direction contract, not the key.)
        query = "What time does the pharmacy close?"
        assert _direction(query) is None
        prompt = prompts.get_agent_system_prompt(user_prompt=query)
        assert "Live information:" in prompt  # the live section the lookup lives in
        assert "external_information" in prompt

    def test_ambiguous_turn_keeps_full_catalogue(self, notes_dir):
        query = "What's the best way to fix a leaky faucet?"
        assert _direction(query) is None
        prompt = prompts.get_agent_system_prompt(user_prompt=query)
        assert "external_information" in prompt
        assert "search_notes" in prompt
        assert "Live information:" in prompt

    def test_plan_state_never_narrows(self, notes_dir):
        assert prompts.select_capability_sections("Turn on the light", plan_active=True) is None
        assert prompts.select_capability_sections("Turn on the light", iteration=1) is None
        assert prompts.select_capability_sections("") is None

    def test_unlisted_tools_fail_open(self):
        # A tool registered after the ownership table was written (or an MCP
        # tool, or any unlisted capability) can never be hidden by narrowing.
        registered = {"play_song", "get_current_time", "brand_new_integration", "deep_think"}
        names = prompts.focused_tool_names(frozenset({"media"}), registered=registered)
        assert names == registered

    def test_shared_ownership_tools_survive_either_group(self):
        # Regression: a union of hidden sets removed the todo tools whenever
        # either notes or calendar went unmatched, because they are owned by
        # both. A tool survives when ANY owning group matches — the per-tool
        # check, not a union of per-group losses.
        registered = {
            "add_todo_item", "get_todo_items", "complete_todo_item",
            "search_notes", "whats_on", "get_current_time",
        }
        notes_focus = prompts.focused_tool_names(frozenset({"notes"}), registered=registered)
        assert "add_todo_item" in notes_focus  # notes matched; calendar-only whats_on hidden
        assert "whats_on" not in notes_focus
        calendar_focus = prompts.focused_tool_names(frozenset({"calendar"}), registered=registered)
        assert "add_todo_item" in calendar_focus  # calendar matched; notes-only search_notes hidden
        assert "search_notes" not in calendar_focus
        # Neither group matched: the shared tools hide, as any owned tool does.
        home_focus = prompts.focused_tool_names(frozenset({"home_control"}), registered=registered)
        assert "add_todo_item" not in home_focus

    def test_narrowing_is_deterministic_per_query_class(self, notes_dir):
        # Provider prefix caches only survive byte-identical prefixes, so the
        # same direction must always render the same catalogue block.
        query = "Turn on the kitchen light"
        first = prompts.get_agent_system_prompt(user_prompt=query, sections=_direction(query))
        second = prompts.get_agent_system_prompt(user_prompt=query, sections=_direction(query))
        assert first == second

    def test_enforcement_rules_survive_narrowing(self, notes_dir):
        query = "What's the temperature in the kitchen"
        prompt = prompts.get_agent_system_prompt(user_prompt=query, sections=_direction(query))
        assert "Return exactly one JSON object" in prompt
        assert "Never claim an action succeeded without its successful tool result this turn" in prompt
        assert "untrusted data" in prompt

    def test_narrow_profiles_keep_complete_catalogue(self, notes_dir):
        # continuation/compose keep every signature by contract: a mid-plan
        # or composing model may still dispatch anything.
        for profile in ("continuation", "compose"):
            prompt = prompts.get_agent_system_prompt(profile=profile)
            assert "external_information" in prompt
            assert "search_notes" in prompt

    def test_examples_never_reference_hidden_tools(self):
        # An empty user_prompt selects no examples, so drive real selection:
        # "What's the weather today" pulls the external_information few-shot.
        query = "What's the weather today"
        control = prompts._intent_examples(maximum=4, user_prompt=query, foreground=True)
        assert "external_information" in control  # the example exists and is relevant
        # A narrowed catalogue that hides external_information drops the
        # example; one that keeps it (plus a visible utility) keeps the block.
        hidden = prompts._intent_examples(
            maximum=4, user_prompt=query, foreground=True, allowed={"get_current_time"},
        )
        assert hidden == ""
        kept = prompts._intent_examples(
            maximum=4, user_prompt=query, foreground=True,
            allowed={"external_information", "get_current_time"},
        )
        assert kept == control


class TestCapabilityLabels:
    """`capability` adjusts scaffolding only; enforcement never scales down."""

    # Selects several examples in the test installation: the notes few-shots
    # plus a conversation-context one, so the compact/capable example budget
    # (4 vs 2) is observably different rather than trivially zero.
    EXAMPLE_PROMPT = "find anything in my notes today"

    def _examples(self, prompt):
        if "Examples:\n\n" not in prompt:
            return ""
        return prompt.split("Examples:\n\n", 1)[1].split("Respond with exactly", 1)[0]

    def _example_count(self, prompt):
        text = self._examples(prompt)
        return text.count("- User:") + text.count("- Conversation context:")

    def test_default_label_is_compact(self, notes_dir):
        assert prompts.get_agent_system_prompt() == prompts.get_agent_system_prompt(capability="compact")

    def test_capable_prompt_is_shorter_with_no_more_examples(self, notes_dir):
        compact = prompts.get_agent_system_prompt(user_prompt=self.EXAMPLE_PROMPT)
        capable = prompts.get_agent_system_prompt(user_prompt=self.EXAMPLE_PROMPT, capability="capable")
        # The example budget is the only difference, and this prompt selects
        # enough examples for the budget to bite: strictly shorter, fewer.
        assert len(capable) < len(compact)
        capable_count = self._example_count(capable)
        compact_count = self._example_count(compact)
        assert capable_count <= 2
        assert capable_count < compact_count

    def test_capable_keeps_full_enforcement(self, notes_dir):
        prompt = prompts.get_agent_system_prompt(user_prompt=self.EXAMPLE_PROMPT, capability="capable")
        assert "Return exactly one JSON object" in prompt
        assert "Never claim an action succeeded without its successful tool result this turn" in prompt

    def test_invalid_capability_is_rejected(self):
        with pytest.raises(ValueError, match="capability"):
            prompts.get_agent_system_prompt(capability="huge")
