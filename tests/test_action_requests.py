"""A model proposal must not be enough to change the user's environment."""

from unittest.mock import Mock

import pytest

from core import agent_loop as al
from core.action_requests import unrequested_action
from core.foreground_context import select_prompt_profile
from tests.test_assistant_web_search import _emissions
from tests.test_assistant_web_search import turn as turn

PLAY = {"intent": "play_song", "args": ["rainbow"]}
CLIMATE = {"intent": "ha_set_climate", "args": ["downstairs_office", 42.5]}


@pytest.fixture
def devices(turn):
    play = Mock(return_value="Playing Rainbow.")
    temperature = Mock(return_value="Temperature set.")
    al.tool_registry.register_tool(play, name="play_song", aliases=["play"])
    al.tool_registry.register_tool(temperature, name="ha_set_climate", aliases=["ha_thermostat"])
    return play, temperature


@pytest.mark.parametrize("source", ["voice", "text"])
def test_rainbow_follow_up_forces_conversation_and_rejects_both_actions(turn, devices, source):
    turn.loop.source = source
    turn.loop.ha_area = "Downstairs Office"
    turn.history.extend([
        {"role": "user", "content": "what's your favorite color"},
        {"role": "assistant", "content": '{"reply":"Beige. Humor me?"}'},
    ])
    _emissions(turn, {"actions": [PLAY, CLIMATE]}, {"reply": "I like all seven colours."})
    assert turn.loop.run("do you like rainbows") == "I like all seven colours."
    for request in turn.host._generate_with_context_recovery.call_args_list:
        assert "Available tools:" not in request.kwargs["system_prompt"]
        assert "Downstairs Office" not in request.kwargs["system_prompt"]
    assert turn.stats.tool_dispatches == 0
    assert not any("play_song" in item["content"] for item in turn.history)
    assert [call.args[0] for call in turn.host._emit_agent_event.call_args_list] == ["plan"]
    for tool in devices:
        tool.assert_not_called()


@pytest.mark.parametrize("prompt", [
    "What's your favourite colour?", "Do you enjoy music?", "Do you like to play music?",
    "Hello", "How do you feel about the thermostat?",
])
def test_social_turn_cannot_replan_into_an_action(turn, devices, prompt):
    _emissions(turn, {"actions": [PLAY]}, {"actions": [CLIMATE]})
    assert turn.loop.run(prompt)
    assert turn.host._generate_with_context_recovery.call_count == 2
    assert turn.stats.tool_dispatches == 0


def test_game_request_does_not_take_the_playback_fast_path(turn, devices, monkeypatch):
    from utils.intent_catch import catchAll

    monkeypatch.setattr(al, "catchAll", catchAll)
    _emissions(turn, {"reply": "Let's play."})
    assert turn.loop.run("Can you play chess with me?") == "Let's play."
    devices[0].assert_not_called()


@pytest.mark.parametrize("prompt,actions", [
    ("Why do rainbows form?", [PLAY, CLIMATE]),
    ("Is the thermostat at 42.5 degrees?", [CLIMATE]),
    ("Don't play Rainbow", [PLAY]),
    ("Don't turn on the lights and play Rainbow", [PLAY]),
    ('Tell me what "stop and play Rainbow" means', [PLAY]),
    ("What happens if I set the thermostat to 42.5?", [CLIMATE]),
    ("Play Rainbow", [PLAY, CLIMATE]),
    ("Play Rainbow", [PLAY, PLAY]),
    ("Set the thermostat to 22 degrees", [CLIMATE]),
    ("Set the bedroom thermostat to 42.5 degrees", [CLIMATE]),
    ("Set the lights to 42.5 percent", [CLIMATE]),
    ("Set the thermostat to 22 and play 42.5", [PLAY, CLIMATE]),
    ("How many colours are there?", [{"intent": "play", "args": ["rainbow"]}]),
    ("What is the temperature?", [{"intent": "ha_thermostat", "args": {"entity": "office", "temperature": 22}}]),
])
def test_rejects_whole_model_batch_before_first_dispatch(turn, devices, prompt, actions):
    _emissions(turn, {"actions": actions})
    assert turn.loop.run(prompt)
    assert turn.stats.tool_dispatches == 0
    for tool in devices:
        tool.assert_not_called()


def test_replan_after_read_does_not_authorize_playback(turn, devices):
    al.tool_registry.register_tool(lambda: "Reactive question: Which room?", name="get_temperature")
    _emissions(turn, {"actions": [{"intent": "get_temperature", "args": []}]}, {"actions": [PLAY]})
    turn.loop.run("How warm is it?")
    assert turn.stats.tool_dispatches == 1
    devices[0].assert_not_called()


def test_changed_arguments_on_replan_need_a_second_request(turn, devices):
    _emissions(turn, {"actions": [PLAY, {"intent": "external_information", "args": ["news"]}]},
               {"actions": [{"intent": "play_song", "args": ["another song"]}]})
    turn.loop.run("Play Rainbow and find the news")
    devices[0].assert_called_once_with("rainbow")
    turn.search.assert_called_once()


@pytest.mark.parametrize("prompt,name,target", [
    ("Turn on the lamp", "turn_on", "heater"),
    ("Turn on the bedroom lights", "turn_on", "kitchen lights"),
    ("Open the weather note", "ha_open_cover", "garage door"),
    ("Unlock the back door", "ha_unlock", "lock.front_door"),
    ("Set the fan to fifty percent", "ha_set_brightness", "lights"),
    ("Turn off the lights", "ha_set_brightness", "lights"),
])
def test_unrelated_device_does_not_match_a_shared_verb(turn, prompt, name, target):
    tool = Mock()
    al.tool_registry.register_tool(tool, name=name)
    _emissions(turn, {"actions": [{"intent": name, "args": [target]}]})
    turn.loop.run(prompt)
    tool.assert_not_called()


def test_cpu_semantic_route_cannot_turn_a_question_into_a_command(turn, devices):
    turn.host.llm_enabled = False
    turn.host.laya_enabled = True
    turn.host.laya_router = Mock()
    turn.host.laya_router.route.return_value = {"actions": [PLAY]}
    turn.host._speak_no_ai_fallback = Mock(return_value="Unavailable.")
    assert turn.loop.run("Why do rainbows form?") == "Unavailable."
    assert turn.loop.run("Do you like rainbows?") == "Unavailable."
    turn.host.laya_router.route.assert_called_once()
    devices[0].assert_not_called()


@pytest.mark.parametrize("value", ["21.5", "twenty one point five"])
def test_explicit_mixed_request_allows_both_operations(turn, devices, value):
    args = {"entity": "office", "temperature": 21.5}
    _emissions(turn, {"actions": [PLAY, {"intent": "ha_thermostat", "args": args}]})
    turn.loop.run(f"Please play Rainbow and set the office thermostat to {value} degrees")
    devices[0].assert_called_once_with("rainbow")
    devices[1].assert_called_once_with(**args)


def test_shuffle_needs_an_explicit_music_request(turn, devices):
    action = {"intent": "play_song", "args": {"artist_query": "best discovers playlist", "shuffle": True}}
    assert unrequested_action([action], "Shuffle the Best Discovers playlist.", [], al.tool_registry) is None
    for prompt in ("shuffle the cards", "don't shuffle the playlist", "play best discovers playlist"):
        assert unrequested_action([action], prompt, [], al.tool_registry) == "play_song"


def test_explicit_follow_up_only_authorizes_the_proposal(turn, devices):
    prior = [{"role": "assistant", "content": '{"reply":"Would you like me to play Rainbow?"}'}]
    assert unrequested_action([PLAY], "yes", prior, al.tool_registry) is None
    assert unrequested_action([PLAY, CLIMATE], "yes", prior, al.tool_registry) == "ha_set_climate"
    assert unrequested_action([PLAY], "yes", [], al.tool_registry) == "play_song"
    assert select_prompt_profile("Do you like rainbows and can you play Rainbow?", prior) == "full"


@pytest.mark.parametrize("name,args", [
    ("ha_hassil_area", ["area", "office", "climate", "temperature", 22]),
    ("ha_service", ["climate", "set_temperature", "climate.office", '{"temperature":22}']),
    ("turn_on", ["heater"]), ("ha_unlock", ["door"]), ("start_countdown", ["22 minutes"]),
    ("append_to_today", ["Rainbows"]), ("future_mutation", []),
])
def test_other_execution_tools_cannot_piggyback_on_music(turn, devices, name, args):
    tool = Mock()
    al.tool_registry.register_tool(tool, name=name)
    _emissions(turn, {"actions": [PLAY, {"intent": name, "args": args}]})
    turn.loop.run("Play Rainbow")
    devices[0].assert_not_called()
    tool.assert_not_called()


# ---------------------------------------------------------------------------
# Notification card actions (Phase 4 spoken path)
# ---------------------------------------------------------------------------

def _act(notification_id, action_type):
    return {"intent": "act_on_notification", "args": [notification_id, action_type]}


READ_NOTIF = {"intent": "read_notification", "args": ["n-abc123"]}
LIST_NOTIFS = {"intent": "list_notifications", "args": []}


def test_fact_card_needs_explicit_approval_and_cannot_be_replaced_by_a_freeform_write():
    action = _act("n-abc123", "remember_fact")
    prior = [{"role": "assistant", "content": "Should I remember that fact?"}]
    for prompt in ("yes", "do not save that fact", "read this fact", "remember to buy coffee"):
        assert unrequested_action([action], prompt, prior, al.tool_registry) == "act_on_notification"
    assert unrequested_action([action], "Please remember that fact.", prior, al.tool_registry) is None
    direct = {"intent": "remember_fact", "args": ["invented content"]}
    assert unrequested_action([direct], "save that fact", prior, al.tool_registry) == "remember_fact"
    assert unrequested_action([direct], "yes", prior, al.tool_registry) == "remember_fact"
    assert unrequested_action([direct], "Write a note about coffee", [], al.tool_registry) == "remember_fact"
    assert unrequested_action([READ_NOTIF, action], "Read it and save that fact", [], al.tool_registry)
    assert unrequested_action([direct], "Remember that I like coffee", [], al.tool_registry) is None


def test_standing_instruction_authorizes_remembering():
    remember = {"intent": "remember_fact", "args": ["cross-check medical sources before answering"]}
    for prompt in (
        # The live failure: a standing instruction split across clauses was
        # withheld, and the model then claimed "Noted." without saving.
        "Next time I ask about anything medical related, make sure to cross check "
        "DSM or other verifiable medical sources before answering.",
        "From now on, always remember to double-check medical facts.",
        "Please remember that I'm allergic to penicillin.",
        "Make a note that I prefer window seats, going forward.",
    ):
        assert unrequested_action([remember], prompt, [], al.tool_registry) is None


@pytest.mark.parametrize("prompt", [
    "Just note who's who",
    "Please note that Frankie is my wife",
    "Note down that Quinn is the eldest",
    "Jot down that Robin is the youngest",
])
def test_explicit_note_directive_authorizes_remembering(prompt):
    # The live failure: the user's "just note who's who" was withheld because
    # remember_fact demanded a remember/save directive; the model's repair
    # plan was withheld too, and the fabricated "Done." claim was itself
    # withheld — the note never reached the fact store.
    remember = {"intent": "remember_fact", "args": ["Family: Frankie is the wife"]}
    assert unrequested_action([remember], prompt, [], al.tool_registry) is None


def test_bare_yes_accepts_a_plain_note_proposal():
    # A bare approval accepts an immediate, explicit proposal — including one
    # that offers to note something; only fact-card proposals stay closed.
    remember = {"intent": "remember_fact", "args": ["Family: Frankie is the wife"]}
    note_proposal = [{"role": "assistant", "content": "Shall I just note who's who?"}]
    assert unrequested_action([remember], "yes", note_proposal, al.tool_registry) is None
    fact_proposal = [{"role": "assistant", "content": "Should I remember that fact?"}]
    assert unrequested_action([remember], "yes", fact_proposal, al.tool_registry) == "remember_fact"


def test_note_references_stay_card_only():
    # The suggested-fact protection covers "note" as well as remember/save:
    # a bare "that fact" reference cannot authorize model-supplied content.
    direct = {"intent": "remember_fact", "args": ["invented content"]}
    assert unrequested_action([direct], "note that fact", [], al.tool_registry) == "remember_fact"
    assert unrequested_action([direct], "remember this", [], al.tool_registry) == "remember_fact"


@pytest.mark.parametrize("prompt", [
    "make sure to cross check the DSM before answering",  # directive, no standing qualifier
    "always play jazz when I cook",                       # standing qualifier, no remember directive
    "what should I make for dinner?",
])
def test_remember_fact_requires_both_directive_and_standing_qualifier(prompt):
    remember = {"intent": "remember_fact", "args": ["something"]}
    assert unrequested_action([remember], prompt, [], al.tool_registry) == "remember_fact"


def test_automation_card_action_needs_an_explicit_automation_request():
    action = _act("n-abc123", "create_automation")
    assert unrequested_action([action], "Set that automation up.", [], al.tool_registry) is None
    assert unrequested_action([action], "create the routine from the card", [], al.tool_registry) is None
    assert unrequested_action([action], "tell me more about it", [], al.tool_registry) == "act_on_notification"
    # A bare yes cannot authorize a card action — and the check-in proposal
    # ("read them, or look in the app?") is never accepted by a bare yes.
    assert unrequested_action([action], "yes", [], al.tool_registry) == "act_on_notification"


def test_one_card_action_type_does_not_authorize_another():
    calendar = _act("n-abc123", "add_calendar_event")
    assert unrequested_action([calendar], "Schedule that on my calendar.", [], al.tool_registry) is None
    assert unrequested_action([calendar], "Add that to my todo list.", [], al.tool_registry) == "act_on_notification"
    todo = _act("n-abc123", "add_todo")
    assert unrequested_action([todo], "Add that to my list.", [], al.tool_registry) is None
    assert unrequested_action([todo], "Schedule that on my calendar.", [], al.tool_registry) == "act_on_notification"
    for prompt, action in (
        ("Add milk to my list", todo),
        ("Add swimming on my calendar", calendar),
        ("Create a different automation", _act("n-abc123", "create_automation")),
    ):
        assert unrequested_action([action], prompt, [], al.tool_registry) == "act_on_notification"
    direct = {"intent": "add_todo_item", "args": ["something else"]}
    assert unrequested_action([direct], "Add that to my list", [], al.tool_registry) == "add_todo_item"


def test_read_notification_needs_an_explicit_read_request():
    assert unrequested_action([READ_NOTIF], "Read them, please.", [], al.tool_registry) is None
    assert unrequested_action([READ_NOTIF], "speak the first one", [], al.tool_registry) is None
    assert unrequested_action([READ_NOTIF], "ok thanks", [], al.tool_registry) == "read_notification"


def test_listing_notifications_is_never_gated():
    # Reading the inbox is a read-class tool: no permission clause needed.
    assert unrequested_action([LIST_NOTIFS], "what did you find out?", [], al.tool_registry) is None
    assert unrequested_action(
        [LIST_NOTIFS, READ_NOTIF], "what did you find out?", [], al.tool_registry
    ) == "read_notification"
