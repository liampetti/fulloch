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
