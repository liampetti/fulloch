"""Pre-dispatch argument coercion regression tests (pi-style, item 3).

Grammar-less remote models emit ``"75"`` for an int, ``"true"`` for a bool,
or a bare scalar where a list is expected. Each mismatch used to cost a full
JSON-repair round-trip; coercion absorbs the cheap ones before dispatch.
"""

import math
from typing import Optional

import pytest

from core.agent_emission import coerce_emission_args, normalize_emission
from tools.tool_registry import ToolRegistry


def set_brightness(entity: str, brightness: int = 50) -> str:
    return f"{entity}:{brightness}"


def set_fan_state(entity: str, on: bool = True) -> str:
    return f"{entity}:{on}"


def set_volume(level: float = 1.0) -> str:
    return str(level)


def add_things(things: list) -> str:
    return ",".join(things)


def set_timer(minutes: Optional[int] = None) -> str:
    return str(minutes)


def set_label(text: str) -> str:
    return text


@pytest.fixture
def registry():
    reg = ToolRegistry()
    for func in (set_brightness, set_fan_state, set_volume, add_things, set_timer, set_label):
        reg.register_tool(func)
    return reg


# (tool, raw args, expected args) — coercion must be exact and conservative:
# unconvertible values pass through untouched so the tool still rejects them.
COERCION_CASES = [
    ("set_brightness", ["lamp", "75"], ["lamp", 75]),
    ("set_brightness", ["lamp", 75], ["lamp", 75]),
    ("set_brightness", ["lamp", "75.0"], ["lamp", 75]),
    ("set_brightness", ["lamp", "seventy-five"], ["lamp", "seventy-five"]),
    ("set_brightness", ["lamp", 75.9], ["lamp", 75.9]),
    ("set_brightness", {"entity": "lamp", "brightness": "75"}, {"entity": "lamp", "brightness": 75}),
    ("set_fan_state", ["fan", "true"], ["fan", True]),
    ("set_fan_state", ["fan", "OFF"], ["fan", False]),
    ("set_fan_state", ["fan", "maybe"], ["fan", "maybe"]),
    ("set_fan_state", ["fan", True], ["fan", True]),
    ("set_volume", ["2.5"], [2.5]),
    ("set_volume", [3], [3.0]),
    ("set_volume", ["loud"], ["loud"]),
    ("add_things", "socks", [["socks"]]),
    ("add_things", [["socks", "hat"]], [["socks", "hat"]]),
    ("set_timer", ["10"], [10]),
    ("set_timer", [None], [None]),
    ("set_label", [42], [42]),  # str params are never rewritten
    ("set_label", ["ok"], ["ok"]),
]


@pytest.mark.parametrize("name, raw, expected", COERCION_CASES)
def test_registry_coerces_loosely_typed_arguments(registry, name, raw, expected):
    from utils.intents import coerce_args

    args, kwargs = coerce_args(raw)
    new_args, new_kwargs = registry.coerce_arguments(name, args, kwargs)
    if isinstance(expected, dict):
        # kwargs-style input stays kwargs-style.
        assert new_args == []
        assert new_kwargs == expected
    else:
        assert new_args == expected
        assert new_kwargs == {}


def test_unknown_tool_and_param_pass_through(registry):
    assert registry.coerce_arguments("no_such_tool", ["x"], {}) == (["x"], {})
    # Positional values beyond the schema's params are untouched.
    assert registry.coerce_arguments("set_label", ["a", "b", "c"], {}) == (["a", "b", "c"], {})


def test_parameterised_list_targets_are_handled(registry):
    reg = ToolRegistry()

    def add_items(items: list[str]) -> str:
        return ",".join(items)

    reg.register_tool(add_items)
    assert reg.coerce_arguments("add_items", ["solo"], {}) == ([["solo"]], {})
    assert reg.coerce_arguments("add_items", [["a", "b"]], {}) == ([["a", "b"]], {})


def test_postponed_string_annotations_are_resolved(registry):
    reg = ToolRegistry()

    def set_count(count: "int", ratio: "float" = 0.5) -> str:
        return f"{count}:{ratio}"

    reg.register_tool(set_count)
    assert reg.coerce_arguments("set_count", ["12"], {}) == ([12], {})
    assert reg.coerce_arguments("set_count", ["12", "1.5"], {}) == ([12, 1.5], {})


def test_non_finite_values_never_convert(registry):
    reg = ToolRegistry()

    def set_ratio(ratio: float) -> str:
        return str(ratio)

    reg.register_tool(set_ratio)
    # "nan"/"inf" parse as floats but are never a valid argument value.
    assert reg.coerce_arguments("set_ratio", ["nan"], {}) == (["nan"], {})
    assert reg.coerce_arguments("set_ratio", ["inf"], {}) == (["inf"], {})
    (nan_value,), _ = reg.coerce_arguments("set_ratio", [float("nan")], {})
    assert math.isnan(nan_value)
    assert reg.coerce_arguments("set_ratio", ["2.5"], {}) == ([2.5], {})


def test_multi_type_union_is_not_guessed(registry):
    # `brightness: int | str` style unions accept either member as-is.
    reg = ToolRegistry()

    def set_gain(channel: str, level: int | str = 10) -> str:
        return f"{channel}:{level}"

    reg.register_tool(set_gain)
    assert reg.coerce_arguments("set_gain", ["mic", "50"], {}) == (["mic", "50"], {})
    assert reg.coerce_arguments("set_gain", ["mic", 50], {}) == (["mic", 50], {})


def test_coerce_emission_args_preserves_shape_and_flags_changes(registry):
    from utils import intents

    emission = {
        "reply": "done",
        "actions": [
            {"intent": "set_brightness", "args": ["lamp", "75"]},
            {"intent": "set_fan_state", "args": {"entity": "fan", "on": "false"}},
            {"intent": "set_label", "args": ["untouched"]},
            {"intent": "no_such_tool", "args": ["x"]},
        ],
    }
    result = coerce_emission_args(emission, registry=registry, intent_services=intents)
    actions = result["actions"]
    # Positional stays positional, kwargs-style stays kwargs-style.
    assert actions[0]["args"] == ["lamp", 75]
    assert actions[1]["args"] == {"entity": "fan", "on": False}
    assert actions[2]["args"] == ["untouched"]
    assert actions[3]["args"] == ["x"]
    # Unchanged emissions are returned as the same object (no history churn).
    assert coerce_emission_args(result, registry=registry, intent_services=intents) is result


def test_normalize_emission_applies_coercion_before_dispatch(registry):
    from utils import intents

    emission = {"actions": [{"intent": "set_brightness", "args": ["lamp", "75"]}]}
    normalized = normalize_emission(
        emission, '{"actions": []}', regex_emission=None, user_prompt="dim the lamp",
        personality="balanced", registry=registry, intent_services=intents,
        requires_deep_think=lambda name: False,
    )
    assert normalized.emission["actions"][0]["args"] == ["lamp", 75]


# --- silent satellite sentinel helpers ---------------------------------------


def test_silent_emission_requires_native_voice_and_reply_only_shape():
    from core.agent_emission import is_silent_emission

    assert is_silent_emission({"reply": "*"}, enabled=True)
    assert is_silent_emission({"reply": "  *  "}, enabled=True)
    # Disabled outside native voice satellites: typed "*" stays a literal reply.
    assert not is_silent_emission({"reply": "*"}, enabled=False)
    # A "*" bundled with actions is an ordinary reply, never silence.
    assert not is_silent_emission({"reply": "*", "actions": [{"intent": "x", "args": []}]}, enabled=True)
    assert not is_silent_emission({"reply": "all done"}, enabled=True)
    assert not is_silent_emission(None, enabled=True)


def test_drop_silent_user_turn_only_removes_the_newest_matching_message():
    from core.agent_emission import drop_silent_user_turn

    history = [{"role": "user", "content": "um the lights"}]
    drop_silent_user_turn(history, "um the lights")
    assert history == []

    # Once tool results follow, the trace stays intact for the next turn.
    kept = [{"role": "user", "content": "a"}, {"role": "tool", "content": "b"}]
    drop_silent_user_turn(kept, "a")
    assert kept == [{"role": "user", "content": "a"}, {"role": "tool", "content": "b"}]

    # A different prompt is never dropped.
    other = [{"role": "user", "content": "the real question"}]
    drop_silent_user_turn(other, "a")
    assert other == [{"role": "user", "content": "the real question"}]

    drop_silent_user_turn([], "a")
