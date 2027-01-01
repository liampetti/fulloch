"""Tool-call markup salvage: converter, prose strip guard, emission wiring.

Regression for 2026-12-23: Qwen4 emitted raw <tool_call> XML on the OpenAI
endpoint; _ensure_json's prose skip passed it through (no '{' in the markup)
and the agent loop spoke it verbatim. The converter must salvage the exact
leaked dialect (ASCII fences per the fulloch.log dump), never raise on
malformed input, and the emission parser must fail safe instead of leaking.
"""

import pytest

from core.agent_emission import parse_model_emission
from core.tool_call_markup import (
    convert_tool_call_markup,
    has_tool_call_markup,
    strip_tool_call_markup,
)
from utils.intents import parse_agent_emission

# Exact emission that reached the user on 2026-12-23 (fulloch.log 16:26:42):
# ASCII tool_call fences around a Qwen4 XML function call.
LEAKED_EMISSION = """
<tool_call>
<function=external_information>
<parameter=query>
watch Gosford Park streaming Australia 2026
</parameter>
</function>
"""

MULTI_CALL = """
<tool_call>
<function=search_flights>
<parameter=origin>SYD</parameter>
<parameter=destination>MEL</parameter>
</function>
<tool_call>
<function name="get_weather"><parameter name="city">Gosford</parameter></function>
"""

JSON_PARAMS = (
    '<tool_call><function=set_thing><parameter=minutes>15</parameter>'
    "<parameter=on>true</parameter>"
    '<parameter=tags>["a", "b"]</parameter>'
    "</function>"
)

HERMES_JSON = (
    '<tool_call><function name="search_web">'
    '{"query": "gosford park", "max_results": 5}'
    "</function>"
)

# Hermes-style Unicode fences, built from escapes so this file stays ASCII.
HERMES_FENCE = (
    chr(0x27E8) + "tool_call" + chr(0x27E9)
    + """<function=get_weather><parameter=city>Gosford</parameter></function>"""
    + chr(0x27E8) + "/tool_call" + chr(0x27E9)
)


def test_converter_salvages_the_leaked_emission():
    assert convert_tool_call_markup(LEAKED_EMISSION) == {
        "actions": [
            {
                "intent": "external_information",
                "args": ["watch Gosford Park streaming Australia 2026"],
            }
        ]
    }


def test_converter_handles_multiple_calls_and_attribute_dialects():
    assert convert_tool_call_markup(MULTI_CALL) == {
        "actions": [
            {"intent": "search_flights", "args": {"origin": "SYD", "destination": "MEL"}},
            {"intent": "get_weather", "args": ["Gosford"]},
        ]
    }


def test_converter_lifts_json_parameter_values():
    assert convert_tool_call_markup(JSON_PARAMS) == {
        "actions": [
            {"intent": "set_thing", "args": {"minutes": 15, "on": True, "tags": ["a", "b"]}},
        ]
    }


def test_converter_handles_json_arguments_body():
    assert convert_tool_call_markup(HERMES_JSON) == {
        "actions": [
            {"intent": "search_web", "args": {"query": "gosford park", "max_results": 5}},
        ]
    }


def test_converter_handles_unicode_hermes_fence():
    assert convert_tool_call_markup(HERMES_FENCE) == {
        "actions": [{"intent": "get_weather", "args": ["Gosford"]}]
    }


def test_converter_caps_at_three_actions():
    blocks = [
        f"""<tool_call><function=tool_{i}><parameter=x>{i}
</parameter>
</function>
<tool_call>
"""
        for i in range(4)
    ]
    emission = convert_tool_call_markup(chr(10).join(blocks))
    assert [a["intent"] for a in emission["actions"]] == ["tool_0", "tool_1", "tool_2"]


# --- salvage failures and prose safety ---------------------------------------


def test_converter_returns_none_for_unsalvageable():
    # Truncated block: no closing tag, nothing complete to convert.
    assert convert_tool_call_markup("<tool_call><function=foo") is None
    assert convert_tool_call_markup("<tool_call>") is None
    # Plain prose and empty input.
    assert convert_tool_call_markup("I couldn't find that.") is None
    assert convert_tool_call_markup("") is None
    assert convert_tool_call_markup(None) is None


def test_converter_never_raises_on_malformed_input():
    for text in (
        "<tool_call><function=<broken>>",
        "<function=ok></function><tool_call>",
        "<tool_call><function=x><parameter=></parameter></function>",
        "<tool_call><function=a><parameter=b>c</parameter></function>",
    ):
        convert_tool_call_markup(text)  # must not raise


def test_markup_hint_ignores_prose_lookalikes():
    assert has_tool_call_markup("I love <3 and functions in Python") is False
    assert has_tool_call_markup("see <https://x.com>") is False
    assert has_tool_call_markup("Sure! <tool_call>") is True
    assert has_tool_call_markup("<function=foo>") is True
    assert has_tool_call_markup('<invoke name="x">') is True
    assert has_tool_call_markup(HERMES_FENCE) is True
    assert has_tool_call_markup("") is False
    assert has_tool_call_markup(None) is False


# --- strip guard --------------------------------------------------------------


def test_strip_removes_the_full_leaked_fence():
    assert strip_tool_call_markup(LEAKED_EMISSION) == ""


def test_strip_keeps_surrounding_prose():
    assert (
        strip_tool_call_markup("Let me check<parameter=query>gosford park</parameter> now.")
        == "Let me check now."
    )
    assert strip_tool_call_markup("Sure! <function=foo>bar</function> Done") == "Sure! Done"


def test_strip_handles_orphan_fragments():
    assert strip_tool_call_markup("Sure! </function> and <parameter=query> now") == "Sure! and now"
    # Truncated opening tag: removed up to end of line, never swallows the rest.
    truncated = """Hello <function=foo
world"""
    expected = """Hello
world"""
    assert strip_tool_call_markup(truncated) == expected


# --- parse_model_emission wiring ----------------------------------------------


def test_parse_model_emission_converts_leaked_markup():
    # The 2026-12-23 emission, parsed end to end: converted to a real plan.
    emission = parse_model_emission(LEAKED_EMISSION, parse=parse_agent_emission)
    assert emission == {
        "actions": [
            {
                "intent": "external_information",
                "args": ["watch Gosford Park streaming Australia 2026"],
            }
        ]
    }


def test_parse_model_emission_strips_markup_from_prose_reply():
    emission = parse_model_emission(
        "Let me check<parameter=query>gosford park</parameter> now.",
        parse=parse_agent_emission,
    )
    assert emission == {"reply": "Let me check now."}


def test_parse_model_emission_rejects_markup_only_emission():
    # Nothing salvageable and nothing left after stripping: unusable, so the
    # agent loop retries rather than reading tags aloud.
    with pytest.raises(ValueError, match="Unusable"):
        parse_model_emission(chr(60) + "tool_call" + chr(60) + "function=foo", parse=parse_agent_emission)


def test_parse_model_emission_strips_markup_fragment_from_prose():
    # A bare truncated tag inside prose: stripped, prose survives as reply.
    emission = parse_model_emission(
        "Sure! <function=foo", parse=parse_agent_emission
    )
    assert emission == {"reply": "Sure!"}


# --- bracket-leading prose vs JSON array attempts ----------------------------


def test_bracket_leading_prose_is_a_reply_not_a_parse_failure():
    # docker-vm context-loss incident: the model prefixed replies with
    # invented brackets ("[External information] ..."). The parser rejected
    # every "["-leading emission as malformed JSON while the transport's
    # _ensure_json already passed such prose through — the two disagreed.
    prose = "[External information] The Premier League table has Liverpool top."
    assert parse_model_emission(prose, parse=parse_agent_emission) == {"reply": prose}
    assert parse_model_emission("[Note] the lights are on", parse=parse_agent_emission) == {
        "reply": "[Note] the lights are on",
    }


@pytest.mark.parametrize("bad", ['["a"]', "[1, 2]", "[]", "["])
def test_json_array_attempts_stay_unusable(bad):
    # A bare [...] emission can never be spoken: genuine array attempts —
    # including the empty one, rejected before prose brackets were tolerated
    # — keep failing so the loop retries instead of reading "[]" aloud.
    with pytest.raises(ValueError, match="Unusable"):
        parse_model_emission(bad, parse=parse_agent_emission)
