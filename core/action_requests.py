"""Require a user instruction for each model-selected operation before dispatch.

The deterministic command matchers already bind an instruction to a tool. For
free-form model plans, neither tool availability nor a previous tool result
establishes permission. Unrecognized requests can be restated explicitly.
"""

import json
import re

from tools.capabilities import native_access_class
from utils.intents import coerce_args
from utils.number_words import number_words

from .agent_plan import action_key

_PREFIX = re.compile(
    r"(?:(?:please|now|just|also|then|can you|could you|would you|will you|"
    r"i want you to|i need you to|i'd like you to|would you mind)\s+)*"
)
_SPLIT = re.compile(r"[,;!?\n]|\.(?!\d)|\b(?:and(?: then)?|then|also)\b")
_QUOTED = re.compile(r'''"[^"]*"|“[^”]*”|`[^`]*`|(?<!\w)'[^']*'(?!\w)''')
_APPROVAL = re.compile(r"(?:yes|yeah|yep|sure|okay|ok|please do|go ahead|do it)(?:,? please)?[.!]*")
_PROPOSAL = re.compile(r"(?:shall i|should i|would you like me to|want me to) (.+)\?", re.I)
_NEGATED = re.compile(r"\b(?:don't|do not|never|mustn't|shouldn't|wouldn't|can't|not to)\b")

# Match at the start of a request clause. Mentioning a tool, song, room, or
# device in the middle of a question is insufficient.
_REQUESTS = {
    "play_song": r"play|shuffle .+\bplaylist|put on|start (?:playing|(?:the )?music)|i(?:'d like| want) to hear",
    "pause": r"pause|stop(?: (?:the )?(?:music|playback|song|audio|spotify|tv))?$",
    "resume": r"resume|unpause|continue (?:playing|playback|the music)|play again",
    "skip": r"skip|next (?:song|track)",
    "previous": r"previous (?:song|track)|go back (?:a|one) (?:song|track)",
    "ha_volume_set": r"(?:set|change|adjust|make|turn) .*\b(?:volume|sound)|volume",
    "ha_volume_up": r"(?:raise|increase|turn up) .*volume|(?:turn|make) .*\b(?:louder|volume up)|volume up",
    "ha_volume_down": r"(?:lower|decrease|turn down) .*volume|(?:turn|make) .*\b(?:quieter|volume down)|volume down",
    "ha_select_source": r"(?:select|change|switch|set) .*\b(?:source|input|hdmi|tv)",
    "ha_mute": r"mute|silence",
    "unmute": r"unmute",
    "turn_on": r"(?:turn|switch|power) .*\bon|enable|could we get some light",
    "turn_off": r"(?:turn|switch|power|shut) .*\boff|disable",
    "toggle": r"toggle",
    "ha_set_brightness": r"dim|brighten|(?:set|adjust|change|make|turn) .*\b(?:bright\w*|darker|dimmer)|"
                         r"(?:set|adjust|change|make|turn) .*\b(?:lights?|lamps?|them|it) (?:to|up|down|at)",
    "ha_set_color": r"(?:make|change|set|turn) .*\b(?:colou?r|lights?|lamps?)",
    "ha_lock": r"lock",
    "ha_unlock": r"unlock",
    "ha_open_cover": r"(?:open|raise) .*\b(?:blinds?|shades?|covers?|doors?|curtains?|garage|valves?|gates?)",
    "ha_close_cover": r"(?:close|shut|lower) .*\b(?:blinds?|shades?|covers?|doors?|curtains?|garage|valves?|gates?)",
    "ha_stop_cover": r"stop .*\b(?:blinds?|shades?|covers?|doors?|curtains?)",
    "ha_set_cover_position": r"(?:set|move|raise|lower|open|close) .*\b(?:blinds?|shades?|covers?|curtains?|doors?)",
    "ha_set_fan_speed": r"(?:set|change|adjust|turn|make) .*\bfan",
    "ha_run_script": r"(?:run|execute|start) .+",
    "ha_activate_scene": r"(?:activate|turn on|start|set) .+",
    "start_countdown": r"remind me|(?:start|set|create) .*\b(?:timers?|countdown|alarm|minutes?|seconds?|hours?)|timer",
    "cancel_timer": r"(?:cancel|stop|delete|clear) .*\b(?:timers?|countdown|alarm)",
    "extend_timer": r"(?:add|extend|increase) .*\b(?:timer|countdown|minutes?|seconds?|hours?)",
    "create_calendar_event": r"schedule|book|(?:add|create|put|set up) .*\b(?:calendar|meeting|event|appointment|reminder)",
    "add_todo_item": r"(?:add|put|create) .*\b(?:list|todo|to-do|task)",
    "complete_todo_item": r"(?:mark|complete|check off|remove|take|cross) .*\b(?:list|todo|task|done|complete)",
    "send_satellite_message": r"announce|broadcast|send .*\bmessage|tell (?!me\b|us\b)",
    "write_note": r"save|remember|note|jot down|(?:write|create|make|take|add|put|append) .*\b(?:note\w*|journal|diary)|keep in mind",
    "insert_at_obsidian_cursor": r"insert|paste|put .*\bcursor",
    "rename_active_obsidian_note": r"rename|retitle",
    "delete_active_obsidian_note": r"(?:delete|remove|trash) .*\bnote",
    "replace_selected_obsidian_text": r"replace|rewrite|edit .*\bselection",
}
_SCOPED = {"on": "turn_on", "off": "turn_off", "brightness": "ha_set_brightness",
           "brightness_step": "ha_set_brightness", "color": "ha_set_color", "temperature": "ha_set_climate"}
_EQUIVALENT = {"append_to_note": "write_note", "append_to_today": "write_note",
               "remember_fact": "write_note", "ha_adjust_light_brightness": "ha_set_brightness"}


def _instructions(prompt, prior):
    text = prompt.strip().casefold().replace("’", "'")
    if _APPROVAL.fullmatch(text) and prior and prior[-1].get("role") == "assistant":
        # Only an immediate, explicit proposal can be accepted by a bare yes.
        proposal = str(prior[-1].get("content", "")).strip()
        if proposal.startswith("{"):
            try:
                proposal = str(json.loads(proposal).get("reply", ""))
            except ValueError:
                return []
        match = _PROPOSAL.fullmatch(proposal)
        if not match or re.search(r"\bor\b", proposal, re.I):
            return []
        text = match[1].casefold()
    text = _QUOTED.sub("", text)
    if _NEGATED.search(text):
        return []
    return [_PREFIX.sub("", part.strip(), count=1) for part in _SPLIT.split(text) if part.strip()]


def _target_words(target):
    if not isinstance(target, str):
        return set()
    return set(re.findall(r"[^\W_]+", target.casefold()))


def _mentions_target(target, clause):
    words = _target_words(target) - {"the", "a", "an"}
    return bool(words and words <= _target_words(clause))


def _device_requested(target, clause):
    if not isinstance(target, str):
        return False
    label = target.split(".", 1)[-1]
    if _mentions_target(label, clause):
        return True
    # A previously unresolved bare light name can acquire a room on retry.
    # Never use a shared noun like "door" to substitute the front for the back.
    if re.fullmatch(r"(?:turn|switch) (?:on|off) (?:the )?(?:lights?|lamps?)", clause):
        return clause.split()[-1] in _target_words(label)
    # Allow a single dropped letter in a longer spoken name, e.g. "frnt door".
    missing = _target_words(label) - _target_words(clause)
    if len(missing) == 1:
        word = missing.pop()
        spoken = _target_words(clause)
        return len(word) >= 5 and any(word[:i] + word[i + 1:] in spoken for i in range(len(word)))
    return False


def _requested_temperature(clause, value, target):
    if type(value) not in (int, float) or not -100 <= value <= 200:
        return False
    # Require the requested setpoint itself, including the fractional part.
    match = re.fullmatch(
        r"(?:set|change|adjust|heat|cool|warm|make|turn) (.+?) (?:to|at) (.+?)(?:\s*°?\s*"
        r"(?:degrees? ?)?(?:celsius|fahrenheit|c|f)?)?(?: please)?", clause,
    )
    if not match:
        return False
    subject, amount = match.groups()
    if re.search(r"\b(?:light\w*|lamp\w*|brightness|volume|timer|fan|blinds?)\b", subject):
        return False
    # A temperature request for one room cannot authorize a different room.
    generic = {"the", "thermostat", "heating", "temperature", "ac", "air", "conditioner", "climate"}
    named = _target_words(target) - generic
    if named and not named <= _target_words(subject):
        return False
    if not named and not (generic - {"the"}) & _target_words(subject):
        return False
    if re.fullmatch(r"-?\d+(?:\.\d+)?", amount):
        return float(amount) == value
    return amount.replace("-", " ") == number_words(str(value)).replace("-", " ")


def _matches(name, action, clause):
    args, kwargs = coerce_args(action.get("args"))

    def arg(index, key, default=None):
        return kwargs.get(key, args[index] if index < len(args) else default)

    if name == "ha_hassil_area":
        operation = arg(3, "operation")
        # A misplaced brightness operation is rejected by the typed tool,
        # which provides the model with its argument order for a repair.
        if operation == "set" and arg(2, "domain") == "brightness":
            operation = "brightness"
        name = _SCOPED.get(str(operation))
        if name == "ha_set_climate":
            return _requested_temperature(clause, arg(4, "value"), arg(1, "location"))
    if name == "ha_set_climate":
        mode = arg(2, "hvac_mode")
        return (not mode or str(mode).casefold() in clause.split()) and _requested_temperature(
            clause, arg(1, "temperature"), arg(0, "entity"),
        )
    if name == "ha_mute" and not arg(1, "muted", True):
        name = "unmute"
    if name == "ha_set_color":
        color = arg(4, "value") if action["intent"] == "ha_hassil_area" else arg(1, "color")
        if not _mentions_target(color, clause):
            return False
    if name == "play_song":
        if arg(3, "shuffle", False) and "shuffle" not in clause.split():
            return False
        destination = arg(2, "entity")
        if destination and not _mentions_target(destination, clause):
            return False
        if re.match(r"play (?:a game|a role|chess|cards|with|along)\b", clause):
            return False
    if name in {"ha_lock", "ha_unlock", "ha_open_cover", "ha_close_cover", "turn_on", "turn_off", "toggle",
                "send_satellite_message"}:
        target = arg(0, "target" if name == "send_satellite_message" else "entity")
        if action.get("intent") == "ha_hassil_area":
            target = arg(1, "location")
        if not _device_requested(target, clause):
            return False
    if name == "ha_vacuum":
        operation = arg(1, "action", "start")
        return "vacuum" in clause and clause.startswith({
            "start": ("start ", "vacuum ", "clean "), "pause": "pause ", "stop": "stop ",
            "dock": ("dock ", "send ", "return "), "locate": ("find ", "locate "),
        }.get(str(operation), ()))
    if name in {"ha_activate_scene", "ha_run_script"}:
        target = str(arg(0, "scene_name" if name == "ha_activate_scene" else "script_name"))
        if not _mentions_target(target.split(".")[-1], clause):
            return False
    # Generic services and new execute tools need their own explicit policy.
    pattern = _REQUESTS.get(_EQUIVALENT.get(name, name))
    return bool(pattern and re.match(rf"(?:{pattern})\b", clause))


def unrequested_action(actions, prompt, prior, registry, *, steps=(), laya_context=None):
    """Check the whole emission before its first effect, including on replans."""
    clauses = _instructions(prompt, prior)

    def consume(name, action):
        for index, clause in enumerate(clauses):
            if _matches(name, action, clause):
                clauses.pop(index)
                return True
        return False

    # A completed action used its instruction already. The plan can reuse its
    # cached result, but a later call with changed arguments needs a new clause.
    completed = {step.key: step.action for step in steps if step.status == "completed" and step.observation_ref}
    for previous in completed.values():
        name = registry.canonical_name(previous["intent"]) or previous["intent"]
        if native_access_class(name) == "execute":
            consume(name, previous)
    for action in actions:
        name = registry.canonical_name(action["intent"]) or action["intent"]
        if native_access_class(name) != "execute" or (completed and action_key(action, registry) in completed):
            continue
        if (laya_context and name == laya_context.get("intent") == "ha_set_brightness"
                and len(clauses) == 1 and re.fullmatch(r"do .+ instead", clauses[0])):
            args, _ = coerce_args(action.get("args"))
            if len(args) == 2 and args[1] == laya_context.get("value"):
                clauses.clear()
                continue
        if not consume(name, action):
            return name
    return None
