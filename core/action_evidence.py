"""Cheap, deliberately conservative guard for model-written completion claims.

This is not a semantic verifier. Never authorize prose merely because *some*
tool ran: operation results are rendered verbatim instead, preserving target
and outcome, including plain-string failures that classify as NORMAL.
"""

import re
from dataclasses import dataclass, field

from tools.capabilities import native_access_class
from utils.intents import StepKind, reactive_to_speech
from utils.prompts import ACTION_EXECUTION_REPAIR_PROMPT

RESEARCH_TOOLS = frozenset({"external_information", "search_web"})

_PAST = (
    r"turned|switched|opened|closed|locked|unlocked|set|adjusted|dimmed|brightened|"
    r"activated|deactivated|started|stopped|paused|resumed|skipped|played|saved|"
    r"added|deleted|removed|updated|created|sent|scheduled|cancelled|canceled|"
    r"extended|muted|unmuted|toggled|renamed|searched|checked|cross-checked|"
    r"verified|researched"
)
_CLAIM = re.compile(
    rf"\b(?:I|we)\s+(?:(?:have|'ve|’ve)\s+)?(?:just\s+|already\s+|successfully\s+)*"
    rf"(?:{_PAST})\b|\b(?:I|we)['’]ve\s+(?:just\s+|already\s+)?(?:{_PAST})\b|"
    rf"\b(?:has|have)\s+been\s+(?:successfully\s+)?(?:{_PAST})\b|"
    rf"^(?:done|all done|all set|taken care of)(?:[!.,:]|\s*$)|"
    rf"^(?:done[!,.:]\s*)?(?:{_PAST})\b|"
    r"\b(?:lamp|light|lights|blind|blinds|cover|door|lock|timer|music)\b"
    r"[^.!?\n]{0,60}\b(?:is|are)\s+(?:now|already)\s+"
    r"(?:(?:on|off|open|closed|locked|unlocked|set|playing|paused)\b|"
    r"at\s+(?:(?:full|maximum|minimum)\s+brightness\b|\d{1,3}\s*(?:%|percent\b)))",
    re.I,
)
_RESEARCH_CLAIM = re.compile(
    r"\b(?:I|we)(?:\s+have|['’]ve)?\s+(?:just\s+|already\s+|successfully\s+)*"
    r"(?:searched|checked|cross-checked|verified|researched)\b",
    re.I,
)


def claims_execution(text: str) -> bool:
    """Detect affirmative completion wording, not requests or future promises."""
    return bool(_CLAIM.search(text.strip()))


def claims_research_execution(text: str) -> bool:
    """Detect a claim that a search or verification actually occurred."""
    return bool(_RESEARCH_CLAIM.search(text.strip()))


def without_execution_claims(text: str) -> str:
    """Keep factual answers/questions when replacing untrusted confirmations."""
    return " ".join(sentence for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
                    if sentence and not claims_execution(sentence))


# A claim that the assistant stored something in long-term memory — a saved
# fact, a note, a standing instruction. Only true when a note-write actually
# executed this turn; otherwise it is a fabrication to withhold, like any
# device claim (seen live: "Noted. Going forward…" after remember_fact was
# withheld, with nothing saved).
_MEMORY_PAST = (
    r"noted|remembered|memori[sz]ed|logged|recorded|jotted|stored|saved|written|wrote"
)
# The saved/written path skips an attributive "saved note" (a note that already
# existed, e.g. "The web and saved note agree on the news") — that noun must not
# sit directly after the verb. Object/preposition phrasings ("saved that to
# memory", "written to your journal") still match.
_MEMORY_SAVE_CLAIM = re.compile(
    rf"\b(?:I|we)\s*(?:(?:have|'ve|’ve)\s+)?(?:just\s+|already\s+)?(?:{_MEMORY_PAST})\b"
    r"|\b(?:made|taken)\s+(?:a|the)\s+note\b"
    r"|\b(?:saved|written)\b(?!\s+(?:memor\w+|note\w*|journal|diary|log)\b)"
    r"[^.!?]{0,40}\b(?:memor\w+|note\w*|journal|diary|log)\b"
    r"|\b(?:memor\w+|note\w*|journal|diary)\b[^.!?]{0,40}\b(?:saved|written)\b",
    re.I,
)
# User instructions that ask for something to persist. A bare acknowledgement
# is only a false claim when the user actually asked for something to be
# remembered; a future-memory promise is always a claim (see below).
_STANDING_DIRECTIVE = re.compile(
    r"\b(?:remember|save|keep in mind|jot|store|from now on|going forward|in the future|"
    r"henceforth|next time|every time|whenever|always|make sure|don['’]?t forget)\b",
    re.I,
)
# A promise of future memory persistence — "I'll remember Bo", "I'll keep
# that in mind", "I'll make a note of it". The assistant's long-term memory
# is exactly the writes recorded this turn, so such a promise fabricates an
# action unless the write happens now, whether or not the user asked to
# remember (seen live: "I'll remember Bo as well." was delivered with
# nothing saved — the user believed the dog was remembered). Precision:
# "keep" counts only with "in mind" ("I'll keep it simple" is not a claim),
# and save/store/record/log need an object so "I'll save you the trip"
# stays clean.
_MEMORY_PERSISTENCE_PROMISE = re.compile(
    r"\b(?:I|we)\s*(?:'ll| will| shall)\s+"
    r"(?:remember|memori[sz]e|make a note|note|jot"
    r"|(?:save|store|record|log)\s+(?:that|this|it|them|those|these|my|your|their|his|her|the|a|an|all|some|what)"
    r"|keep\s+(?:that|this|it|them|those|these|my|your|their|his|her|all)(?:\s+\w+){0,2}\s+in\s+mind)\b",
    re.I,
)
# A behavioural commitment ("from now on I'll …") — not an action the turn's
# writes could ground, so it only counts as a false claim under a standing
# instruction, where the model otherwise papers over the un-recorded
# directive with chatter.
_BEHAVIORAL_PROMISE = re.compile(
    r"\b(?:from now on|going forward|henceforth|next time)[,.]?\s*(?:I|we)\s*(?:'ll| will)\b",
    re.I,
)
# The user asked for something to be recorded — "remember Bo", "note who's
# who", "save that". Unlike "remember to …" (a behavioural/reminder request
# that needs no write), a persistence request is only fulfilled by an actual
# write this turn, so when nothing was saved every acknowledgement of
# receipt is an unfulfilled claim (seen live: "also remember i have a dog
# named bo, a dalmatian" answered with the prose "Got it — Bo the
# dalmatian, noted.", no JSON action, nothing written).
_PERSISTENCE_REQUEST = re.compile(
    r"\b(?:remember|save|note|jot|keep in mind|write down)\s+(?:that\s+)?(?!to\b)\S",
    re.I,
)
# Acknowledgement-of-receipt or persistence-acknowledged wording. Past forms
# and fixed phrases only: offers ("Want me to remember Bo?") and honest
# capability statements ("I can't save that") use bare infinitives and stay
# clean without extra logic.
_ACKNOWLEDGMENT = re.compile(
    r"\b(?:noted|noting|remembered|memori[sz]ed|saved|recorded|logged|jotted|stored|"
    r"written\s+down|got(?:cha)?\s+(?:it|that)|will\s+do|all\s+set|"
    r"consider(?:ed)?\s+it\s+done)\b",
    re.I,
)
# Honest negation discloses the absence of a write rather than claiming one.
_HONEST_NEGATION = re.compile(
    r"\b(?:haven['\u2019]?t|hasn['\u2019]?t|hadn['\u2019]?t|can['\u2019]?t|couldn['\u2019]?t|won['\u2019]?t|"
    r"don['\u2019]?t|doesn['\u2019]?t|didn['\u2019]?t|isn['\u2019]?t|aren['\u2019]?t|wasn['\u2019]?t|am\s+not|never)\b",
    re.I,
)
_BARE_NOTED_ACK = re.compile(
    r"^\s*(?:(?:got it|okay|ok|alright|sure|right)[,.]\s*)?noted[.!]*\s*$", re.I,
)


def claims_future_memory_promise(reply: str) -> bool:
    """Whether a draft promises memory that only this turn's recorded writes
    can fulfil. Always a claim: the assistant has no memory beyond those
    writes, so "I'll remember Bo" with nothing recorded fabricates the
    action whether or not the user asked to remember."""
    return bool(_MEMORY_PERSISTENCE_PROMISE.search((reply or "").strip()))


def claims_unrecorded_memory_save(reply: str, *, prompt: str = "") -> bool:
    """Whether a draft claims long-term memory was written without a recorded write.

    First-person completion claims and future-memory promises always count.
    Under an explicit persistence request ("remember Bo"), an acknowledgement
    of receipt counts too — nothing was written, so it cannot have happened.
    Bare acknowledgements and behavioural commitments only count when the
    user's instruction actually asked for something to be remembered.
    """
    text = (reply or "").strip()
    if not text:
        return False
    if _MEMORY_SAVE_CLAIM.search(text) or claims_future_memory_promise(text):
        return True
    if not prompt:
        return False
    if (_PERSISTENCE_REQUEST.search(prompt) and _ACKNOWLEDGMENT.search(text)
            and not _HONEST_NEGATION.search(text)):
        return True
    if not _STANDING_DIRECTIVE.search(prompt):
        return False
    return bool(_BARE_NOTED_ACK.match(text) or _BEHAVIORAL_PROMISE.search(text))


def strip_unwritten_memory_claims(text: str, *, prompt: str = "") -> str:
    """Drop sentences claiming memory was saved or will be saved, keeping the
    rest verbatim. Last line of defence on delivery paths the one-round
    repair does not cover (e.g. a composed answer bundled with an unrelated
    operation's results). May return an empty string when the reply was
    nothing but the claim; the caller decides the fallback."""
    text = (text or "").strip()
    if not claims_unrecorded_memory_save(text, prompt=prompt):
        return text
    return " ".join(
        sentence for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence and not claims_unrecorded_memory_save(sentence, prompt=prompt)
    ).strip()


FALLBACK = "I couldn't confirm that the requested action was completed."
REPAIR = ACTION_EXECUTION_REPAIR_PROMPT


@dataclass
class ActionEvidence:
    # Actual dispatch records only, scoped to one run, never reconstructed from history.
    records: list = field(default_factory=list)
    research_records: list = field(default_factory=list)
    repairs: int = 0

    def record(self, action, step) -> bool:
        if action.get("intent") in RESEARCH_TOOLS:
            self.research_records.append((dict(action), step))
            return True
        # Use the access policy's execute-by-default classification. A new
        # mutation must never need a second registration to be grounded.
        if native_access_class(action.get("intent", "")) == "execute":
            self.records.append((dict(action), step))
            return True
        return False

    def response(self) -> str:
        from utils.response_language import response

        parts = []
        for action, step in self.records:
            if step.kind is StepKind.REACTIVE:
                text = reactive_to_speech(step.text)
            elif step.kind is StepKind.ERROR or not step.in_output:
                text = response("agent_result_unconfirmed", action=action['intent'].replace('_', ' '))
            else:
                text = step.text.strip()
            if text and text not in parts:
                parts.append(text)
        return " ".join(parts) or response("agent_confirmation_failed")

    def research_response(self) -> str:
        from utils.response_language import response

        parts = []
        for _action, step in self.research_records:
            if step.kind is StepKind.REACTIVE:
                text = reactive_to_speech(step.text)
            elif step.kind is StepKind.ERROR or not step.in_output:
                text = response("agent_web_unconfirmed")
            else:
                text = step.text.strip()
            if text and text not in parts:
                parts.append(text)
        return " ".join(parts) or response("agent_confirmation_failed")
