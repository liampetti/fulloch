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
