"""Conservative prompt specialization; ambiguous/action turns keep full routing.

This is an input-size policy, not an intent dispatcher. Tools still run through
the agent plan, availability checks and execution-evidence guards.
"""

import json
import re
from dataclasses import dataclass
from typing import Optional

from utils import prompts

_SOCIAL_TURN = re.compile(
    r"\s*(?:hello|hi|hey|good (?:morning|afternoon|evening)|"
    r"how are you(?: doing)?|thanks(?: a lot)?|thank you(?: very much)?|"
    r"(?:(?:please|can you|could you) )?play (?:a game|chess|cards)(?: with me)?|"
    r"(?:please )?tell me a joke)\s*[.!?]*\s*", re.I,
)
_PREFERENCE_QUESTION = re.compile(
    r"\s*(?:(?:what(?:['’]s| is)|what are) your favou?rite|"
    r"do you (?:like|love|enjoy|prefer)|how do you feel about|what do you think of)"
    r"\s+[^.!?;\n]+[.!?]*\s*", re.I,
)
_ADDITIONAL_REQUEST = re.compile(
    r"(?:[,;]|\b(?:and|then|also|but)\b)\s*(?:please |can you |could you |would you )?"
    r"(?:play|shuffle|put on|turn|switch|set|start|stop|pause|resume|open|close|lock|unlock|"
    r"dim|change|tell|send|save|write|add|remember|look|search|find|check|research)\b", re.I,
)


def preference_question(prompt: str) -> bool:
    """A fresh personal question can follow an unrelated assistant question."""
    return bool(_PREFERENCE_QUESTION.fullmatch(prompt) and not _ADDITIONAL_REQUEST.search(prompt))


def social_turn(prompt: str) -> bool:
    return bool(_SOCIAL_TURN.fullmatch(prompt) or preference_question(prompt))


_RESEARCH_TURN = re.compile(
    r"^\s*(?:yes[,\s]+)?(?:(?:please|can you|could you|would you|"
    r"i want you to|i(?:['’]d| would) like you to)\s+)*"
    r"(?:(?:research|investigate)\s+\S|"
    r"(?:(?:give me|do|run|perform|conduct)\s+)?(?:a\s+)?deep (?:analysis|research)\s+\S|"
    r"(?:do|run|perform|conduct|give me)\s+(?:me\s+)?(?:an?\s+)?analy[sz]is\s+\S|"
    r"analy[sz]e\s+\S)",
    re.I,
)
_CURRENT_DISCOVERY_TURN = re.compile(
    r"^\s*(?:(?:please|can you|could you|would you)\s+)*"
    r"(?:find|look up|search for|check)\b"
    r"(?=.*\b(?:latest|recent|current|trending)\b)"
    r"(?=.*\b(?:info(?:rmation)?|models?|trends?|news|sources?)\b).+\Z",
    re.I | re.S,
)
_COMPARISON_DISCOVERY_TURN = re.compile(
    r"^\s*(?:(?:please|can you|could you|would you)\s+)*"
    r"(?:find|look up|search for)\s+(?:the\s+)?"
    r"(?:cheapest|best|lowest[\s-]cost|least expensive)\b.+\Z", re.I | re.S,
)
_REPORT_CREATION = re.compile(
    r"(?:^\s*|[,;.!?]\s*|\band\s+)"
    r"(?:(?:yes|please|just|can you|could you|would you|i want you to|i need you to|"
    r"i(?:['’]d| would) like you to)\s+)*"
    r"(?:(?:create|generate|prepare|produce|draft|write|put together|give me|do|run|perform|conduct|"
    r"i (?:want|need)|i(?:['’]d| would) like)\s+"
    r"(?:(?:me|us)\s+)?(?:an?\s+|the\s+)?"
    r"(?:deep\b[^.!?]{0,45}\b(?:analysis|briefing|report|investigation|research)|"
    r"(?:(?:in-depth|detailed|background|research)\s+)+(?:analysis|briefing|report|investigation|research))\b"
    r"|(?:create|generate|prepare|produce|draft|write|put together)\s+(?:an?\s+|the\s+)?report\b"
    r"|(?:turn|transform|use|take|build on|expand on)\s+[^.!?]{1,120}?"
    r"\b(?:into|as|to (?:make|create|generate|prepare|produce|write))\s+"
    r"(?:an?\s+|the\s+)?(?:(?:deep|in-depth|detailed|background|research)\s+)*"
    r"(?:analysis|briefing|report)\b)",
    re.I,
)
_RESEARCH_REQUEST = re.compile(
    r"(?:^\s*|[,;.!?]\s*|\band\s+)(?:(?:yes|please|can you|could you|would you)\s+)*"
    r"(?:research\b|investigate\b|look into\b|(?:do|conduct)\s+(?:some\s+)?research\b|"
    r"(?:fais|lance)\s+une\s+(?:recherche|analyse approfondie)\b|"
    r"(?:haz|realiza)\s+(?:una\s+)?(?:investigación|análisis profundo)\b|"
    r"(?:recherchiere\s+|(?:erstelle|mach)\s+(?:eine|einen)\s+(?:gründliche Analyse|Recherchebericht)\b))"
    r"|\b(?:find|search for|look up)\b[^.!?]{0,60}\b(?:papers|studies|flights|hotels)\b"
    r"|\b(?:plan|compare|assess|evaluate)\b[^.!?]{0,60}\b(?:itinerary|trip|flights|hotels)\b"
    r"|^\s*can (?:this|the) itinerary work\b"
    r"|\bshould (?:i|we)\s+(?:buy|sell|hold|invest|switch)\b",
    re.I,
)
_SING_REQUEST = re.compile(
    r"\s*(?:(?:(?:please|can you|could you|would you)\s+)*sing(?:\s+me)?\s+"
    r"(?:a song|something)(?:\s+please)?"
    r"|chante(?:-moi)?\s+une chanson|sing(?:e)?(?: mir)? ein lied"
    r"|(?:cántame|canta(?: para mí)?) una canción)\s*[.!?]*\s*", re.I,
)
_CONTEXT_REFERENCE = re.compile(
    r"\b(?:it|that|this|them|those|these|earlier|previous|same|again|"
    r"continue|instead|more|also)\b", re.I,
)
_RESEARCH_CONTEXT = re.compile(
    r"\b(?:(?:the|as|from|discussed|said|covered|mentioned|outlined) above|"
    r"(?:what|everything) (?:we|you|i)(?:['’](?:ve|d)| (?:have|had|were))?"
    r"(?: just| been)? (?:said|discuss(?:ed|ing)|cover(?:ed|ing)|found|talk(?:ed|ing) about)|"
    r"(?:our|this|the|earlier|previous|above) (?:chat|conversation|discussion|exchange|thread)|"
    r"(?:this|that|earlier|previous|above) (?:topic|plan|idea|option|answer|report|analysis|message)|"
    r"(?:research|investigate|look into|analy[sz]e)\s+(?:this|that|it)(?=\s*(?:[,.!?]|$)))\b",
    re.I,
)
_RESEARCH_DECLINE = re.compile(
    r"^\s*(?:no[,.!]\s*(?:just|only|instead)\s+"
    r"(?:do (?:a )?quick|search|look it up|tell|answer|summari[sz]e)\b|"
    r"(?:please\s+)?(?:don['’]t|do not|no need to)\s+"
    r"(?:research|investigate|(?:do|start|queue|make|create|write)\s+(?:an?\s+|the\s+)?"
    r"(?:(?:background|deep|research)\s+)*(?:report|research|investigation)))",
    re.I,
)
_MIXED_ACTION = re.compile(
    r"\b(?:save|write|append|remember|remind|schedule|book|buy|order|delete|"
    r"send|announce|play|shuffle|pause|stop|resume|turn|switch|dim|set|lock|unlock|"
    r"open|close|cancel|tell|calendar|timer|todo)\b", re.I,
)
_RESEARCH_FOLLOW_UP = re.compile(
    r"(?:yes[,\s]+)?(?:(?:please|can you|could you|would you)\s+)*"
    r"(?:(?:do\s+)?(?:deep\s+)?research|investigate|"
    r"(?:do|write|create|generate) (?:the|a) report)"
    r"(?: (?:as above|that|it|based on what i said))?[.!?]*",
    re.I,
)
_RESEARCH_APPROVAL = re.compile(
    r"(?:yes|yeah|yep|sure|okay|ok|please do|go ahead|do it)(?:,? what i said above)?[.!?]*",
    re.I,
)


def is_standalone_research_request(user_prompt: str) -> bool:
    """Recognize an explicit research instruction without references or actions."""
    return bool(
        not is_research_follow_up(user_prompt)
        and (_RESEARCH_TURN.search(user_prompt) or _CURRENT_DISCOVERY_TURN.search(user_prompt)
             or _COMPARISON_DISCOVERY_TURN.search(user_prompt) or _REPORT_CREATION.search(user_prompt))
        and not _CONTEXT_REFERENCE.search(user_prompt)
        and not research_uses_conversation(user_prompt)
        and not _MIXED_ACTION.search(user_prompt)
    )


def requests_research(user_prompt: str) -> bool:
    """Recognize research requested in this turn, including in a compound request."""
    if _RESEARCH_DECLINE.match(user_prompt):
        return False
    if is_research_follow_up(user_prompt):
        return False  # A topicless command needs a topic from the same thread.
    return any(pattern.search(user_prompt) for pattern in (
        _REPORT_CREATION, _RESEARCH_REQUEST, _RESEARCH_TURN, _CURRENT_DISCOVERY_TURN, _COMPARISON_DISCOVERY_TURN,
    ))


def research_uses_conversation(user_prompt: str) -> bool:
    """Recognize references that tell the reporter to use this thread."""
    return bool(_RESEARCH_CONTEXT.search(user_prompt))


def is_research_follow_up(user_prompt: str) -> bool:
    """Recognize a request to start research using the prior topic."""
    return _RESEARCH_FOLLOW_UP.fullmatch(user_prompt.strip()) is not None


def is_research_approval(user_prompt: str) -> bool:
    return _RESEARCH_APPROVAL.fullmatch(user_prompt.strip()) is not None


def contextual_research_task(user_prompt: str, history: list[dict], clarification: str) -> str | None:
    """Resolve explicit report follow-ups using the latest real user topic."""
    prompt = user_prompt.strip()
    explicit = is_research_follow_up(prompt)
    if not explicit:
        if not is_research_approval(prompt):
            return None
        last_turn = next(
            (message for message in reversed(history) if message.get("role") in {"user", "assistant"}), {},
        )
        if last_turn.get("role") != "assistant" or last_turn["content"] not in (
            clarification, json.dumps({"reply": clarification}),
        ):
            return None
    for message in reversed(history):
        if message.get("role") != "user":
            continue
        topic = message["content"].strip()
        if not topic or is_research_follow_up(topic):
            continue
        if is_research_approval(topic) or _RESEARCH_DECLINE.match(topic):
            break
        if requests_research(topic) or (len(topic.split()) >= 3 and not social_turn(topic)):
            return topic
        break
    return None


def requests_a_song_from_assistant(user_prompt: str) -> bool:
    return _SING_REQUEST.fullmatch(user_prompt) is not None


def _unresolved_prior(history: list[dict]) -> bool:
    """Whether the newest prior message shows an unfinished flow: a tool
    observation awaiting an answer, an open question, an emitted action, or a
    pending task. The current user message is already appended by AgentLoop,
    so everything before it is what the model is continuing — such turns need
    the full schema and the full catalogue, because the next dispatch may
    depend on tools the current phrasing never mentions.
    """
    prior = history[:-1] if history and history[-1].get("role") == "user" else history
    if not prior:
        return False
    latest = str(prior[-1].get("content") or "")
    if (prior[-1].get("role") == "tool" or '"actions"' in latest
            or any(marker in latest.casefold() for marker in ("open task:", "pending task:"))):
        return True
    # An explicit web command specifies the tool even when the assistant
    # ended with a question. Keep the transcript for the topic. Mixed requests
    # still keep every tool through select_capability_sections.
    return "?" in latest and not (
        prior[-1].get("role") == "assistant" and history[-1].get("role") == "user"
        and prompts.explicit_web_search(history[-1].get("content") or "")
    )


def select_prompt_profile(user_prompt: str, history: list[dict], *, plan_active: bool = False) -> str:
    """Narrow only standalone social exchanges or explicit research handoffs.

    A confirmation, anaphoric request, ongoing plan, or latest unresolved
    question needs the full schema and its retained conversation context.
    """
    if plan_active:
        return "full"
    if preference_question(user_prompt):
        return "conversation"
    if _unresolved_prior(history):
        return "full"
    if _SOCIAL_TURN.fullmatch(user_prompt):
        return "conversation"
    if is_standalone_research_request(user_prompt):
        return "research"
    return "full"


@dataclass(frozen=True)
class TurnDirection:
    """One conservative decision per model turn.

    `profile` selects the prompt shape (utils.prompts.get_agent_system_prompt).
    `sections` is the guidance subset a *full-profile* turn keeps — or None to
    keep all guidance and the complete tool catalogue. Both projections come
    from the same signal map, so prose and signatures never disagree.
    `hidden` counts catalogue signatures the narrowing removed (telemetry),
    and `reason` records why the turn narrowed or stayed broad.
    """

    profile: str
    sections: Optional[frozenset] = None
    hidden: int = 0
    reason: str = "full"


def select_turn_direction(user_prompt: str, history: list[dict], *,
                          reply_only_retry: bool = False, plan_steps=(),
                          iteration: int = 0) -> TurnDirection:
    """The single direction decision: prompt profile plus focused narrowing.

    Consolidates what used to be two separate calls — profile selection here
    and `select_capability_sections` at the prompt call site — so the history
    guard that keeps follow-ups on an unfinished flow broad lives in one
    place instead of being duplicated (and drifting) in two.

    Narrowing only ever applies to full-profile turns: conversation, research,
    continuation and compose keep their contracted prompts; a replan iteration
    never narrows; and a turn continuing an unresolved flow (open question,
    pending task, tool result awaiting an answer) keeps the full catalogue
    except for an explicit web command after an assistant question.
    """
    if reply_only_retry:
        profile = "conversation"
    elif plan_steps and all(step.status == "completed" for step in plan_steps):
        # Every staged step finished: compose from observations, don't narrow.
        profile = "compose"
    elif plan_steps:
        profile = "continuation"
    else:
        profile = select_prompt_profile(user_prompt, history, plan_active=iteration > 0)

    if profile != "full":
        return TurnDirection(profile=profile, reason=profile)
    if iteration > 0:
        return TurnDirection(profile="full", reason="replan")
    if _unresolved_prior(history):
        return TurnDirection(profile="full", reason="unresolved-context")
    sections = prompts.select_capability_sections(user_prompt)
    if sections is None:
        # Unsignalled, or the matches span more than one tool group: the turn
        # is ambiguous about what it needs, so keep every section and tool.
        return TurnDirection(profile="full", reason="no-signal")
    from tools.tool_registry import tool_registry

    registered = tool_registry.registered_names()
    focused = prompts.focused_tool_names(sections, registered=registered)
    return TurnDirection(
        profile="full", sections=sections,
        hidden=len(registered - focused), reason="narrowed",
    )
