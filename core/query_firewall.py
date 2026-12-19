"""Fast, conservative screen for transcripts that are obviously not queries.

A room full of conversation can contain speech never addressed to Fulloch:
TV dialogue, a report being read aloud, cross-talk. ASR-only wake detection
or an open follow-up window can send this speech to ASR. A wakeword homophone
("buy atticus", a bias-prompt "atticus" appended to narration) can open a
turn whose "command" is a paragraph of ambient speech. Every false turn is a
full agent call — prompt build, SLM generation, tool dispatch — and under
memory pressure that load is what tips llama-server over the edge.

Outside Conversation mode, `screen_query` rejects obvious noise and
`has_request_signal` requires positive evidence of a request, even after a
wakeword. Recognized commands and answers to a recent prompt can also qualify.
"""

import re
import threading
import time
from dataclasses import dataclass

# A declarative this long with no addressee marker is room narration, not a
# query. The threshold is deliberately generous: 6-7 word statements
# ("it's really cold in here tonight") can be indirect queries, and only
# clearly ambient narration (the 10+ word report/TV passages seen in the
# field) is rejected.
MIN_NARRATIVE_WORDS = 8

# The same transcript arriving over and over is a room (or the ASR decoder
# re-decoding one buffer), not a person repeating a command.
REPEAT_WINDOW_SECONDS = 60.0
REPEAT_MAX_HITS = 3

# Apostrophes are normalised so contraction expansion works for curly quotes
# too (HA aliases and some ASR backends emit them).
_APOSTROPHE_RE = re.compile(r"['\u2019]")

_CONTRACTIONS = {
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "ain't": "is not", "doesn't": "does not",
    "don't": "do not", "didn't": "did not", "can't": "can not",
    "cannot": "can not", "won't": "will not", "shan't": "shall not",
    "shouldn't": "should not", "couldn't": "could not",
    "wouldn't": "would not", "what's": "what is", "where's": "where is",
    "when's": "when is", "who's": "who is", "how's": "how is",
    "there's": "there is", "it's": "it is", "that's": "that is",
    "she's": "she is", "he's": "he is", "they're": "they are",
    "we're": "we are", "you're": "you are", "we've": "we have",
    "they've": "they have", "you've": "you have", "i'm": "i am",
    "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you'll": "you will", "you'd": "you would", "he'll": "he will",
    "she'll": "she will", "it'll": "it will", "we'll": "we will",
    "they'll": "they will", "let's": "let us", "gonna": "going to",
    "wanna": "want to", "gotta": "got to", "lemme": "let me",
}

# Voiced non-speech the decoder still turns into words. An utterance made
# only of these carries no command.
FILLER_TOKENS = frozenset({
    "uh", "um", "mm", "mmm", "hmm", "hm", "hum", "er", "ah", "ahh",
    "oh", "ohh", "mh", "mmh", "mmhmm", "hmmhm",
})

# Words that make text query-like wherever they appear: interrogatives plus
# the imperative/command vocabulary of smart-home, media and assistant verbs.
QUERY_MARKERS = frozenset({
    # Interrogatives — unambiguous question words anywhere in the text.
    "what", "where", "when", "why", "how", "who", "whom", "whose", "which",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    # Smart-home / device imperatives.
    "turn", "set", "toggle", "switch", "open", "close", "lock", "unlock",
    "dim", "brighten", "increase", "decrease", "raise", "lower", "adjust",
    # Media / playback.
    "play", "shuffle", "pause", "resume", "stop", "skip", "next", "previous", "volume",
    "mute", "unmute", "listen",
    # Information / assistant verbs.
    "tell", "give", "show", "find", "search", "look", "check", "get", "read",
    "announce", "remind", "schedule", "countdown", "timer", "alarm",
    "weather", "time", "date", "calendar", "calculate", "convert",
    "remember", "note", "add", "create", "make", "delete", "remove", "send",
    "call", "text", "email", "start", "cancel", "help",
})

# Auxiliaries that mark a question only in sentence-initial position
# ("is it time?" vs. "the light is on"). Mid-sentence they are declarative
# glue and must not rescue narration from the screen.
LEADING_QUESTION_WORDS = frozenset({
    "is", "are", "was", "were", "am", "do", "does", "did", "has", "have", "had",
})

# First/second-person pronouns: the speaker is involved, so even a declarative
# ("I'm cold", "my phone died") may be an indirect query. Never reject those.
ADDRESSEE_PRONOUNS = frozenset({
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
})

_TOKEN_SPLIT_RE = re.compile(r"[^a-z]+")
_QUESTION_STARTERS = frozenset({
    "what", "where", "when", "why", "how", "who", "whom", "whose", "which",
})
_MODALS = frozenset({
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
})
_QUESTION_AUXILIARIES = LEADING_QUESTION_WORDS | _MODALS
_SUBJECT_PRONOUNS = frozenset({"i", "you", "he", "she", "it", "we", "they"})
_REQUEST_VERBS = frozenset({
    "turn", "set", "toggle", "switch", "open", "close", "lock", "unlock",
    "dim", "brighten", "raise", "lower", "adjust", "increase", "decrease",
    "play", "shuffle", "pause", "resume", "stop", "skip", "mute", "unmute",
    "tell", "give", "show", "find", "search", "look", "check", "get", "read",
    "announce", "remind", "schedule", "calculate", "convert", "explain",
    "remember", "add", "create", "make", "delete", "remove", "send",
    "call", "start", "cancel", "help", "use", "compare", "summarize", "summarise", "translate",
    "define", "describe", "list", "recommend", "suggest", "write", "draft",
    "spell", "pronounce", "solve", "estimate", "plan", "repeat", "analyse", "analyze",
})
_REQUEST_PREFACE = re.compile(
    r"^(?:(?:uh|um|well|okay|ok|actually|please|and|so|let us)\s+)+"
)
_REQUEST_PREFIX = re.compile(r"^i (?:need|want|would like) (?:you to \S|to know \S|help\b)")
_CONFIRMATION = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|okay|ok|no|nope)(?: please)?"
    r"(?: go ahead| that works| that would be great)?$"
)
_REPLY_CORRECTION = re.compile(r"^(?:yes|no|never\s*mind|don['’]?t worry)\b[^,;]*[,;]")
_TIME_CONTINUATION = re.compile(
    r"and (?:today|tomorrow|tonight|yesterday|"
    r"(?:this|next|last) (?:week|month|year)|"
    r"(?:(?:on|next) )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
)


def _has_request_lead(normalized: str) -> bool:
    words = _REQUEST_PREFACE.sub("", normalized).split()
    if len(words) < 2:
        return False
    if words[:2] == ["do", "not"]:
        return len(words) > 2 and words[2] in _REQUEST_VERBS
    # "When I get home" and "what they were doing" are dependent clauses;
    # "when will I get home" has a question's word order.
    if words[0] in _QUESTION_STARTERS:
        return words[1] not in _SUBJECT_PRONOUNS
    if words[0] in _MODALS and words[1] in {"be", "do", "go", "have"}:
        return False  # "could be", "will do": an implied subject, not a question
    return (
        words[0] in _QUESTION_AUXILIARIES
        or words[0] in _REQUEST_VERBS
        or _REQUEST_PREFIX.match(" ".join(words)) is not None
    )


def has_request_signal(text: str, *, reply_to: str = "", allow_question_mark: bool = False) -> bool:
    """Find a leading question/command or a plausible answer to a recent prompt."""
    normalized = " ".join(tokenize(text))
    if _has_request_lead(normalized):
        return True
    if ("¿" in text or text.rstrip().endswith(("？", "؟")) or (
        allow_question_mark and text.rstrip().endswith("?")
    )) and any(char.isalpha() for char in text):
        return True

    prompt = reply_to.rstrip()
    if prompt and _TIME_CONTINUATION.fullmatch(normalized):
        return True
    if not prompt.endswith(("?", "？", "؟")):
        return False
    if _CONFIRMATION.fullmatch(normalized):
        return True
    if normalized.startswith(("yes ", "no ")) and _has_request_lead(normalized.split(" ", 1)[1]):
        return True
    correction = _REPLY_CORRECTION.match(text.lower())
    if correction and _has_request_lead(" ".join(tokenize(text[correction.end():]))):
        return True
    # Open and either/or questions can take a short slot answer ("Thursday",
    # "the kitchen", "42"). A yes/no question needs a response like "yes".
    last_question = re.split(r"[.!?。！？؟]\s+", prompt)[-1]
    prompt_words = tokenize(last_question)
    return bool(
        text.strip() and len(text.split()) <= 5
        and any(char.isalpha() for char in last_question)
        and (not prompt_words or prompt_words[0] not in _QUESTION_AUXILIARIES
             or " or " in last_question.lower())
    )


@dataclass(frozen=True)
class Verdict:
    """Outcome of `screen_query`: `allow` False only when *obviously* not a query."""

    allow: bool
    reason: str = ""


def tokenize(text: str) -> list[str]:
    """Lowercase, expand contractions, split into alphabetic tokens."""
    normalized = _APOSTROPHE_RE.sub("'", text.lower())
    for contracted, expanded in _CONTRACTIONS.items():
        if contracted in normalized:
            normalized = normalized.replace(contracted, expanded)
    return [tok for tok in _TOKEN_SPLIT_RE.split(normalized) if tok]


def screen_query(text: str, *, min_words: int = MIN_NARRATIVE_WORDS) -> Verdict:
    """Screen `text`; a Verdict whose `allow` is False marks it not a query.

    Rejection rules, each deliberately narrow:

    1. **Filler only** — every token is a voiced non-speech word ("uh",
       "mm-hmm"): the decoder turning non-speech into words.
    2. **Ambient narration** — at least `min_words` words, no "?", no
       query/command marker anywhere, no sentence-initial question auxiliary,
       and no first/second-person pronoun. This is the shape of room speech
       and media ("Robin consistently displays respectful behaviour towards
       teachers ...", "Teachers feel incredibly proud of her achievements"):
       statements *about* the world, never addressed to the assistant.

    Everything else — short clips, clipped commands ("lights off
    downstairs"), indirect queries ("it's really cold in here"), any text
    containing a question mark, marker or addressee pronoun — is allowed.
    """
    tokens = tokenize(text)
    if not tokens:
        # Empty/number-only: not the firewall's call (the bare-wakeword and
        # "nothing in utterance" paths own those).
        return Verdict(True)
    if all(tok in FILLER_TOKENS for tok in tokens):
        return Verdict(False, "filler only")
    if "?" in text:
        return Verdict(True)
    if len(tokens) < min_words:
        return Verdict(True)
    if _has_request_lead(" ".join(tokens)):
        return Verdict(True)
    if any(tok in QUERY_MARKERS for tok in tokens):
        return Verdict(True)
    if any(tok in ADDRESSEE_PRONOUNS for tok in tokens):
        return Verdict(True)
    return Verdict(False, "ambient narration (no addressee or command marker)")


class RepeatGate:
    """Per-satellite detector for the same transcript arriving over and over.

    A noisy room — or the ASR decoder re-decoding one buffer — produces the
    identical utterance several times within seconds; every copy would
    otherwise open its own agent turn. The gate records occurrences per
    normalized text and reports a repeat once `max_hits` land inside
    `window_seconds`. State lives on the `SatelliteSession`, so one room's
    chatter never suppresses another room's identical command.
    """

    def __init__(
        self,
        window_seconds: float = REPEAT_WINDOW_SECONDS,
        max_hits: int = REPEAT_MAX_HITS,
    ):
        self._window = window_seconds
        self._max_hits = max_hits
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def hit(self, text: str, now: float | None = None) -> bool:
        """Record one occurrence; True when it reaches the repeat threshold.

        The first `max_hits - 1` occurrences return False (dispatch as
        usual); the threshold'th and later ones return True (the caller
        drops the turn and stands the satellite down).
        """
        normalized = _APOSTROPHE_RE.sub("'", text.lower())
        key = re.sub(r"\W+", " ", normalized).strip()
        if not key:
            return False
        now = time.monotonic() if now is None else now
        with self._lock:
            # Drop entries that have aged out of the window, then record.
            live: dict[str, list[float]] = {}
            for text_key, hits in self._hits.items():
                fresh = [t for t in hits if now - t < self._window]
                if fresh:
                    live[text_key] = fresh
            self._hits = live
            hits = self._hits.setdefault(key, [])
            hits.append(now)
            # Unique chatter must not grow the store forever; a reset only
            # delays repeat detection, it never blocks a turn.
            if len(self._hits) > 256:
                self._hits.clear()
                self._hits[key] = [now]
            return len(hits) >= self._max_hits
