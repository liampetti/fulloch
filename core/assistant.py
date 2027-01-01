"""
Main assistant orchestration module.

Handles wakeword detection, intent processing, and response generation.
"""

import hashlib
import inspect
import json
import logging
import os
import queue
import random
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from tools import notes
from utils.completeness import should_commit_provisional
from utils.intent_catch import catchAll
from utils.prompts import (
    CACHE_PRIMING_USER_PROMPT,
    IMAGE_ANALYSIS_SYSTEM_PROMPT,
    get_agent_system_prompt,
    get_conversation_summary_context,
    get_conversation_title_prompt,
    get_greeting_system_prompt,
    get_greeting_user_prompt,
    get_idle_conversation_summary_prompt,
    get_web_summary_system_prompt,
)

from . import deep_think, learning, thinking_reports, turn_history
from .agent_loop import (
    _PROMPT_STRIP_CHARS,
    AgentLoop,
)
from .audio import SAMPLE_RATE, AudioCapture
from .backends import ASR, LLM, TTS, get_loader, get_module, resolve_models
from .background_jobs import BackgroundJob, BackgroundJobManager, JobStatus
from .breeze_controls import apply_delivery as apply_breeze_delivery
from .breeze_controls import extract_delivery_request as extract_breeze_delivery_request
from .chat_attachments import ChatImage, ImageTurnBusy
from .higgs_controls import apply_delivery, extract_delivery_request
from .idle_summaries import IdleSummaryQueue, validate_summary
from .model_cascade import ModelCascade, Tier
from .query_firewall import FILLER_TOKENS, RepeatGate, has_request_signal, screen_query
from .research_task import (
    is_unresolved_task_reference,
    match_research_task,
    resolve_research_task,
    task_status_intent,
)
from .satellite import SatelliteSession
from .satellite_context import current_conversation_id
from .satellite_context import current_satellite_id as _current_satellite_id
from .slm import RemoteUnreachable, generate_slm, load_slm
from .telemetry import event as telemetry_event
from .text_utils import clean_for_display, clean_for_tts, split_sentences, spoken_for_tts
from .tts_session import TtsSession, parse_barge_time
from .tts_sinks import BroadcastEvent as _BroadcastEvent
from .tts_sinks import BroadcastSink as _BroadcastSink
from .tts_sinks import GainSink as _GainSink
from .tts_sinks import NonBlockingSink as _NonBlockingSink
from .tts_sinks import safe_sink as _safe_sink
from .turn_arbiter import TurnArbiter
from .turn_history import (
    CHAT_SESSION_TIMEOUT_S,
    COMPACTED_TOOL_TRACE_MAX_CHARS,
    CONTEXT_TRIM_KEEP_MIN,
    HISTORY_MAX_MESSAGES,
)
from .turn_history import (
    CONTEXT_EXHAUSTED_REPLY as CONTEXT_EXHAUSTED_REPLY,
)
from .turn_stats import TurnStats, set_model_labels
from .url_utils import is_local_endpoint

logger = logging.getLogger(__name__)

CONVERSATION_TITLE_TIMEOUT_S = 15.0
RECENT_RESEARCH_SECONDS = 30 * 60
# Ceiling for an auto-detected remote context window. A server configured
# for a huge training context (e.g. 262144) would otherwise give every
# install a ~240K-token history budget; larger windows are only used when
# pinned explicitly via n_context.
MAX_AUTO_DETECTED_CONTEXT_TOKENS = 32768


def _active_conversation_history(assistant) -> list:
    """Use per-thread history when initialized; retain lightweight test/legacy hosts."""
    history_for = getattr(assistant, "_history_for", None)
    return history_for(None) if callable(history_for) else assistant._history


class ConversationModeUnavailable(RuntimeError):
    """Raised when an exclusive Conversation mode session cannot be opened."""


# Names accepted by general.log_level, for the settings-console hot-apply
# (mirrors the map in app.py; the root logger level is the live handle).
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}

# Pre-rendered alert tone played over the satellite before a timer's spoken
# reminder (see Assistant._play_alarm_tone). Regenerate with dev/gen_sound.py.
ALARM_WAV_PATH = "./data/wav/alarm.wav"

# Strips every non-word character. The self-echo check uses this so ASR's
# "1254" / "am" still match the assistant's spoken "12 54" / "a m" — the
# get_time tool spells digits out with spaces and ASR re-concatenates them.
_NON_WORD_RE = re.compile(r"\W+")

# Parakeet commonly prefixes an echo of TTS with a short acknowledgement
# ("Okay, the lights are off"). These do not identify a user request, so the
# self-echo matcher ignores them before comparing the substantive transcript.
_SELF_ECHO_PREFIX_TOKENS = frozenset(
    {
        "okay",
        "ok",
        "yeah",
        "yep",
        "yup",
        "sure",
        "alright",
        "all",
        "right",
        "well",
        "so",
        "uh",
        "um",
        "hmm",
        "hm",
        "mm",
        "mhm",
    }
)


# Short tokens that Qwen3-ASR (and Whisper) commonly hallucinate from
# background noise when English is enforced. None of these can match a real
# wakeword, so dropping them globally is safe. Checked against the
# punctuation-stripped lowercase transcription.
_ASR_NOISE_TOKENS: frozenset[str] = frozenset(
    {
        "yeah",
        "yep",
        "yup",
        "okay",
        "ok",
        "sure",
        "hmm",
        "hm",
        "uh",
        "um",
        "uh huh",
        "thanks",
        "thank you",
        "thank you very much",
        "you're welcome",
        "welcome",
        "bye",
        "goodbye",
        "see you",
        "see ya",
        "alright",
        "all right",
        "right",
        "oh",
        "so",
        "cough",
        # ASR prompt-echo: on non-speech (a cough), the context-biased decoder
        # regurgitates its context label instead of transcribing. Drop it before
        # routing so it can't open a spurious follow-up window. See
        # `asr_context_hint` / asr.py:context.
        "technical terms",
    }
)

# An acknowledgement can answer a prompt after playback. Without that
# context the same tokens are common ASR hallucinations or side talk.
_VOICE_ACK_TOKENS = frozenset({"yeah", "yep", "yup", "okay", "ok", "sure"})

# Bare stop commands that interrupt an active turn without any wakeword.
# Kept separate from _barge_re so the idle wakeword detector stays strict.
# These fire in _check_barge_in only (already gated by _turn_active), so
# the false-positive risk is low; _is_self_echo still runs first to suppress
# "stop" spoken by the assistant's own TTS.
_BARGE_STOP_RE = re.compile(
    r"\b(?:stop|halt|cancel|pause|quiet|enough)\b",
    re.IGNORECASE,
)

# Innocuous tokens allowed alongside a stop word without turning a bare stop
# into a redirect. "Atticus, stop talking now please" is still a pure stop —
# an instruction to cease entirely — not a new command. Used by
# `_is_pure_stop` to decide whether a barge-in should open a follow-up window.
_STOP_FILLER_TOKENS = frozenset(
    {
        "talking",
        "speaking",
        "listening",
        "now",
        "please",
        "it",
        "that",
        "this",
        "thanks",
        "thank",
        "you",
        "just",
        "right",
        "ok",
        "okay",
        "be",
    }
)
_POLITE_STOP_PREFIX_RE = re.compile(r"^(?:please )?(?:can|could|would|will) you\s+")

# Only complete, unambiguous dismissals: trailing instructions must reach the
# agent. Normalize punctuation before matching to tolerate ASR contractions.
_FOLLOW_UP_DISMISSAL_RE = re.compile(
    r"(?:no\s+)?(?:never\s*mind|dont worry about (?:it|that)|"
    r"do not worry about (?:it|that)|forget (?:it|that)|stop listening|im done|were done)"
    r"(?:\s+(?:please|thanks|thank you))?"
)
_FOLLOW_UP_THANKS = frozenset({"thanks", "thank you", "thank you very much"})
_DECLINED_OFFER_RE = re.compile(
    r"\b(?:would you like|do you want|shall i|should i|can i|may i)\b[^?]*\?\s*$",
    re.IGNORECASE,
)


def _build_wakeword_pattern(wakeword: str) -> str:
    """Compile a tolerant wakeword matcher pattern.

    Tolerates two ASR foibles:
      - Punctuation / whitespace runs between tokens ("Hey, Jarvis") via
        a `\\W+` join between words.
      - The s↔z swap that names like "Atticus" / "Atticuz" trigger — any
        `s` or `z` in the wakeword is matched by `[sz]`, so the same
        configured wakeword catches either pronunciation.
    Wraps the whole thing in word boundaries so "atticus" doesn't fire
    inside a longer word like "atticuses".
    """

    def _tolerant_word(word: str) -> str:
        return "".join("[sz]" if c in "sz" else re.escape(c) for c in word)

    tokens = [_tolerant_word(w) for w in wakeword.split()]
    return r"\b" + r"\W+".join(tokens) + r"\b"


# Optional greetings before the name, including during barge-in.
_WAKE_GREETINGS = ("hey", "hay", "hi", "hello", "ok", "okay")


def _build_barge_pattern(wakeword: str, base_pattern: str) -> str:
    """Compile a prefix-tolerant matcher for the barge-in check only.

    Returns `base_pattern` OR-ed with a bare-name matcher built by stripping
    any leading greeting tokens off `wakeword` and applying the same tolerant
    builder as `_build_wakeword_pattern`. This lets a user interrupt a
    multi-word preset with just the name. Idle detection uses `base_pattern`.
    """
    tokens = wakeword.split()
    while len(tokens) > 1 and tokens[0] in _WAKE_GREETINGS:
        tokens.pop(0)
    bare_name = _build_wakeword_pattern(" ".join(tokens))
    return f"(?:{base_pattern})|(?:{bare_name})"


# Spoken phrase pools live in `utils.phrases` — edit them there.
from utils.phrases import (  # noqa: E402
    ACK_CACHE_ATTRS,
    ACK_PHRASES,
    BUSY_PHRASES,
    GREETING_TOPICS,
    LLM_ERROR_PHRASES,
    NO_AI_PHRASES,
    REMINDER_PREFIX_PHRASES,
    STARTUP_CACHE_SPECS,
    TOOL_UNAVAILABLE_PHRASES,
)

# Token cap for free-text web-search summaries. These prompts ask for a few
# sentences, but they run without the agent GBNF grammar, so on a remote endpoint
# nothing bounds length — Qwen3.5 was seen
# generating 3000+ tokens (~45s) "summarising" web snippets. A spoken answer of a
# few sentences is well under this; truncating free text past it is harmless
# (unlike the JSON agent call, where a cap could break parsing). The local path
# was unaffected only because its grammar stops generation almost immediately.
SUMMARY_MAX_NEW_TOKENS = 256
# Medical/health summaries run with thinking enabled (see
# `current_medical_lookup`), so the budget also covers the reasoning tokens.
# Measured live: reasoning+answer fits comfortably under this for the DSM
# source-authority check; the remote reply ceiling (>=1024) honours it.
SUMMARY_MAX_NEW_TOKENS_MEDICAL = 1024

# Time window after a barge-in cancel during which incoming ASR results
# are discarded. ASR inference is ~200ms on this GPU, so 500ms reliably
# catches anything already in flight at the moment of cancel; a real
# user reply takes ≥1.5s (silence detection + min utterance) to be
# enqueued by the recorder, so it lands well clear of this window.
DROP_AFTER_CANCEL_S = 0.5

# A failed remote endpoint should not be retried for every utterance in a
# noisy room. The next ordinary request after this delay probes for recovery.
REMOTE_LLM_RETRY_COOLDOWN_S = 30.0

# Conversation mode is permissive by design, so give overlapping speakers a
# brief chance to finish before sending only the latest request to the agent.
CONVERSATION_TURN_SETTLE_S = 0.75
DEFAULT_MAX_VOICE_SATELLITES = 6

# --- Household speaker recognition (Phase 5) ---------------------------------
# A shared-microphone turn only reaches the speaker model when the satellite's
# "Recognise speakers" switch is on and the utterance is not a deterministic
# fast-path command. The PCM snapshot is bounded on both ends: shorter than
# the minimum there is nothing reliable to embed, longer than the maximum the
# embedding cost stops paying off (enrolment clips cap at the same 12s).
SPEAKER_PCM_MIN_SECONDS = 1.5
SPEAKER_PCM_MAX_SECONDS = 12.0
# Recognition runs beside the turn, never ahead of it: the worker waits at
# most this long for the match, then answers as a guest and drops the late
# result. The first use loads the model, hence the generous bound.
SPEAKER_IDENTIFY_TIMEOUT_S = 5.0

# A bare wakeword (no command following) is the shape the ASR decoder most
# readily fabricates from voiced non-speech: the `asr_context_hint` prompt primes
# the wakeword spelling with nothing to anchor it, so a cough/sigh/TV burst
# decodes to "Atticus". `_verify_bare_wakeword` gates opening the follow-up
# window on one. The loudness gate rejects a bare wakeword that sits at or below
# the background-speech baseline by this margin (dBFS) — a genuine wakeword is
# the user, closer/louder than ambient media. 0.0 = must be at least as loud as
# the baseline; raise it to demand a clearer margin over background.
BARE_WAKEWORD_MIN_OVER_BASELINE_DB = 0.0

# User-facing estimates for the reference 16GB GPU. They are intentionally
# broad: disk speed, CUDA cache state, and model choice materially affect load.
_MODEL_LOAD_ESTIMATES = {
    (ASR, "qwen"): "usually 10-20 seconds",
    (TTS, "qwen"): "usually 30-60 seconds",
    (LLM, "llama"): "usually 10-25 seconds",
    (ASR, "qwen-gguf"): "usually 5-15 seconds",
    (TTS, "qwen-gguf"): "usually 5-15 seconds",
    (TTS, "pocket-tts-gguf"): "usually 5-15 seconds",
    (TTS, "pocket-tts-pytorch"): "usually 5-15 seconds",
    (TTS, "audio8"): "usually 10-25 seconds",
    (TTS, "audio8-small"): "usually 10-25 seconds",
}


def _whisper_gain(value) -> float:
    """Normalise the configured PCM gain for explicit quiet delivery."""
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        logger.warning("Invalid whisper_gain %r; using 0.30", value)
        return 0.30


class Assistant:
    """Owns the audio capture and runs the wakeword → intent → TTS loop."""

    def __init__(
        self,
        wakeword: str,
        wakeword_pattern: Optional[str] = None,
        voice_clone: Optional[str] = None,
        tts_speed: Optional[float] = None,
        tts_language: Optional[str] = None,
        whisper_gain: float = 0.30,
        personality: str = "balanced",
        personality_custom: str = "",
        barge_in: str = "off",
        conversation_mode_default: bool = False,
        max_voice_satellites: int = DEFAULT_MAX_VOICE_SATELLITES,
        barge_in_threshold_dbfs: Optional[float] = None,
        follow_up_time: str = "0s",
        asr_language: Optional[str] = None,
        asr_context_hint: bool = True,
        asr_context_terms: list = None,
        use_vad: bool = True,
        vad_threshold: Optional[float] = None,
        vad_endpoint_silence_ms: Optional[int] = None,
        vad_min_speech_ms: Optional[int] = None,
        vad_soft_endpoint_silence_ms: Optional[int] = None,
        save_wakeword_wavs: bool = False,
        persistent_logging_enabled: bool = False,
        models: Optional[dict] = None,
        thinking: Optional[dict] = None,
        lifecycle=None,
    ):
        """
        Initialize the assistant.

        Args:
            wakeword: Activation phrase to listen for
            wakeword_pattern: Optional explicit regex (compiled case-insensitive)
                that overrides the auto-built tolerant matcher. Lets the config
                express phonetic swaps the auto-builder can't — e.g. f↔t for
                "hey fulloch" / "hey tulloch". An invalid pattern logs a warning
                and falls back to the auto-built pattern for `wakeword`.
            voice_clone: Name of a `data/voices/<name>.{wav,txt}` reference
                pair used to clone the speaking voice. The Base Qwen3-TTS
                model conditions every generation on this clone, so the
                speaker stays consistent across turns.
            whisper_gain: PCM amplitude used for explicit whisper/quiet requests,
                from 0.0 (silent) to 1.0 (normal volume).
            barge_in: "off" (half-duplex) or "wakeword" (interrupt with wakeword)
            conversation_mode_default: Let the first connected satellite enter
                exclusive Conversation mode automatically, disconnecting other
                voice satellites until it is disabled.
            max_voice_satellites: Maximum concurrent voice clients. Each one
                owns stateful VAD and optional wake-word models.
            barge_in_threshold_dbfs: Silence floor while TTS plays, in dBFS
                (the unit transcription volume is logged in). An interrupting
                voice must exceed it to be captured — lower = easier to barge
                in. None uses the built-in default (BARGE_IN_THRESHOLD_DBFS,
                -48 dBFS). Useful on a speakerphone that ducks its mic during
                playback (so interrupts arrive quiet); raise it if the assistant
                self-interrupts.
            follow_up_time: "0s" or "<N>s" — window after TTS ends during
                which a wakeword-free utterance counts as a follow-up turn.
        """
        self.wakeword = wakeword.lower()
        self.max_voice_satellites = max(1, int(max_voice_satellites))
        # Spoken name for self-introduction: the bare wakeword with any
        # leading greeting token stripped ("hey jarvis" -> "Jarvis"), so
        # the greeting introduces it by what the user actually calls it.
        _name_tokens = self.wakeword.split()
        while len(_name_tokens) > 1 and _name_tokens[0] in _WAKE_GREETINGS:
            _name_tokens.pop(0)
        self.wakeword_name = " ".join(_name_tokens).title() or "Fulloch"
        # An explicit regex in config wins over the auto-built matcher — lets
        # you express phonetic swaps the builder can't (f↔t, u↔a). A bad
        # pattern from a hand-edited config degrades to the auto-builder rather
        # than crashing startup.
        pattern = wakeword_pattern or _build_wakeword_pattern(self.wakeword)
        try:
            self._wakeword_re = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            logger.warning(
                f"Invalid wakeword_pattern {pattern!r} ({e}); "
                f"falling back to auto-built pattern for {self.wakeword!r}"
            )
            pattern = _build_wakeword_pattern(self.wakeword)
            self._wakeword_re = re.compile(pattern, re.IGNORECASE)
        # Barge-in matcher: same pattern, but with the greeting prefix made
        # optional so a mid-speech "Atticus, stop" interrupts. Idle detection
        # keeps the strict `_wakeword_re`.
        self._barge_re = re.compile(
            _build_barge_pattern(self.wakeword, pattern),
            re.IGNORECASE,
        )
        self.voice_clone = voice_clone
        self.tts_speed = tts_speed
        self.whisper_gain = _whisper_gain(whisper_gain)
        self.personality = personality
        self.personality_custom = personality_custom
        self.asr_language = asr_language
        self._hassil_fastpath = None
        self._hassil_intents_dir = "./data/intents"
        self.asr_context_hint = asr_context_hint
        self.asr_context_terms = asr_context_terms or []
        # Flat pool of every token that appears in any `asr_context_terms`
        # entry (multi-word terms split into their words). A wakeword command
        # built *only* from these tokens is almost certainly the ASR decoder
        # echoing its bias prompt from non-speech — see `_is_context_echo`.
        self._asr_context_tokens = frozenset(
            tok
            for term in self.asr_context_terms
            for tok in re.sub(r"[^\w\s]", "", term.lower()).split()
        )
        # Leading scaffolding of the `asr_context_hint` prompt (e.g. "technical
        # terms"); set when the context is built in `_load_models`. The decoder
        # echoes it verbatim off non-speech, so the transcriber drops any result
        # containing it. Empty when the hint is off.
        self._context_prompt_marker = ""
        self.persistent_logging_enabled = bool(persistent_logging_enabled)
        # Built in `_load_models()` once the TTS model is in memory.
        self.voice_clone_prompt = None
        self.audio_capture = AudioCapture(
            barge_in_threshold_dbfs=barge_in_threshold_dbfs,
            use_vad=use_vad,
            vad_threshold=vad_threshold,
            vad_endpoint_silence_ms=vad_endpoint_silence_ms,
            vad_min_speech_ms=vad_min_speech_ms,
            vad_soft_endpoint_silence_ms=vad_soft_endpoint_silence_ms,
            save_wakeword_wavs=save_wakeword_wavs,
        )
        self.audio_capture.set_wakeword_detected_callback(self._on_wakeword_model_match)
        self.audio_capture.set_asr_work_dropped_callback(self._on_asr_work_dropped)
        # Mic stays muted through model load and the opening greeting;
        # `_warm_and_announce`'s `finally` flips it on once warmup ends. This
        # is the genuinely global HA-switch-facing flag (see
        # AudioCapture.mic_globally_enabled's docstring) — every satellite's
        # recorder also gates on its own SatelliteSession.transcribing, which
        # is what the half-duplex self-mute uses.
        self.audio_capture.mic_globally_enabled = False
        self.tts_session = TtsSession()

        if barge_in not in ("off", "wakeword"):
            logger.warning(f"Invalid barge_in: {barge_in!r}; defaulting to 'off'")
            barge_in = "off"
        self.barge_in = barge_in
        self.conversation_mode_default = bool(conversation_mode_default)
        self.follow_up_seconds = parse_barge_time(follow_up_time)
        # Written by the ASR stream generator with the speech-onset time of
        # the buffer currently being transcribed. The follow-up window
        # measures against this (when the user started talking) rather than
        # when the transcription lands, so a long reply isn't penalised.
        self._asr_onset: dict = {"t": 0.0}
        # Written by the ASR stream generator with the dBFS loudness of the
        # buffer currently being transcribed (voiced-window RMS where VAD is
        # active). Logged alongside each transcription and fed into the
        # background-noise baseline; nothing acts on it yet.
        self._asr_loudness: dict = {"db": None}
        # Written by the ASR stream generator: True when the buffer currently
        # being transcribed is a *provisional* soft-endpoint snapshot of an
        # unfinished utterance (the speculative early-commit path). Such a
        # result may only commit a turn at the dispatch gate — never trigger the
        # follow-up/stand-down/baseline side effects — and is ignored mid-turn.
        self._asr_provisional: dict = {"flag": False}
        self._asr_guarded_pause: dict = {"flag": False}
        # Optional recorder identity shared by snapshots and live rolling ASR.
        self._asr_capture_id: dict = {"value": None}
        # Written by the ASR stream generator: the raw audio buffer currently
        # being transcribed, kept so a bare wakeword can be re-transcribed
        # without the context bias to confirm it isn't a bias-prompt echo (see
        # `_verify_bare_wakeword`).
        self._asr_audio: dict = {"buf": None}

        # Dashboard text keeps the legacy history list; connected satellites
        # have independent histories to prevent cross-thread task/report drift.
        # Foreground turns and terminal background callbacks mutate them under
        # `_turn_lock`; history policy helpers never acquire that lock themselves.
        # Each entry: {"role": "user"|"assistant"|"tool", "content": str,
        #              "name": <intent>?}  (assistant content is raw agent
        # JSON; tool content is the tool's return string).
        self._history: list = []
        self._satellite_histories: dict[str, list] = {}
        # Household mode keeps one bucket per profile (plus a guest bucket)
        # so two people's dashboard text, satellite voice context, Laya
        # follow-ups and restore markers never share a list. Empty while
        # household mode is off, leaving single-user behaviour untouched.
        self._owner_histories: dict[str, list] = {}
        self._owner_satellite_histories: dict[str, dict[str, list]] = {}
        self._owner_restored_voice_context: dict[str, dict] = {}
        self._backend_status_events: dict[str, dict] = {}
        self._idle_summary_queue = IdleSummaryQueue()
        self.idle_summaries_enabled = os.getenv("FULLOCH_IDLE_SUMMARIES", "").casefold() in {"1", "true", "yes"}
        # In-turn history compression (smartness plan item 7) defaults to on:
        # when trimming would silently drop conversation prose, one
        # summarising pass replaces the block, and every failure — disabled
        # model, bad payload, exception — falls back to plain shedding. Opt
        # out with FULLOCH_HISTORY_COMPRESSION=0. The idle-summary queue
        # above keeps its own opt-in flag; the two are independent.
        self.history_compression_enabled = (
            os.getenv("FULLOCH_HISTORY_COMPRESSION", "1").casefold()
            not in {"0", "false", "no", "off"}
        )
        # Laya is not a conversational model. Keep only the last confirmed
        # operation as bounded context for a pronoun follow-up after a regex miss.
        # Keyed by household bucket ("" = guest/shared); `_laya_context` is a
        # property that resolves it against the bound identity.
        self._laya_contexts: dict[str, Optional[dict]] = {"": None}
        # Completed background reports stay outside compacted history as durable
        # references. Follow-up answers re-read the saved report rather than
        # asking the conversational model to reconstruct its findings.
        self._completed_thinking_reports: dict[str, dict[str, object]] = {}
        self._private_report_entries: dict[tuple[str, str], dict[str, object]] = {}

        # Reminder poll deduplication — keyed on (summary, YYYY-MM-DD).
        # Value is the monotonic time after which the entry expires (2 hours),
        # so the same reminder can re-fire on a different day or after a restart.
        self._spoken_reminders: dict[tuple[str, str], float] = {}

        # Backend selection. `models` is the parsed `models:` config block
        # (or None — defaults to the Qwen stack). Resolved once through the
        # registry so `_load_models` and the no-LLM gate share one source of
        # truth. `llm_enabled` is False for non-generative CPU backends. Laya
        # adds bounded command classification after regex misses but never
        # invokes the conversational SLM.
        self._models_raw = models or {}
        self.verify_asr_wakeword = True
        thinking = thinking or {}
        self.thinking_enabled = True
        try:
            requested_slots = int(thinking.get("server_slots", 1))
        except (TypeError, ValueError):
            requested_slots = 1
        self.thinking_server_slots = min(max(requested_slots, 1), 2)
        if self.thinking_server_slots != requested_slots:
            logger.warning(
                "Invalid thinking.server_slots %r; using %d",
                requested_slots,
                self.thinking_server_slots,
            )
        self._models = resolve_models(models, tts_language)
        self.llm_enabled = self._models[LLM]["backend"] not in {"none", "laya"}
        self.laya_enabled = self._models[LLM]["backend"] == "laya"
        self.model_cascade = None
        # Keep the configured primary stable for live endpoint/key changes.
        self.llm_backend = self._models[LLM]["backend"]
        # Remote-LLM reachability, for the dashboard's "Parloch unreachable" banner.
        # Only meaningful when llm_backend == "openai". None = not yet probed;
        # True/False = last known reachability. Set by a startup probe and updated
        # on every turn (a RemoteUnreachable catch flips it False, a successful
        # remote generation flips it True). Cascades track their own probe state.
        self._llm_remote_ok: bool | None = None
        self._llm_remote_error: str = ""
        self._llm_remote_retry_at = 0.0
        self._llm_remote_lock = threading.Lock()
        # Optional startup-lifecycle handle (server.lifecycle.Lifecycle). When
        # present, `_load_models` advances it LOADING -> READY so the dashboard
        # can show a loading screen and hand off to the assistant when the
        # greeting fires. None in tests / non-server use.
        self.lifecycle = lifecycle
        logger.info(
            "Backends: asr=%s tts=%s llm=%s",
            self._models["asr"]["backend"],
            self._models["tts"]["backend"],
            self._models[LLM]["backend"],
        )

        # Models loaded lazily in transcriber thread
        self.asr_pipe = None
        self.asr_stream_generator = None
        self._live_asr_event_thread = None
        self.slm_model = None
        self.grammar = None
        self.laya_router = None
        self.greeting_prompt = None
        self.web_summary_prompt = None
        # Pre-rendered fallback clips, populated in `_warm_and_announce`.
        self.no_ai_cache: list = []
        self.llm_error_cache: list = []
        self.tool_unavailable_cache: list = []
        self.conversation_listening_cache: list = []
        self.greeting_text = ""
        # Kept outside conversation history solely for an immediate, explicit
        # "tell me more about that" response to the startup greeting.
        self._startup_greeting_response: str | None = None

        # Serializes SLM access. Voice turns run on the transcriber or barge-in
        # worker; text turns from the dashboard run on the FastAPI thread —
        # the local model server and history are shared, so all `_handle_wakeword`
        # callers acquire this. Voice barge-in cancels mid-stream so the lock releases
        # quickly even while a text turn waits behind it.
        self._turn_lock = threading.Lock()
        self._proactive_start_lock = threading.Lock()
        # Exclusive ownership of "whose turn is it" across every satellite
        # and the dashboard's "dashboard-text" pseudo-satellite — spans the
        # whole turn (dispatch decision through TTS), not just the SLM call
        # `_turn_lock` guards. Closes the text/voice turn race Phase 2 left
        # open: two sources could each run a turn concurrently (serialised
        # only at the SLM call), each safely bookkept on its own
        # SatelliteSession, but still interleaving _history writes.
        self._turn_arbiter = TurnArbiter()

        # Dashboard / external observers subscribe here to receive every
        # finalised user/assistant exchange. Listeners must be cheap (they
        # run on the calling thread) and exceptions are swallowed.
        self._turn_listeners: list = []
        self._turn_listeners_lock = threading.Lock()

        # Satellite (browser WebSocket, and from Phase 5 onward /ws/satellite-v2)
        # sessions, keyed by satellite_id. Each connect mints a SatelliteSession
        # (core/satellite.py) holding that connection's own chunk_q/tts_sink and
        # turn/echo/follow-up/noise-baseline state, so two satellites connected
        # at once don't clobber each other's queues *or* each other's turns —
        # a barge-in / follow-up / self-echo decision for satellite B is judged
        # purely against B's own history, never A's.
        self.satellites: dict[str, SatelliteSession] = {}
        # Conversation mode is intentionally exclusive. Full-duplex audio from
        # more than one room would make turn attribution and echo control unsafe.
        self._conversation_lock = threading.Lock()
        self._conversation_owner_id: Optional[str] = None
        self._conversation_owner_token: str | None = None
        self._conversation_browser_tab: str | None = None
        self._learning_owner_id: str | None = None
        self._learning_phrases: tuple[str, ...] = ()
        self._learning_browser_tab: str | None = None
        # Dashboard text turns (`handle_text_turn`) aren't a satellite at all,
        # but need the same per-turn state (active_session, last_turn_end for
        # the history-timeout check, etc.) as a real one — a reserved,
        # never-disconnected pseudo-session gets that for free instead of a
        # parallel set of bare `self._text_*` fields. `chunk_q=None` since it
        # never receives audio; `tts_sink=None` since text turns never speak.
        self.satellites["dashboard-text"] = SatelliteSession(id="dashboard-text", chunk_q=None)
        # Per-thread scratch space for whichever turn is running on *this*
        # thread — `.sink` / `.tts_active_event`, resolved fresh at the top of
        # `_run_half_duplex`/`_run_turn` from the turn's own satellite session
        # and read by the `play_chunks`/`speak_stream` wrapper methods below.
        # A plain instance attribute would be wrong here: in barge-in mode two
        # satellites' turns can genuinely run concurrently (each on its own
        # `_turn_thread`, serialised only at the SLM call via `_turn_lock`),
        # so a shared field would let one satellite's sink leak into the
        # other's `play_chunks` call. threading.local() gives each turn's
        # thread its own slot for free.
        self._turn_local = threading.local()
        # Written by the ASR stream generator with the id of the satellite
        # that recorded the buffer currently being transcribed — mirrors
        # `_asr_onset`/`_asr_loudness`/`_asr_provisional` above. Lets the
        # transcriber loop route a turn's reply back to the satellite that
        # actually spoke, even though `_run_transcriber_loop` still drains one
        # shared `audio_queue` fed by every connected satellite's recorder.
        self._asr_satellite_id: dict = {"id": None}
        # Written by the ASR stream generator (A2): seconds the buffer
        # currently being transcribed sat queued between the recorder
        # detecting its endpoint and ASR dequeuing it. None when the
        # recorder didn't tag an endpoint time (old-style queue item).
        # Snapshotted into a turn's `TurnStats.endpoint_wait_seconds`
        # alongside `stt_seconds` at dispatch.
        self._asr_endpoint_wait: dict = {"s": None}
        # True only for the one early, speech-onset ASR probe per utterance.
        # It can confirm a wakeword to the satellite, never dispatch a command.
        self._asr_wake_probe: dict = {"flag": False}
        self._asr_kws_candidate: dict = {"flag": False}
        # Path of the complete candidate utterance, attached to the queued audio
        # so recorder cleanup cannot lose it before ASR verifies the wakeword.
        self._asr_kws_wav_path: dict = {"path": None}
        self._asr_wake_generation: dict = {"value": None}
        self._asr_kws_early_verification: dict = {"flag": False}
        self._asr_kws_capture_id: dict = {"value": None}
        self._asr_candidate_expiration: dict = {"value": None}
        self.wakeword_metrics = {"accepted": 0, "rejected": 0, "status": "asr"}
        # A2: the last completed turn's stats payload (`TurnStats.to_payload()`),
        # for `GET /status` to expose without the caller needing to scrape SSE
        # history. None until the first turn finishes.
        self._last_turn_stats: Optional[dict] = None

        # Obsidian plugin state — set by the dashboard when the plugin connects.
        # vault_current_file: metadata about the note currently open in Obsidian.
        self._vault_current_file: Optional[dict] = None

        # Set once `_load_models()` finishes — text turns from the dashboard
        # wait on this before calling into the pipeline.
        self.models_ready = threading.Event()
        self.thinking_jobs = BackgroundJobManager(
            self._run_background_thinking_job,
            self._on_thinking_job_status,
            self._background_job_admitted,
            task_ledger_path=thinking.get("task_ledger_path", "data/research-tasks.json"),
            checkpoint_engine=deep_think.CHECKPOINT_ENGINE,
            save_result=thinking_reports.save_report,
        )

    @staticmethod
    def _llm_stat_label(llm_cfg: dict) -> str:
        """A concise LLM label for the dashboard stats panel."""
        backend = llm_cfg["backend"]
        if backend == "none":
            return "none (regex-only)"
        if backend == "laya":
            return "Laya (semantic commands)"
        if backend == "openai":
            return f"OpenAI: {llm_cfg.get('model') or '?'}"
        # Local llama.cpp — show the gguf filename without the extension.
        import os

        name = os.path.basename(str(llm_cfg.get("model") or ""))
        return name[:-5] if name.endswith(".gguf") else (name or llm_cfg["spec"].display_name)

    def _diagnose_failure(self, exc, spec=None) -> tuple:
        """Return ``(fatal, message)`` for a model load/runtime failure.

        Turns an opaque backend exception into a plain-language line for the
        setup screen's red alert, so the user can pick a working configuration
        without trawling debug logs. ``fatal`` is True for GPU / out-of-memory
        class failures — the model or CUDA context is poisoned and every later
        turn would fail too, which is the signal to bounce back to setup.

        The common failure on this hardware is simply too large a model for the
        card, so when VRAM is readable we name the free / required amounts.
        """
        # Markers of an unrecoverable GPU failure. llama.cpp reports an OOM at
        # context creation as the opaque "Failed to create llama_context";
        # torch / CUDA say "out of memory" or raise a CUDA error.
        markers = (
            "out of memory",
            "failed to create llama_context",
            "cudamalloc",
            "cuda error",
            "cublas",
            "cudnn",
            "device-side assert",
            "illegal memory access",
            "memory fault",
            "mmu fault",
            "xid",
            "ggml_cuda",
        )
        name = getattr(spec, "display_name", None) or "the model"
        msg = (str(exc) or exc.__class__.__name__).strip()
        low = msg.lower()

        # A missing or incomplete model file — download was interrupted or the
        # model directory is only partially populated. Allow re-download by
        # clearing the offline flag before bouncing back to the wizard.
        is_missing = (
            exc.__class__.__name__ == "LocalEntryNotFoundError"
            or "localentrynotfounderror" in low
            or ("hf_hub_offline" in low and "set" in low)
            or (isinstance(exc, (FileNotFoundError, OSError)) and "No such file" in msg)
        )
        if is_missing:
            import os as _os

            _os.environ["HF_HUB_OFFLINE"] = "0"
            return True, (
                f"{name} model file is missing or incomplete — the download may have been "
                "interrupted. Click 'Re-run setup wizard' to re-download."
            )
        fatal = any(m in low for m in markers)
        looks_oom = any(m in low for m in ("out of memory", "llama_context", "cudamalloc"))

        vram = ""
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                free_gb, total_gb = free / 1e9, total / 1e9
                need = getattr(spec, "vram_gb", 0) or 0
                vram = f" ({free_gb:.1f} GB of {total_gb:.1f} GB GPU memory free"
                if need:
                    vram += f"; {name} needs about {need:.0f} GB"
                    if free_gb + 0.3 < need:  # short of the model's own estimate
                        fatal = looks_oom = True
                vram += ")."
        except Exception:  # noqa: BLE001 — diagnostics must never raise
            pass

        if looks_oom:
            return True, (
                f"Out of GPU memory — the current setup is too large for your "
                f"hardware.{vram} Choose a lighter tier or a smaller model below."
            )
        if fatal:
            if any(m in low for m in ("illegal memory access", "memory fault", "mmu fault", "xid")):
                return True, (
                    f"{name} triggered a GPU memory fault. This is not a normal out-of-memory error; "
                    "disable MTP and Flash Attention, then retry. "
                    "For an NVIDIA Xid, inspect the kernel log on the system that owns the GPU. "
                    f"Server details: {msg}{vram}"
                )
            return True, (
                f"{name} hit an unrecoverable GPU error and stopped: {msg}.{vram} "
                f"Try a lighter configuration below."
            )
        return False, f"{name} error: {msg}"

    def _enter_error_state(self, detail: str) -> None:
        """Flip the app to the ERROR lifecycle phase with a user-facing detail.

        The web UI polls ``/status``; on ERROR the dashboard redirects to the
        setup screen, which shows ``detail`` in a red alert and drops into the
        wizard so the user can choose a working configuration. Safe no-op when
        there's no lifecycle (tests / headless runs).
        """
        if self.lifecycle is not None:
            self.lifecycle.set("ERROR", detail)

    def _note_runtime_error(self, exc) -> None:
        """Escalate a fatal mid-turn crash to the ERROR state.

        Per-turn errors are otherwise just logged so one bad turn can't take the
        assistant down. But a GPU / out-of-memory class failure poisons the
        model for every following turn, so we bounce the user back to setup with
        an explanation instead of failing silently turn after turn.
        """
        fatal, detail = self._diagnose_failure(exc)
        if fatal:
            logger.error("Fatal runtime error — switching to setup: %s", detail)
            self._enter_error_state(detail)

    def _load_models(self):
        """Load the configured ASR, TTS and (optionally) LLM backends.

        Backends are resolved through `core.backends`: each domain's module is
        imported from the registry and its load + helper functions are pulled
        from it, so swapping `models.<domain>.backend` swaps the implementation
        with no orchestrator change. `llm.backend: none` skips the SLM entirely.
        """
        if self.lifecycle is not None:
            self.lifecycle.set("LOADING", "loading models")

        # Backend currently being loaded — read by `_diagnose_failure` so a load
        # crash names the culprit (and its VRAM estimate) on the setup alert.
        self._loading_backend = None

        asr_cfg = self._models[ASR]
        tts_cfg = self._models[TTS]
        llm_cfg = self._models[LLM]

        # Make the dashboard stats panel show the backends actually in use.
        set_model_labels(
            stt=asr_cfg["spec"].display_name,
            tts=tts_cfg["spec"].display_name,
            llm=self._llm_stat_label(llm_cfg),
        )

        # --- ASR -----------------------------------------------------------
        self._loading_backend = asr_cfg["spec"]
        self._set_loading_detail(ASR, asr_cfg)
        asr_mod = get_module(ASR, asr_cfg["backend"])
        logger.info(f"Using {asr_cfg['spec'].display_name}")
        self.asr_pipe = get_loader(ASR, asr_cfg["backend"])(
            model_name=asr_cfg["model"],
            language=self.asr_language,
            **asr_cfg["opts"],
        )
        live_worker = getattr(self.asr_pipe, "live_worker", None)
        if live_worker is not None:
            self.audio_capture.set_live_asr_backend(live_worker)
            self._live_asr_event_thread = threading.Thread(
                target=self._route_live_asr_events,
                args=(live_worker,),
                name="live-asr-events",
                daemon=True,
            )
            self._live_asr_event_thread.start()
        if not getattr(self.asr_pipe, "supports_context_hint", True):
            # No decoder prompt means no context echoes to filter, including
            # commands made up entirely of configured terms.
            self.asr_context_hint = False
            self._asr_context_tokens = frozenset()
        if self.asr_context_hint:
            _MAX_CONTEXT_TERMS = 10
            extras = [t for t in self.asr_context_terms if t]
            if len(extras) > _MAX_CONTEXT_TERMS:
                logger.warning(
                    f"asr_context_terms has {len(extras)} entries; only the first "
                    f"{_MAX_CONTEXT_TERMS} will be used (more dilutes the bias)"
                )
                extras = extras[:_MAX_CONTEXT_TERMS]
            terms = [self.wakeword] + extras
            if hasattr(self.asr_pipe, "set_context_phrases"):
                # NeMo TDT models use decoder-time phrase boosting, not Qwen's
                # prompt text. Require an explicit extra term so the default
                # wakeword-only configuration retains the model's native decode.
                if extras:
                    # The full phrase helps a clean decode, while the final
                    # wakeword token recovers phonetic greeting variants such
                    # as "Hi, Atticus" without needing a regex-like prompt.
                    tokens = self.wakeword.split()
                    wakeword_terms = [self.wakeword, tokens[-1]] if len(tokens) > 1 else [self.wakeword]
                    nemo_terms = [*wakeword_terms, *extras]
                    self.asr_pipe.set_context_phrases(nemo_terms)
                    logger.info("NeMo ASR context phrase boosting enabled: %r", nemo_terms)
            else:
                self.asr_pipe.context = "Technical terms: " + ", ".join(terms)
                logger.info(f"ASR context hint enabled: {self.asr_pipe.context!r}")
                # The decoder sometimes regurgitates the prompt scaffolding verbatim
                # off non-speech ("Technical terms: atticus, <garbage>") — that
                # carries the wakeword plus a non-term tail, so neither
                # _is_context_echo nor the bare-wakeword guard catches it. The leading
                # marker (everything before the first colon) is an unambiguous tell a
                # user never utters; the transcriber drops any result containing it.
                self._context_prompt_marker = self.asr_pipe.context.split(":", 1)[0].strip().lower()
        # KWS candidates still need the decoder's proper-name and domain-term
        # bias. The classifier is the acoustic gate; ASR verifies its text.
        self._asr_verification_context = (
            "Technical terms: " + ", ".join(terms) if self.asr_context_hint else ""
        )
        wake_cfg = (self._models_raw or {}).get("wakeword", {})
        from .wakeword_policy import verify_asr_wakeword

        self.verify_asr_wakeword = verify_asr_wakeword(asr_cfg["backend"], wake_cfg)
        self.audio_capture.wake_candidates.verify_asr_wakeword = self.verify_asr_wakeword
        if wake_cfg.get("backend", "asr") == "openwakeword":
            wakeword_settings = {
                key: wake_cfg[key]
                for key in ("model", "threshold", "smoothing_frames", "cooldown_ms", "verify_asr")
                if key in wake_cfg
            }
            self.wakeword_metrics["settings"] = wakeword_settings
            try:
                from .wakeword_openwakeword import OpenWakeWordBackend

                backend = OpenWakeWordBackend(
                    wake_cfg.get("model", ""),
                    wake_cfg.get("threshold", 0.7),
                    wake_cfg.get("smoothing_frames", 3),
                    wake_cfg.get("cooldown_ms", 1500),
                )
                backend.self_test()
                self.audio_capture.set_wakeword_backend(backend)
                self.wakeword_metrics["status"] = "openwakeword"
                logger.info("openWakeWord idle gate enabled: %s", wakeword_settings)
            except Exception as exc:  # A gate must never make voice control unavailable.
                # If acoustic initialization failed, restore transcript gating;
                # the fallback must not treat arbitrary speech as activation.
                self.verify_asr_wakeword = True
                self.audio_capture.wake_candidates.verify_asr_wakeword = True
                self.wakeword_metrics["status"] = f"asr fallback: {exc}"
                logger.warning(
                    "openWakeWord unavailable; using ASR-only wakeword detection: %s", exc
                )
        self.asr_stream_generator = asr_mod.stream_generator
        # Pay the ONNX cold-start (ORT kernel/arena init) now, not on the user's
        # first command. No-op on backends that don't implement it (e.g. GPU Qwen).
        if hasattr(self.asr_pipe, "warmup"):
            self.asr_pipe.warmup()

        # --- TTS -----------------------------------------------------------
        self._loading_backend = tts_cfg["spec"]
        self._set_loading_detail(TTS, tts_cfg)
        tts_mod = get_module(TTS, tts_cfg["backend"])
        # Kept for the settings-console hot-apply (set_voice/set_speed live).
        # The backend gates which of those can apply without a restart: Kokoro
        # swaps voice/speed instantly; Qwen's clone needs a warmup + phrase-cache
        # re-render, so it stays restart-only (see apply_hot_config).
        self._tts_module = tts_mod
        self._tts_backend = tts_cfg["backend"]
        logger.info(f"Using {tts_cfg['spec'].display_name} with voice clone: {self.voice_clone}")
        tts_mod.load_tts(model_id=tts_cfg["model"], **tts_cfg["opts"])
        if self.tts_speed is not None and hasattr(tts_mod, "set_speed"):
            tts_mod.set_speed(self.tts_speed)
        self.voice_clone_prompt = tts_mod.set_voice(self.voice_clone)
        tts_mod.warmup_model(self.voice_clone_prompt)

        # play_chunks/speak_stream are real bound methods (defined below),
        # not raw rebindings of the tts module's functions — they resolve
        # `self._turn_local` (this thread's sink/tts_active_event slot)
        # explicitly on every call so callers (agent_loop.py, the stall/ack
        # helpers below) need no changes: they keep calling
        # `self.play_chunks(...)` / `self.speak_stream(...)` exactly as before.
        self.synthesize = tts_mod.synthesize
        self.web_search_stall_cache: list = []
        self.note_write_stall_cache: list = []
        self.music_search_stall_cache: list = []
        self.pre_thinking_stall_cache: list = []
        self.thinking_stall_cache: list = []
        self.ack_cache: list = []
        self.barge_ack_cache: list = []
        self.busy_cache: list = []
        self.replan_stall_cache: list = []

        # --- LLM -----------------------------------------------------------
        self._load_language_models(llm_cfg)
        if self.llm_enabled:
            self.greeting_prompt = get_greeting_system_prompt(
                self.wakeword_name, self._personality_for_prompt()
            )
            self.web_summary_prompt = get_web_summary_system_prompt()

        # Start checks before warmup; readiness never waits for a remote probe.
        self.model_cascade.start()
        self.models_ready.set()
        if self.lifecycle is not None:
            self.lifecycle.set("LOADING", "warming up prompts (usually 10-20 seconds)")
        self._warm_and_announce()
        # The opening greeting has played — the assistant is live. Flip the
        # lifecycle so the dashboard hands off from the loading screen.
        if self.lifecycle is not None:
            self.lifecycle.set("READY")
        self._start_reminder_poll()
        self._start_proactive_engine()
        self._start_announcements()
        try:
            from tools.time_tools import set_speak_callback

            set_speak_callback(self.speak_proactive)
        except ImportError:
            pass

    def _load_language_models(self, primary: dict) -> None:
        from urllib.parse import urlsplit

        configs = primary.get("priority", [primary, *primary.get("fallbacks", {}).values()])
        enabled = sum(cfg.get("enabled", True) for cfg in configs)
        tiers = []
        for cfg in configs:
            backend = cfg["backend"]
            if backend == "none":
                continue
            kind = {"openai": "api", "laya": "laya"}.get(backend, "local")
            if kind == "api":
                name = cfg.get("name") or urlsplit(cfg["opts"].get("base_url", "")).hostname or "OpenAI"
            else:
                name = cfg.get("name") or ("Laya" if kind == "laya" else self._llm_stat_label(cfg))
            tier = Tier(cfg.get("id", f"legacy-{kind}"), kind, name, enabled=cfg.get("enabled", True),
                        interval=cfg.get("health_interval", REMOTE_LLM_RETRY_COOLDOWN_S),
                        capability=cfg.get("capability", "compact"))
            tiers.append(tier)
            if not tier.enabled:
                continue
            self._loading_backend = cfg["spec"]
            self._set_loading_detail(LLM, cfg)
            logger.info("Using %s", self._loading_display_name(cfg))
            try:
                if backend == "laya":
                    from .laya import load_laya

                    self.laya_router = load_laya(model_path=cfg["model"], **cfg["opts"])
                    self.laya_enabled = True
                    tier.client = self.laya_router
                elif backend == "openai":
                    from .llm_openai import (
                        CAPABLE_DEFAULT_GENERATION_TIMEOUT,
                        CAPABLE_DEFAULT_READ_TIMEOUT,
                        DEFAULT_GENERATION_TIMEOUT,
                        DEFAULT_READ_TIMEOUT,
                        load_openai,
                    )

                    grammar, remote = load_openai(model=cfg["model"], endpoint_id=cfg.get("id"), **cfg["opts"])
                    if cfg.get("n_context"):
                        remote.context_tokens = int(cfg["n_context"])
                    else:
                        # No pinned window: ask the server itself before
                        # assuming. A 12288 default under-served a
                        # 262144-token remote tier by more than 20x (the
                        # docker-vm context-loss incident).
                        probe = getattr(remote, "probe_context_tokens", None)
                        detected = probe() if callable(probe) else None
                        if isinstance(detected, int) and detected > 0:
                            capped = min(detected, MAX_AUTO_DETECTED_CONTEXT_TOKENS)
                            remote.context_tokens = capped
                            if capped < detected:
                                logger.info(
                                    "Tier %s: server reports a %d-token context window; "
                                    "capping the auto-detected window at %d tokens "
                                    "(pin n_context to override)",
                                    cfg.get("id"), detected, capped,
                                )
                            else:
                                logger.info(
                                    "Tier %s: auto-detected context window of %d tokens from the server",
                                    cfg.get("id"), capped,
                                )
                        else:
                            remote.context_tokens = 12288
                            logger.warning(
                                "Tier %s: context window unknown; assuming 12288 tokens "
                                "(set n_context to pin it)", cfg.get("id"),
                            )
                    if tier.capability == "capable":
                        # A capable tier fronts a larger model that thinks
                        # longer than the compact defaults assume. Config-pinned
                        # timeouts always win; the wider defaults replace the
                        # 9B-sized ones only when nothing was set.
                        if "read_timeout" not in cfg["opts"] and remote._read_timeout == DEFAULT_READ_TIMEOUT:
                            remote._read_timeout = CAPABLE_DEFAULT_READ_TIMEOUT
                        if ("generation_timeout" not in cfg["opts"]
                                and remote._generation_timeout == DEFAULT_GENERATION_TIMEOUT):
                            remote._generation_timeout = CAPABLE_DEFAULT_GENERATION_TIMEOUT
                    tier.client = remote
                else:
                    opts = dict(cfg["opts"])
                    if cfg["n_context"]:
                        opts["n_ctx"] = cfg["n_context"]
                    grammar, local = load_slm(
                        model_path=cfg["model"], server_slots=self.thinking_server_slots,
                        persistent_logging_enabled=self.persistent_logging_enabled, **opts,
                    )
                    local._fulloch_on_memory_emergency = self.thinking_jobs.cancel_for_memory_pressure
                    tier.client = local
                    tier.ok = True
                # Generation call sites read the declared scaling label from
                # the client in scope; mirror it there (established ad-hoc
                # attribute pattern, see _fulloch_backend_state).
                if tier.client is not None:
                    try:
                        tier.client._fulloch_capability = tier.capability
                    except AttributeError:
                        logger.warning("Client for tier %s does not accept attributes; "
                                       "prompts will use the compact default", tier.id)
                if kind != "laya" and self.slm_model is None:
                    self.grammar, self.slm_model = grammar, tier.client
            except Exception:
                if enabled <= 1:
                    raise
                logger.exception("Cascade tier %s could not load; continuing with remaining tiers", backend)
        self.model_cascade = ModelCascade(tiers)

    @property
    def active_model(self):
        cascade = getattr(self, "model_cascade", None)
        return cascade.active if cascade is not None else getattr(self, "slm_model", None)

    def _research_model(self, *, local_only: bool = False):
        """Serving model for research work: a declared capable tier when ready.

        Foreground turns express the same preference through the cascade's
        `prefer` hint; background reporters pick their client up front.
        `local_only` keeps proactive-origin reports on a local model until
        `proactive.allow_remote_model` opts in (item 5 of the smartness plan).
        Single-tier installs see no change: capable_active is None.
        """
        cascade = getattr(self, "model_cascade", None)
        if cascade is not None and not local_only:
            capable = cascade.capable_active
            if capable is not None:
                return capable
        return self.active_model

    def _set_loading_detail(self, domain: str, cfg: dict) -> None:
        """Expose the current model and a conservative load estimate to the UI."""
        if self.lifecycle is None:
            return
        estimate = _MODEL_LOAD_ESTIMATES.get((domain, cfg["backend"]))
        detail = f"loading {self._loading_display_name(cfg)}"
        if estimate:
            detail += f" ({estimate})"
        self.lifecycle.set("LOADING", detail)

    @staticmethod
    def _loading_display_name(cfg: dict) -> str:
        """Name a configured custom LLM rather than its shared runtime backend."""
        spec = cfg["spec"]
        if cfg.get("model") != spec.default_model and cfg.get("backend") in {"llama", "gemma"}:
            return f"Custom local model ({Path(cfg['model']).name})"
        return spec.display_name

    def _note_llm_remote_status(self, ok: bool, error: str = "") -> None:
        """Record the last-known reachability of the remote LLM endpoint.

        No-op unless the LLM is the remote OpenAI backend. Called from the agent
        loop (failure on a RemoteUnreachable catch, success after a generation)
        and the startup probe, so the dashboard reflects live reachability.
        """
        if self.llm_backend != "openai" or getattr(self, "model_cascade", None) is not None:
            return
        with self._llm_remote_lock:
            self._llm_remote_ok = ok
            self._llm_remote_error = "" if ok else (error or "unreachable")
            if ok:
                self._llm_remote_retry_at = 0.0
            else:
                self._llm_remote_retry_at = time.monotonic() + REMOTE_LLM_RETRY_COOLDOWN_S

    def _remote_llm_retry_blocked(self) -> bool:
        """Whether a recent remote failure is still in its retry cooldown."""
        if self.llm_backend != "openai":
            return False
        with self._llm_remote_lock:
            return self._llm_remote_ok is False and time.monotonic() < self._llm_remote_retry_at

    def _remote_llm_unavailable_fallback(
        self, session: Optional[TtsSession], source: str, satellite_id: Optional[str] = None
    ) -> str:
        """Answer every turn that lands while the LLM endpoint is unreachable.

        An outage must never look like silence: each query that cannot reach
        the model is answered with the "AI server unreachable" phrase, so the
        user knows it was heard and why it could not be fulfilled. (The old
        once-per-episode notice left every later voice turn mute — which read
        as the assistant being broken, not the endpoint being down.) The
        dashboard remains visibly degraded through `_llm_remote_ok`.
        """
        return self._speak_llm_error_fallback(session, source, satellite_id=satellite_id)

    @property
    def remote_llm_unreachable(self) -> bool:
        """Reachability is independent of whether the endpoint is on the LAN."""
        if self.model_cascade is not None:
            return any(t.kind == "api" and t.ok is False for t in self.model_cascade.models)
        return self.llm_backend == "openai" and self._llm_remote_ok is False

    @property
    def endpoint_location(self) -> str | None:
        """Brand only a confirmed, active off-network endpoint as Parloch."""
        if self.model_cascade is not None:
            client = self.model_cascade.active_endpoint
        else:
            client = self.slm_model if self.llm_backend == "openai" and self._llm_remote_ok is True else None
        if client is None:
            return None
        return "lan" if is_local_endpoint(client.base_url) else "external"

    @property
    def supports_image_attachments(self) -> bool:
        if self.model_cascade is not None:
            return any(t.ready and getattr(t.client, "image_input", False) is True for t in self.model_cascade.models)
        return getattr(self.active_model, "image_input", False) is True

    def _personality_for_prompt(self) -> str | None:
        """Return the configured conversational personality."""
        if self.personality == "custom":
            return self.personality_custom.strip() or None
        return self.personality

    def _warm_and_announce(self):
        """Prime every cache, then speak the opening greeting.

        Order matters for the user experience: all silent warmup work
        (agent KV-cache prime, every TTS pre-render, the notes index)
        runs *before* the greeting, so the greeting becomes the last
        audible event of startup. `audio_capture.mic_globally_enabled` is
        re-armed in the `finally` immediately after greeting playback
        ends, meaning the mic comes alive precisely when the speaker
        goes quiet — no awkward silent gap between "online and ready"
        and the assistant actually listening.
        """
        self.audio_capture.mic_globally_enabled = False
        try:
            self._render_phrase_caches()

            model = self.active_model
            if self.llm_enabled and model is not None:
                # Prime the agent prompt's KV-cache so the first real user
                # request reuses the prefilled prefix. A remote endpoint that's
                # down at startup mustn't crash boot — skip the prime and carry
                # on (turns degrade to regex-only until it's reachable).
                logger.info("Priming agent cache...")
                try:
                    generate_slm(
                        model,
                        user_prompt=CACHE_PRIMING_USER_PROMPT,
                        grammar=self.grammar,
                        system_prompt=get_agent_system_prompt(
                            self.wakeword_name,
                            personality=self._personality_for_prompt(),
                            higgs_tts=self._tts_backend == "higgs-gguf",
                            breeze_tts=self._tts_backend == "breeze-tts-2-gguf",
                            obsidian_edit_enabled=notes._obsidian_edit_allowed(),
                            context_tokens=getattr(model, "context_tokens", None),
                            capability=getattr(model, "_fulloch_capability", "compact"),
                        ),
                    )
                except RemoteUnreachable:
                    logger.warning("Remote LLM unreachable at startup — skipping cache prime")

                # Pre-load the BGE embedding model + restore the persisted notes
                # index so the first semantic-search query doesn't pay the
                # SentenceTransformer load + initial scan latency. Semantic
                # note search is only reachable via the SLM agent, so skip the
                # (heavy) warmup with no LLM — it loads lazily if ever needed.
                try:
                    from tools.notes import warm_index

                    logger.info("Warming notes index...")
                    if warm_index():
                        logger.info("Notes index ready.")
                except Exception:
                    logger.exception("Notes index warmup failed; semantic search will load lazily")

            # Greeting comes last — last audible event of startup.
            cleaned = None
            model = self.active_model
            if self.llm_enabled and model is not None:
                topic = random.choice(GREETING_TOPICS)
                logger.info(f"Preparing startup prompt (topic: {topic})...")
                try:
                    greeting = generate_slm(
                        model,
                        user_prompt=get_greeting_user_prompt(topic),
                        system_prompt=self.greeting_prompt,
                        temperature=1.0,
                    )
                    cleaned = clean_for_tts(greeting)
                except RemoteUnreachable:
                    logger.warning("Remote LLM unreachable — using a basic greeting")
            if not cleaned:
                # No SLM (or remote down) to compose a greeting — speak a fixed
                # line that also sets expectations about basic-commands-only mode.
                cleaned = (
                    "Hello, I'm running in basic mode "
                    "without an AI model, so I can handle simple commands like "
                    "lights, timers, and music."
                )
                if self.model_cascade and any(t.ok is None and t.client for t in self.model_cascade.models):
                    cleaned = "Hello, I'm ready for commands while I check the AI servers."
            self.greeting_text = cleaned
            self._startup_greeting_response = cleaned if self.llm_enabled else None

            # Splitting the greeting into individual sentences and
            # synthesising each as its own worker job populates the
            # reduce-overhead CUDA-graph cache with extra prefill shapes.
            sentences = split_sentences(cleaned) or [cleaned]
            logger.info(f"Rendering warm-up prompts ({len(sentences)} sentence(s))...")
            greeting_parts = [self.synthesize(s, self.voice_clone_prompt) for s in sentences]
            # Synthesis above already did the real warmup work (CUDA-graph /
            # ORT session priming); playback is just for the user to hear it,
            # so a missing local output device (headless/no-PulseAudio Docker
            # host) shouldn't abort startup — same fallback as the recorder.
            try:
                for chunks, sr in greeting_parts:
                    if chunks:
                        self.play_chunks(chunks, sr, session=self.tts_session)
            except Exception as e:
                logger.warning(
                    "Local audio playback unavailable (%s) — greeting not played, "
                    "use the browser satellite or dashboard for voice.",
                    e,
                )

            logger.info("Warmup complete")
        finally:
            self.audio_capture.mic_globally_enabled = True

    def _reminder_poll_loop(self) -> None:
        """Daemon thread: speak upcoming Fulloch calendar events via speak_proactive.

        Polls every 60 seconds. Fires speak_proactive for any event on the
        configured reminder calendar that starts within the next 15 minutes and
        hasn't already been spoken this session.
        """
        try:
            from tools.home_assistant import get_upcoming_events
        except ImportError:
            return

        _REMINDER_EXPIRY_S = 7200.0  # 2 hours — prevents re-fire within same day

        logger.info("Reminder poll thread started (60s interval)")
        while True:
            time.sleep(60)
            try:
                mono_now = time.monotonic()
                # Evict expired entries.
                expired = [k for k, exp in self._spoken_reminders.items() if mono_now >= exp]
                for k in expired:
                    del self._spoken_reminders[k]

                for event in get_upcoming_events(window_seconds=15 * 60):
                    # Key on summary + date only — avoids any timezone/format
                    # variation in the start string returned by HA.
                    date_part = event["start"][:10]
                    key = (event["summary"], date_part)
                    if key not in self._spoken_reminders:
                        self._spoken_reminders[key] = mono_now + _REMINDER_EXPIRY_S
                        from core.satellite_context import (
                            current_response_intents_dir,
                            current_response_language,
                        )
                        from utils.response_language import detect_response_language, response

                        language = detect_response_language(event["summary"])
                        language_token = current_response_language.set(language)
                        dir_token = current_response_intents_dir.set(getattr(self, "_hassil_intents_dir", "./data/intents"))
                        try:
                            prefix = response("reminder_prefix") or random.choice(REMINDER_PREFIX_PHRASES)
                            text = f"{prefix} {event['summary']}"
                            logger.info(f"Speaking reminder: {text!r}")
                            self.speak_proactive(text)
                        finally:
                            current_response_intents_dir.reset(dir_token)
                            current_response_language.reset(language_token)
                    else:
                        logger.debug(f"Reminder suppressed (already spoken): {event['summary']!r}")
            except Exception:
                logger.exception("Reminder poll iteration failed")

    def _start_reminder_poll(self) -> None:
        """Start the reminder poll thread if calendar and polling are configured."""
        # Respect the same config gate as the tool loader (tools/__init__.py):
        # with `home_assistant:` absent from config.yml, never import
        # tools.home_assistant. Importing it has side effects — it registers the
        # HA tools into the global registry and connects to HA (default URL + the
        # credentials.json token) — so importing it here would silently re-enable HA for the
        # agent despite it being disabled in config.
        from tools._config import config as _cfg

        if "home_assistant" not in _cfg:
            return
        try:
            from tools.home_assistant import HA_CONFIG, _reminder_calendar_entity
        except ImportError:
            return
        if not _reminder_calendar_entity():
            return
        if not HA_CONFIG.get("reminder_poll", True):
            logger.info("Reminder polling disabled via config (reminder_poll: false)")
            return
        t = threading.Thread(target=self._reminder_poll_loop, daemon=True)
        t.start()

    def _start_proactive_engine(self) -> None:
        """Start local investigations for configured HA installations unless disabled."""
        from tools._config import config as _cfg

        if "home_assistant" not in _cfg:
            return
        try:
            from tools import ha_client

            from .proactive import ProactiveEngine, investigations_enabled

            if not ha_client.HA_TOKEN or not investigations_enabled(_cfg):
                return
            # A dashboard HA login can coincide with the end of startup.
            with self._proactive_start_lock:
                if getattr(self, "_proactive_engine", None) is not None:
                    return
                engine = ProactiveEngine(self)
                engine.start()
                self._proactive_engine = engine
            logger.info("Proactive investigation engine started")
        except Exception:
            logger.exception("Could not start the proactive engine")

    def _start_announcements(self) -> None:
        """Start the randomised voice check-in daemon for unread cards.

        Unlike the investigation engine this needs no Home Assistant — cards
        can arrive from Deep Think reports alone. The daemon always starts
        (a wake-up every five minutes is free) and re-checks every gate —
        cap, window, unread cards, busyness — on each tick against the live
        config snapshot, so ``announce_max`` and ``announce_window`` changes
        hot-apply instead of requiring a restart.
        """
        try:
            from .announcements import AnnouncementScheduler

            self._announcement_scheduler = AnnouncementScheduler(self)
            self._announcement_scheduler.start()
            logger.info("Notification announcement scheduler started")
        except Exception:
            logger.exception("Could not start the announcement scheduler")

    def _maybe_reset_session(self, satellite_id: str | None = None) -> bool:
        """Return whether the originating conversation expired while idle."""
        satellite_id = satellite_id or _current_satellite_id.get() or "dashboard-text"
        history = self._history_for_id(satellite_id)
        satellite = self.satellites.get(satellite_id)
        last_turn_end = getattr(satellite, "last_turn_end", 0.0)
        restored = getattr(self, "_restored_voice_context", None)
        if satellite_id != "dashboard-text" and isinstance(restored, dict) and satellite_id in restored:
            last_turn_end = max(last_turn_end, restored.pop(satellite_id))
            if satellite is not None:
                satellite.last_turn_end = last_turn_end
        if satellite_id != "dashboard-text" and history and last_turn_end and time.monotonic() - last_turn_end > CHAT_SESSION_TIMEOUT_S:
            history.clear()
            return True
        if satellite_id == "dashboard-text" and not history:
            self._laya_context = None
        return False

    def _record_laya_action(self, request: str, action: dict, result: str) -> None:
        """Store one successful command result for Laya's next routing attempt."""
        # Tools still return a few plain-text failures rather than a typed error.
        # Never anchor a later pronoun to one of those uncertain outcomes.
        failed_markers = (
            "reactive question:", "error:", "couldn't", "isn't set up", "don't know", "not found",
            "not available", "no command was sent",
        )
        if not result.strip() or any(marker in result.lower() for marker in failed_markers):
            return
        args = action.get("args") or []
        target = args[0] if args and isinstance(args[0], str) else None
        value = args[1] if len(args) > 1 and isinstance(args[1], str) else None
        self._laya_context = {
            "request": request[:240],
            "intent": str(action.get("intent", ""))[:80],
            "target": target[:160] if target else None,
            "value": value[:80] if value else None,
            "result": result[:240],
        }

    def _owner_key(self) -> str:
        """Household bucket for the current context: '' for guest/shared turns,
        the profile id for identified ones. Only consulted when household mode
        is on; callers resolve the flag first via `_history_scope`."""
        from .satellite_context import current_user_identity

        identity = current_user_identity.get()
        return identity.user_id if identity is not None else ""

    def _history_scope(self) -> str | None:
        """The active history bucket key, or None when household mode is off.

        None means the legacy shared lists (`_history`, `_satellite_histories`,
        `_laya_contexts[""]`) are the only storage — single-user behaviour is
        byte-for-byte unchanged.
        """
        from server.household import household_enabled

        return self._owner_key() if household_enabled() else None

    @property
    def _laya_context(self) -> Optional[dict]:
        """Last confirmed operation, scoped to the bound household identity."""
        scope = self._history_scope()
        return self._laya_contexts.get("" if scope is None else scope)

    @_laya_context.setter
    def _laya_context(self, value: Optional[dict]) -> None:
        scope = self._history_scope()
        self._laya_contexts["" if scope is None else scope] = value

    @property
    def _restored_voice_context(self) -> dict:
        """Per-satellite restore markers, scoped like the histories they gate."""
        scope = self._history_scope()
        if scope is None:
            restored = getattr(self, "_shared_restored_voice_context", None)
            if restored is None:
                self._shared_restored_voice_context = restored = {}
            return restored
        return self._owner_restored_voice_context.setdefault(scope, {})

    @_restored_voice_context.setter
    def _restored_voice_context(self, value: dict) -> None:
        scope = self._history_scope()
        if scope is None:
            self._shared_restored_voice_context = value
        else:
            self._owner_restored_voice_context[scope] = value

    def _history_for(self, session: Optional[SatelliteSession]) -> list:
        """Return the history for one satellite, or dashboard text by default."""
        satellite_id = session.id if session is not None else (
            _current_satellite_id.get() or "dashboard-text"
        )
        return self._history_for_id(satellite_id)

    def _history_for_id(self, satellite_id: str | None) -> list:
        scope = self._history_scope()
        if not satellite_id or satellite_id == "dashboard-text":
            if scope is not None:
                return self._owner_histories.setdefault(scope, [])
            return self._history
        if scope is not None:
            return self._owner_satellite_histories.setdefault(scope, {}).setdefault(satellite_id, [])
        histories = getattr(self, "_satellite_histories", None)
        if histories is None:
            self._satellite_histories = histories = {}
        return histories.setdefault(satellite_id, [])

    def dashboard_history(self) -> list:
        """Dashboard-text history for the bound identity, or the shared list.

        Conversation snapshots (routes_chat `assistant_context`) use this so
        each person's saved context round-trips through their own bucket.
        """
        scope = self._history_scope()
        if scope is None:
            return self._history
        return self._owner_histories.setdefault(scope, [])

    def satellite_histories(self) -> dict:
        """Per-satellite histories for the bound identity, or the shared dict."""
        scope = self._history_scope()
        if scope is None:
            histories = getattr(self, "_satellite_histories", None)
            if histories is None:
                self._satellite_histories = histories = {}
            return histories
        return self._owner_satellite_histories.setdefault(scope, {})

    def clear_owner_voice_context(self) -> None:
        """Drop the bound identity's voice context; guest/shared when unscoped."""
        scope = self._history_scope()
        if scope is None:
            histories = getattr(self, "_satellite_histories", None)
            if isinstance(histories, dict):
                histories.clear()
            restored = getattr(self, "_shared_restored_voice_context", None)
            if isinstance(restored, dict):
                restored.clear()
            self._laya_context = None
            return
        self._owner_satellite_histories.pop(scope, None)
        self._owner_restored_voice_context.pop(scope, None)
        self._laya_context = None

    def _current_chat_id(self) -> str | None:
        return getattr(self, "_chat_id_provider", lambda: None)()

    def _bind_chat_turn(self):
        """Select and pin the conversation for an accepted foreground turn."""
        self._yield_background_for_foreground()
        chat_id = current_conversation_id.get()
        if chat_id is None:
            begin = getattr(self, "_chat_turn_start", None)
            if begin is None:
                chat_id = self._current_chat_id()
            else:
                with self._turn_lock:
                    chat_id = begin()
        return current_conversation_id.set(chat_id)

    def generate_conversation_title(self, messages: list[str]) -> str | None:
        """Name a chat when the model is free, yielding its single slot to foreground turns."""
        model = self.active_model
        if not self.llm_enabled or model is None or self._remote_llm_retry_blocked():
            return None
        cancel_check = None
        if self.thinking_server_slots == 1:
            def model_busy():
                return self._turn_lock.locked() or not self._background_job_admitted()

            # Avoid taking the turn lock: chat management and model-free turns
            # should proceed even while a title is streaming.
            deadline = time.monotonic() + CONVERSATION_TITLE_TIMEOUT_S
            while model_busy():
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.1)
            cancel_check = model_busy
        diagnostics = {}
        title = generate_slm(
            model,
            system_prompt=get_conversation_title_prompt(),
            user_prompt=json.dumps(messages, ensure_ascii=False),
            max_new_tokens=24,
            temperature=0.0,
            read_timeout=4.0,
            generation_timeout=CONVERSATION_TITLE_TIMEOUT_S,
            recover_on_failure=False,
            cancel_check=cancel_check,
            diagnostics=diagnostics,
        )
        if diagnostics.get("termination") in {"cancelled", "timed_out", "failed", "truncated"}:
            return None
        return title

    def _trim_history(self) -> None:
        """Cap the current conversation under the caller-owned turn lock."""
        turn_history.trim(_active_conversation_history(self), HISTORY_MAX_MESSAGES)

    def _compact_completed_turns(self) -> None:
        """Compact completed turns under the caller-owned turn lock."""
        turn_history.compact(_active_conversation_history(self), COMPACTED_TOOL_TRACE_MAX_CHARS)

    def _shed_oldest_history(self) -> bool:
        """Shed context under the caller-owned turn lock."""
        return turn_history.shed_oldest(_active_conversation_history(self), CONTEXT_TRIM_KEEP_MIN)

    def _generate_with_context_recovery(self, *, model=None, **kwargs) -> str:
        """Generate/recover under the caller-owned foreground turn lock."""
        if model is None:
            model = self.slm_model
        thinking_jobs = getattr(self, "thinking_jobs", None)
        satellite_id = _current_satellite_id.get() or "dashboard-text"
        status_event = getattr(self, "_backend_status_events", {}).get(satellite_id)
        backend_state = getattr(model, "_fulloch_backend_state", "READY")
        if status_event and status_event.get("state") == "OUTAGE" and backend_state == "READY":
            generation = getattr(model, "_fulloch_process_generation", 0)
            if generation >= status_event.get("generation", 0):
                status_event.update(state="RESOLVED", resolved_at=time.time(), resolved_generation=generation)
                self._emit_turn_event(
                    "assistant", "The AI server is back online", "proactive", satellite_id=satellite_id,
                )
        status = {
            "READY": "The AI server is currently available.",
            "RECOVERING": "The AI server is recovering; requests may be temporarily unavailable.",
            "FAILED": "The AI server is currently unavailable.",
        }.get(backend_state, "")
        if status:
            kwargs["system_prompt"] = (str(kwargs.get("system_prompt") or "")
                                       + "\n\nCurrent backend status (authoritative): " + status)
        context_tokens = getattr(model, "context_tokens", None)
        if isinstance(context_tokens, int) and context_tokens > 0:
            output_reserve = min(int(kwargs.get("max_new_tokens") or 1024), 1024)
            kwargs["max_new_tokens"] = output_reserve
            # Margin defaults to the shared formula in utils.prompts.context_budget.
            turn_history.fit_prompt_history(
                kwargs.setdefault("history", _active_conversation_history(self)),
                system_prompt=str(kwargs.get("system_prompt") or ""),
                user_prompt=kwargs.get("user_prompt"),
                context_tokens=context_tokens,
                output_reserve=output_reserve,
                allow_estimated_overflow=True,
                compress=getattr(self, "_compress_history_block", None),
            )
        stats = kwargs.get("stats")
        record_components = getattr(stats, "record_prompt_components", None)
        if callable(record_components):
            record_components(
                system_prompt=kwargs.get("system_prompt"),
                history=kwargs.get("history"),
                user_prompt=kwargs.get("user_prompt"),
            )
        return turn_history.generate_with_recovery(
            model,
            conversation=kwargs.get("history") or _active_conversation_history(self),
            generate=generate_slm,
            keep_minimum=CONTEXT_TRIM_KEEP_MIN,
            background_active=thinking_jobs is not None and thinking_jobs.active() is not None,
            **kwargs,
        )

    def _compress_history_block(self, messages: list) -> str | None:
        """Summarise the history block that trimming would otherwise drop.

        Reuses the idle-summary machinery — the same prompt and the same
        bounded ``validate_summary`` contract — so an in-turn compression
        carries the same navigation structure as idle compaction and the
        original evidence stays authoritative in the log. Returns None
        whenever summarising is disabled or unusable; ``fit_prompt_history``
        then falls back to plain shedding, so a turn never waits on a summary
        it cannot use.
        """
        if not getattr(self, "history_compression_enabled", False):
            return None
        model = self.active_model
        context_tokens = getattr(model, "context_tokens", 0)
        if not isinstance(context_tokens, int) or context_tokens < 1024:
            return None
        snapshot = json.dumps(messages, ensure_ascii=True, separators=(",", ":"))
        response = generate_slm(
            model,
            user_prompt=snapshot,
            system_prompt=get_idle_conversation_summary_prompt(),
            max_new_tokens=256,
        )
        try:
            summary = json.loads(response)
        except (TypeError, ValueError):
            logger.debug("History compression rejected: summary was not valid JSON; shedding instead")
            return None
        validated = validate_summary(summary, set())
        if validated is None:
            logger.debug("History compression rejected: summary failed validation; shedding instead")
            return None
        return get_conversation_summary_context(validated)

    def _queue_idle_history_summary(self, satellite_id: str | None = None) -> None:
        """Optionally compact old chat turns during a genuinely idle interval."""
        if not getattr(self, "idle_summaries_enabled", False):
            return
        model = self.active_model
        context_tokens = getattr(model, "context_tokens", 0)
        if not isinstance(context_tokens, int) or context_tokens < 1024:
            return
        history = self._history_for_id(satellite_id) if satellite_id else self._history_for(None)
        snapshot = json.dumps(history, ensure_ascii=True, sort_keys=True)
        if len(snapshot.encode("utf-8")) < context_tokens * 1.5:
            return

        def fingerprint(history):
            value = json.dumps({
                "history": history,
                "backend_status": self._backend_status_events,
                "backend_state": getattr(model, "_fulloch_backend_state", "READY"),
                "process_generation": getattr(model, "_fulloch_process_generation", 0),
            }, ensure_ascii=True, sort_keys=True)
            return hashlib.sha256(value.encode()).hexdigest()

        version = fingerprint(history)

        def current_version():
            return fingerprint(history)

        def idle():
            return (
                getattr(self, "_turn_arbiter", None) is not None
                and self.active_model is model
                and self._turn_arbiter.owner is None
                and not any(session.turn_active for session in self.satellites.values())
                and (self.thinking_jobs is None or self.thinking_jobs.active() is None)
            )

        def summarize():
            with self._turn_lock:
                if not idle():
                    return None
                response = generate_slm(
                    model,
                    user_prompt=snapshot,
                    system_prompt=get_idle_conversation_summary_prompt(),
                    max_new_tokens=256,
                )
            try:
                return json.loads(response)
            except (TypeError, ValueError):
                return None

        def apply(summary):
            with self._turn_lock:
                if current_version() != version:
                    return
                recent = history[-4:]
                history[:] = [
                    {"role": "system", "content": get_conversation_summary_context(summary)},
                    *recent,
                ]
                self._trim_history()

        self._idle_summary_queue.submit(
            "conversation", version, summarize=summarize, current_version=current_version,
            apply=apply, valid_source_refs=set(), is_idle=idle,
        )

    def register_turn_listener(self, callback) -> None:
        """Subscribe a callable to per-turn user/assistant events.

        callback(event: dict) is invoked synchronously from the turn's
        thread once for the user message and once for the assistant
        response. Event shape:
            {"role": "user"|"assistant", "content": str,
             "ts": float (unix seconds), "source": "voice"|"text"}
        Listeners should be quick and non-blocking — they're called
        inside the turn lock for text turns. Exceptions are logged
        and swallowed.
        """
        with self._turn_listeners_lock:
            self._turn_listeners.append(callback)

    def unregister_turn_listener(self, callback) -> None:
        """Remove a short-lived protocol listener when its satellite disconnects."""
        with self._turn_listeners_lock:
            try:
                self._turn_listeners.remove(callback)
            except ValueError:
                pass

    def _emit_turn_event(
        self,
        role: str,
        content: str,
        source: str,
        stats: Optional[TurnStats] = None,
        satellite_id: Optional[str] = None,
        artifact: Optional[dict] = None,
        *,
        busy: bool = False,
        attachment: Optional[dict] = None,
    ) -> float:
        """Emit a `user`/`assistant` chat-bubble event to `/stream` subscribers.

        `satellite_id` tags which satellite (or `"dashboard-text"`) the turn
        belongs to, so the dashboard can show a "from <label>" tag on a voice
        turn (#14 6a). Threaded explicitly by the caller rather than read off
        `_current_satellite_id` (as `_emit_agent_event` does) — half of this
        method's call sites fire before `AgentLoop.run()` sets that ctxvar
        (the "user" event) or after it's already reset (the final "assistant"
        reply, emitted once `AgentLoop.run()` has returned), so the ctxvar
        wouldn't be in scope for them.
        """
        ts = time.time()
        sat = self.satellites.get(satellite_id) if satellite_id else None
        event = {
            "role": role,
            "content": content,
            "ts": ts,
            "source": source,
            "satellite_id": satellite_id,
            "satellite_label": (sat.label or sat.ha_area_name) if sat is not None else None,
        }
        chat_id = current_conversation_id.get()
        if chat_id is None and source in {"text", "voice"}:
            chat_id = self._current_chat_id()
        if chat_id is not None:
            event["conversation_id"] = chat_id
        if busy:
            event["busy"] = True
        if role == "assistant" and source == "voice":
            event["tts_backend"] = getattr(self, "_tts_backend", None)
        if stats is not None:
            event["stats"] = stats.to_payload()
        if artifact is not None:
            event["artifact"] = artifact
        if attachment is not None:
            event["attachment"] = attachment
        self._dispatch_event(event)
        return ts

    def _emit_stats_patch(self, ref_ts: float, source: str, patch: dict) -> None:
        """Patch a stat onto an already-emitted assistant message (keyed by its
        ts). Used for TTS time, which is only known after playback starts."""
        self._dispatch_event(
            {
                "role": "stats",
                "ts": time.time(),
                "ref_ts": ref_ts,
                "source": source,
                "patch": patch,
                "conversation_id": current_conversation_id.get() or self._current_chat_id(),
            }
        )

    def _emit_agent_event(
        self,
        kind: str,
        payload: dict,
        source: str = "voice",
        replan: bool = False,
    ) -> None:
        """Emit a `plan` / `step` / `observation` event to listeners.

        kind:
          - "plan"        — payload = {"actions": [{...}]}  (or {"reply": "..."})
          - "step"        — payload = {"intent": str, "args": list}
          - "observation" — payload = {"intent": str, "result": str}

        `replan=True` marks a `plan` emitted on a re-call (the agent re-decided
        from new observations); the prior plan was deliberately superseded, not
        failed. Surfaced so dashboards can label it instead of looking like the
        previous plan silently failed. Kept off `payload` (which mirrors the raw
        emission shape the frontend parses) — it's event metadata, not the plan.

        Tags the event with `satellite_id`/`satellite_label` by reading
        `AgentLoop`'s `_current_satellite_id` contextvar rather than taking a
        parameter — that ctxvar is already scoped to exactly the duration of
        the `AgentLoop.run` call this fires from, so reusing it here avoids
        threading a second, redundant satellite-identity parameter through
        every one of the ~8 `host._emit_agent_event(...)` call sites in
        `agent_loop.py`. Today the dashboard's `/stream` consumer ignores
        these fields; Phase 6a's SSE tagging just reads them off the event
        dict that's already flowing.
        """
        satellite_id = _current_satellite_id.get()
        sat = self.satellites.get(satellite_id) if satellite_id else None
        event = {
            "role": "agent",
            "kind": kind,
            "ts": time.time(),
            "source": source,
            "payload": payload,
            "satellite_id": satellite_id,
            "satellite_label": (sat.label or sat.ha_area_name) if sat is not None else None,
        }
        if chat_id := current_conversation_id.get():
            event["conversation_id"] = chat_id
        if replan:
            event["replan"] = True
        self._dispatch_event(event)

    def _dispatch_event(self, event: dict) -> None:
        # In household mode, tag events emitted under a resolved identity so
        # unscoped consumers (the HA integration API) can exclude private
        # turns. Un-tagged events belong to household/guest turns.
        if "user_id" not in event:
            from core.satellite_context import current_user_identity

            identity = current_user_identity.get()
            if identity is not None:
                event["user_id"] = identity.user_id
        with self._turn_listeners_lock:
            listeners = list(self._turn_listeners)
        for cb in listeners:
            try:
                cb(event)
            except Exception as e:
                logger.warning(f"Turn listener failed: {e}")

    def run_thinking_task(
        self,
        task: str,
        origin_satellite_id: str | None = None,
        origin_source: str = "integration",
        handoff: dict | None = None,
    ) -> dict:
        """Queue a Markdown report from conversation or the integration API."""
        if self.thinking_jobs is None:
            raise RuntimeError("thinking is not ready")
        cascade = getattr(self, "model_cascade", None)
        model = self.active_model or (cascade.local if cascade else None)
        if getattr(model, "_fulloch_memory_cooldown", False):
            raise RuntimeError("System memory protection is cooling down. Please try again later.")
        chat_id = current_conversation_id.get()
        thread_id = chat_id or origin_satellite_id
        brief = None
        if origin_source == "conversation":
            from .research_task import resolve_approved_research

            brief = (handoff or {}).get("research_brief")
            if brief is None:
                task = resolve_approved_research(task, handoff, self._history_for_id(origin_satellite_id))
            else:
                task = brief["objective"]
                if is_unresolved_task_reference(task):
                    raise RuntimeError("I need the research topic this refers to before I can continue.")
        prior_job = (
            self.thinking_jobs.latest_for_thread(origin_satellite_id, conversation_id=chat_id)
            if origin_source == "conversation" and thread_id is not None
            else None
        )
        if origin_source == "conversation" and thread_id is not None and self.thinking_jobs:
            candidates = self.thinking_jobs.jobs_for_thread(origin_satellite_id, conversation_id=chat_id)
            # Keep retries/refinements attached to the uniquely matching task,
            # not simply whichever concurrent task was submitted last.
            unique_candidates = {}
            for candidate in candidates:
                task_id = str(candidate.snapshot.task_record.get("task_id") or candidate.id)
                unique_candidates.setdefault(task_id, candidate)
            matched, ambiguous = match_research_task(task, list(unique_candidates.values()))
            if ambiguous:
                raise RuntimeError("Several research tasks could match. Please specify the task topic or ID.")
            if matched is not None:
                prior_job = matched
            elif is_unresolved_task_reference(task) and len(unique_candidates) > 1:
                raise RuntimeError("Several research tasks are available. Please specify the topic or task ID.")
        task_record = None
        origin_turn_id = getattr(getattr(self, "_turn_local", None), "turn_id", None)
        if origin_source == "conversation":
            task, task_record = resolve_research_task(task, prior_job)
            if is_unresolved_task_reference(task):
                raise RuntimeError("I need the research topic this refers to before I can continue.")
            if brief is not None:
                task_record["research_brief"] = brief
            if origin_turn_id:
                task_record.setdefault("source_turn_ids", []).append(origin_turn_id)
                for amendment in reversed(task_record.get("amendments", [])):
                    if isinstance(amendment, dict) and not amendment.get("source_turn_id"):
                        amendment["source_turn_id"] = origin_turn_id
                        break
            if (prior_job is not None
                    and prior_job.status.value in {"QUEUED", "RUNNING", "PAUSED"}
                    and task == prior_job.snapshot.task
                    and (brief is None or
                         brief["request"] == prior_job.snapshot.task_record.get("research_brief", {}).get("request"))):
                return self.thinking_jobs.status(prior_job.id) or {"id": prior_job.id}
        if not 1 <= len(task.strip()) <= deep_think.MAX_QUESTION_CHARS:
            raise RuntimeError(f"Use a research question of 1–{deep_think.MAX_QUESTION_CHARS} characters.")
        # Queue under the resolved household identity (if any) so unscoped
        # consumers can tell private jobs from household ones.
        from core.satellite_context import current_user_identity

        identity = current_user_identity.get()
        job_id = self.thinking_jobs.submit(
            task,
            origin_satellite_id=origin_satellite_id,
            origin_source=origin_source,
            origin_turn_id=origin_turn_id,
            **({"origin_conversation_id": chat_id} if chat_id else {}),
            **({"task_record": task_record} if task_record is not None else {}),
            owner_user_id=identity.user_id if identity is not None else "",
        )
        return self.thinking_jobs.status(job_id) or {"id": job_id}

    def research_task_follow_up(self, satellite_id: str | None, user_prompt: str) -> str | None:
        """Answer task-status complaints from the task record; never queue them."""
        from utils.response_language import research_stage, response

        intent = task_status_intent(user_prompt)
        if intent is None:
            return None
        chat_id = current_conversation_id.get()
        jobs = self.thinking_jobs.jobs_for_thread(satellite_id, conversation_id=chat_id) if self.thinking_jobs else []
        if intent == "what_happened":
            cutoff = time.time() - RECENT_RESEARCH_SECONDS
            jobs = [job for job in jobs if job.updated_at >= cutoff or job.status.value in {
                "QUEUED", "RUNNING", "PAUSED", "NEEDS_INPUT",
            }]
            if not jobs:
                return None
            intent = "why_not"
        if chat_id and not jobs:
            return None
        selector_match = re.search(r"\b(?:about|for|regarding)\s+(.+?)[?.!]*$", user_prompt, re.I)
        if selector_match and jobs:
            job, ambiguous = match_research_task(selector_match.group(1), jobs)
            if ambiguous:
                return response("research_match_ambiguous")
            if job is None:
                return response("research_match_missing")
        else:
            unique = {}
            for item in jobs:
                unique.setdefault(item.snapshot.task_record.get("task_id") or item.id, item)
            if len(unique) > 1:
                return response("research_multiple_tasks")
            job = next(iter(unique.values()), None)
        if job is None:
            return response("research_no_task")
        status = job.status.value
        stage = research_stage(job.stage)
        label = response(f"research_status_{status.lower()}") if status in {
            "QUEUED", "RUNNING", "PAUSED", "NEEDS_INPUT", "FAILED", "READY", "CANCELLED"
        } else status.lower()
        if intent == "why_not":
            failure_reason = str(job.snapshot.task_record.get("failure_reason") or job.error or "")
            failure_stage = research_stage(str(job.snapshot.task_record.get("failure_stage") or job.stage))
            partial_link = job.snapshot.task_record.get("partial_artifact_link") or job.view()["partial_artifact_link"]
            if failure_reason:
                reason = response("research_failure_detail", stage=failure_stage, reason=failure_reason)
                if partial_link:
                    reason += response("research_partial_link", link=partial_link)
            elif status == "NEEDS_INPUT":
                reason = response("research_waiting_input")
            elif status == "FAILED":
                reason = response("research_failed_stage", stage=stage)
            elif status in {"QUEUED", "RUNNING", "PAUSED"}:
                reason = response("research_stage_status", status=label, stage=stage)
            else:
                reason = response("research_last_stage_status", status=label, stage=stage)
            return response("research_task_reason", task=job.snapshot.task, reason=reason)
        if status in {"QUEUED", "RUNNING", "PAUSED", "NEEDS_INPUT"}:
            return response("research_task_status", task=job.snapshot.task, status=label, stage=stage)
        if status == "FAILED":
            reason = job.error or response("research_attempt_stopped", stage=stage)
            return response("research_task_failed", task=job.snapshot.task, reason=reason)
        if status == "READY":
            return response("research_task_ready", task=job.snapshot.task)
        return response("research_task_last_status", task=job.snapshot.task, status=label)

    def thinking_task_status(self, job_id: str) -> dict | None:
        if self.thinking_jobs is None or self.thinking_jobs.owner_of(job_id) != self._owner_key():
            return None
        return self.thinking_jobs.status(job_id)

    def cancel_thinking_task(self, job_id: str) -> bool:
        if self.thinking_jobs is None or self.thinking_jobs.owner_of(job_id) != self._owner_key():
            return False
        return self.thinking_jobs.cancel(job_id)

    def active_thinking_task(self, conversation_id: str | None = None, *, skip_private: bool = False) -> dict | None:
        if self.thinking_jobs is None:
            return None
        return self.thinking_jobs.active(conversation_id, owner_user_id="" if skip_private else self._owner_key())

    def consume_completed_thinking_report(self, satellite_id: str | None) -> str | None:
        """Deliver a voice summary first, then the complete report on request."""
        return thinking_reports.consume_report(self._completed_thinking_report_entry(satellite_id))

    def _completed_thinking_report_entry(
        self, satellite_id: str | None
    ) -> dict[str, object] | None:
        owner = self._owner_key()
        if chat_id := current_conversation_id.get() or self._current_chat_id():
            if not owner:
                if entry := self._completed_thinking_reports.get(chat_id):
                    return entry
            for job in self.thinking_jobs.jobs_for_thread(conversation_id=chat_id) if self.thinking_jobs else ():
                if job.status.value == "READY" and job.note_id:
                    entry = {"note_id": job.note_id, "task": job.snapshot.task, "summary_delivered": False}
                    if owner:
                        # Private entries must never participate in the shared
                        # satellite reconnect fallback, even after a mode change.
                        return self._private_report_entries.setdefault((owner, job.id), entry)
                    return self._completed_thinking_reports.setdefault(chat_id, entry)
            return None
        if owner:
            return None
        return thinking_reports.completed_entry(
            satellite_id, self._completed_thinking_reports, self.satellites
        )

    def answer_completed_thinking_report(
        self, satellite_id: str | None, question: str, cancel_check, stats=None
    ) -> str | None:
        """Answer a report follow-up without exposing it to normal agent context."""
        entry = self._completed_thinking_report_entry(satellite_id)
        if entry is None:
            return None

        def answer(model):
            return thinking_reports.answer_report(
                entry, question, model=model, generate=generate_slm,
                max_new_tokens=SUMMARY_MAX_NEW_TOKENS, cancel_check=cancel_check, stats=stats,
            )

        cascade = getattr(self, "model_cascade", None)
        if cascade is None:
            return answer(self.slm_model)
        try:
            # Answering a report is research-shaped work: prefer a declared
            # capable tier, then any ready one (failover unchanged).
            return cascade.generate(answer, stats=stats, cancel_check=cancel_check, prefer="capable")
        except RemoteUnreachable:
            return None  # Continue through the normal basic-command path.

    def _run_background_thinking_job(
        self, job: BackgroundJob, cancelled: Callable[[], bool]
    ) -> tuple[str, str]:
        """Run the reporter against the assistant's configured model."""
        from tools import ha_client

        from .proactive import ProactiveEngine, deep_think_is_local_only, remote_model_allowed
        from .report_grounding import is_home_request

        if saved := thinking_reports.read_report({"note_id": thinking_reports.report_note_id(job)}):
            return saved, ""
        if job.snapshot.origin_source == "conversation" and is_unresolved_task_reference(job.snapshot.task):
            raise deep_think.ReporterError("I need the research topic this refers to before I can continue.")
        # Research work prefers a declared capable tier when one is ready;
        # proactive-origin reports stay local until allow_remote_model opts in.
        model = self._research_model(
            local_only=job.snapshot.origin_source == "proactive" and not remote_model_allowed()
        )
        if model is None:
            raise deep_think.ReporterError("No language model is available for Deep Think.")
        if (
            job.snapshot.origin_source == "proactive"
            and not remote_model_allowed()
            and ProactiveEngine._serving_model_is_remote(model)
        ):
            raise deep_think.ReporterError("Proactive reports require a local model.")
        reporter = deep_think.Reporter(
            model,
            home_only=(
                is_home_request(
                    job.snapshot.task, home_scopes=(*ha_client._AREA_MAP.values(), *ha_client._FLOOR_MAP.values()),
                )
                # Investigative reports stay home-only when the user opted
                # out of proactive web access (proactive.allow_web: false).
                or deep_think_is_local_only(job)
            ),
            cancelled=cancelled,
            on_stage=lambda stage, progress: self.thinking_jobs.update_stage(job, stage, progress=progress),
            model_lock=self._turn_lock if self.thinking_server_slots == 1 else None,
            research_brief=job.snapshot.task_record.get("research_brief"),
        )
        try:
            report = reporter.run_retrieval_loop(
                job.snapshot.task, checkpoint=job.research_checkpoint,
                save_checkpoint=lambda state: self.thinking_jobs.checkpoint(job, research=state),
            )
        except deep_think.ReportInterrupted:
            return "", ""
        finally:
            job.progress = reporter.progress.copy()
            job.stage_seconds = dict(reporter.stage_seconds)
        if title := re.search(r"(?m)^# (.+)$", report):
            job.title = title[1].strip()
        return report, ""

    def _on_thinking_job_status(self, job: BackgroundJob) -> None:
        """Publish job transitions for dashboard and Home Assistant SSE clients."""
        chat_id = job.snapshot.origin_conversation_id
        token = current_conversation_id.set(chat_id)
        deliver = chat_id is not None or self._current_chat_id() is None
        try:
            thinking_reports.publish_status(
                job,
                completed_reports=self._completed_thinking_reports if deliver else {},
                record_history=lambda message: self._record_thinking_history(
                    message, job.snapshot.origin_satellite_id, chat_id,
                ),
                dispatch_event=self._dispatch_event,
                emit_turn_event=self._emit_turn_event if deliver else None,
                speak_proactive=self.speak_proactive if deliver else None,
            )
        finally:
            current_conversation_id.reset(token)
        # Learning loop (plan item 6): a completed report is a candidate
        # playbook. Idle-gated, inbox-only and best-effort — the delivery
        # above already happened and never depends on this proposal.
        if job.status == JobStatus.READY:
            learning.queue_report_proposal(self, job)

    def _record_thinking_history(
        self, message: dict, satellite_id: str | None = None, chat_id: str | None = None,
    ) -> None:
        """Retain report context when there is no dashboard transcript to read."""
        if chat_id is not None and callable(getattr(self, "_chat_events_provider", None)):
            return
        with self._turn_lock:
            if chat_id != self._current_chat_id():
                return
            history = self._history_for_id(satellite_id)
            history.append(message)
            turn_history.trim(history, HISTORY_MAX_MESSAGES)

    def _background_job_admitted(self) -> bool:
        """One-slot jobs run only when no foreground turn or speech is live."""
        if not self.models_ready.is_set():
            return False
        if self.thinking_server_slots == 2:
            return True
        if self._turn_arbiter.owner is not None:
            return False
        return not any(
            s.turn_active or s.active_session is not None for s in self.satellites.values()
        )

    def _yield_background_for_foreground(self) -> None:
        if (jobs := getattr(self, "thinking_jobs", None)) is not None:
            if self.thinking_server_slots == 1:
                jobs.pause_active()
            jobs.wake()

    def _emit_satellite_state(self, satellite_id: str, state: str, **extra) -> None:
        """Publish an authoritative lifecycle transition for a native satellite."""
        event = {
            "type": "assistant.state",
            "state": state,
            "satellite_id": satellite_id,
            **extra,
        }
        dispatch = getattr(self, "_dispatch_event", None)
        if dispatch is not None:
            dispatch(event)

    def _emit_satellite_stand_down_after_tts(self, sat: SatelliteSession) -> None:
        """Close a short server-generated response after its final PCM drains."""
        if sat.protocol_turn_id is not None:
            self._dispatch_event(
                {
                    "type": "assistant.stand_down_after_tts",
                    "satellite_id": sat.id,
                    "turn_id": sat.protocol_turn_id,
                }
            )

    def _begin_satellite_turn(self, sat: SatelliteSession) -> None:
        """Establish a native-satellite turn."""
        sat.protocol_state_generation += 1
        if sat.protocol_follow_up_timer is not None:
            sat.protocol_follow_up_timer.cancel()
            sat.protocol_follow_up_timer = None
        sat.protocol_turn_id = uuid.uuid4().hex
        self._emit_satellite_state(sat.id, "wake_detected", turn_id=sat.protocol_turn_id)
        # Satellites keep their microphone stream alive only after listening.
        # The turn remains tentative and the early verification can still
        # immediately return it to idle on a false acoustic match.
        self._emit_satellite_state(sat.id, "listening", turn_id=sat.protocol_turn_id)

    def _set_pending_satellite_wake(self, sat: SatelliteSession) -> None:
        """Bound optimistic wake feedback until its final ASR verification completes."""
        if sat.protocol_wake_timer is not None:
            sat.protocol_wake_timer.cancel()
        sat.protocol_wake_pending = True
        generation = sat.protocol_state_generation

        def expire() -> None:
            if sat.protocol_wake_pending and sat.protocol_state_generation == generation:
                logger.warning("Wake verification timed out (%s)", sat.id)
                self.audio_capture.flush(sat.id)
                self._reject_pending_satellite_wake(sat)

        timer = threading.Timer(10, expire)
        timer.daemon = True
        sat.protocol_wake_timer = timer
        timer.start()

    @staticmethod
    def _clear_pending_satellite_wake(sat: SatelliteSession) -> None:
        sat.protocol_wake_pending = False
        if sat.protocol_wake_timer is not None:
            sat.protocol_wake_timer.cancel()
            sat.protocol_wake_timer = None

    def _on_wakeword_model_match(self, satellite_id: str) -> None:
        """Give native satellites immediate feedback while ASR verifies the KWS."""
        sat = self.satellites.get(satellite_id)
        if sat is None or sat.protocol_turn_id is not None:
            return
        self._begin_satellite_turn(sat)
        self._set_pending_satellite_wake(sat)

    def _on_asr_work_dropped(
        self, satellite_id: str, kind: str, candidate: bool, reason: str
    ) -> None:
        """Close optimistic native wake feedback when its ASR work is discarded."""
        sat = self.satellites.get(satellite_id)
        if sat is None or not candidate or not sat.protocol_wake_pending:
            return
        logger.info(
            "Standing down pending wake after %s ASR work was %s (%s)", kind, reason, satellite_id
        )
        if kind == "wake_verification":
            self._stand_down_tentative_satellite_wake(sat)
        else:
            self._reject_pending_satellite_wake(sat)

    def _begin_satellite_follow_up_turn(self, sat: SatelliteSession) -> None:
        """Replace an expiring follow-up window with the spoken continuation."""
        sat.protocol_state_generation += 1
        if sat.protocol_follow_up_timer is not None:
            sat.protocol_follow_up_timer.cancel()
            sat.protocol_follow_up_timer = None
        sat.protocol_turn_id = uuid.uuid4().hex
        self._emit_satellite_state(sat.id, "listening", turn_id=sat.protocol_turn_id)

    def _reject_pending_satellite_wake(self, sat: SatelliteSession) -> None:
        """Close a turn opened by a soft transcript that the final ASR rejected."""
        if sat.protocol_wake_pending:
            self._clear_pending_satellite_wake(sat)
            self._satellite_idle(sat)

    def _stand_down_tentative_satellite_wake(self, sat: SatelliteSession) -> None:
        """Hide an early KWS ring without invalidating its final ASR result."""
        if sat.protocol_wake_pending:
            self._clear_pending_satellite_wake(sat)
            sat.protocol_turn_id = None
            self._emit_satellite_state(sat.id, "idle", turn_id=None)

    def _satellite_thinking(self, sat: SatelliteSession) -> None:
        """The recorder endpoint was accepted and processing is about to begin."""
        if sat.protocol_turn_id is not None:
            self._clear_pending_satellite_wake(sat)
            self._emit_satellite_state(sat.id, "thinking", turn_id=sat.protocol_turn_id)

    def _schedule_satellite_follow_up(
        self, sat: SatelliteSession, playback_end: float, window: float
    ) -> None:
        """Publish follow-up only once the last scheduled PCM should be silent."""
        sat.protocol_state_generation += 1
        generation = sat.protocol_state_generation
        if sat.protocol_follow_up_timer is not None:
            sat.protocol_follow_up_timer.cancel()

        def open_window() -> None:
            if sat.protocol_state_generation != generation or sat.protocol_turn_id is None:
                return
            expires_at_ms = int((time.time() + window) * 1000)
            self._emit_satellite_state(
                sat.id, "follow_up", turn_id=sat.protocol_turn_id, expires_at_ms=expires_at_ms
            )

            def expire() -> None:
                if sat.protocol_state_generation != generation:
                    return
                sat.protocol_turn_id = None
                self._emit_satellite_state(sat.id, "idle", turn_id=None)

            expiry = threading.Timer(window, expire)
            expiry.daemon = True
            sat.protocol_follow_up_timer = expiry
            expiry.start()

        timer = threading.Timer(max(0.0, playback_end - time.monotonic()), open_window)
        timer.daemon = True
        sat.protocol_follow_up_timer = timer
        timer.start()

    def _satellite_idle(self, sat: SatelliteSession) -> None:
        sat.protocol_state_generation += 1
        self._clear_pending_satellite_wake(sat)
        if sat.protocol_follow_up_timer is not None:
            sat.protocol_follow_up_timer.cancel()
            sat.protocol_follow_up_timer = None
        sat.protocol_turn_id = None
        self._emit_satellite_state(sat.id, "idle", turn_id=None)

    def set_llm_model(self, model: str) -> dict:
        """Hot-swap the remote LLM model on the live handle — no restart.

        Only valid when the running LLM backend is the remote OpenAI client: the
        model is a per-request string there (`core/llm_openai.py`), so switching
        it needs no reload, just a guarded attribute swap. A local llama / none
        backend loads its weights at startup and can't switch live, so we refuse
        and the caller tells the user a restart is required.

        Serialised under `_turn_lock` (the local model server and the
        handle is shared with the transcriber / barge-in worker) so an in-flight
        turn never reads a half-swapped model.
        """
        model = (model or "").strip()
        if not model:
            return {"ok": False, "error": "model name required"}
        handle = self.slm_model
        cascade = getattr(self, "model_cascade", None)
        if (not getattr(handle, "_fulloch_remote", False) or getattr(handle, "_fulloch_local_server", False)
                or (cascade is not None and handle is not cascade.models[0].client)):
            return {"ok": False, "error": "live LLM backend is not OpenAI; restart to apply"}
        with self._turn_lock:
            handle.set_model(model)
            if cascade is not None:
                cascade.recheck(handle)
        logger.info("Live LLM model switched to %s", model)
        endpoint_id = getattr(handle, "_priority_id", None)
        return {"ok": True, "model": model, **({"endpoint_id": endpoint_id} if endpoint_id else {})}

    def connect_satellite(
        self,
        satellite_id: str,
        conversation_mode: Optional[bool] = None,
        *,
        label: Optional[str] = None,
        ha_area: Optional[str] = None,
        ha_area_name: Optional[str] = None,
        server_vad: bool = True,
        auth_token: Optional[str] = None,
        device_id: Optional[str] = None,
        browser_tab: str | None = None,
        learning_session: str | None = None,
        recognise_speakers: bool = False,
        profile_session_token: Optional[str] = None,
    ) -> "queue.Queue":
        """Start a satellite session (browser `/ws/satellite` or a
        `/ws/satellite-v2` client). Returns the audio chunk queue.

        `satellite_id` is minted by the caller (the WS handler), not here —
        the caller needs to know it synchronously at connect time (to key
        `set_satellite_sink`/`disconnect_satellite` and, from Phase 4, to
        tell the browser its own id). The WebSocket handler feeds float32
        16 kHz mono chunks into the returned queue; the satellite_recorder_thread
        drains it and pushes utterances to the ASR pipeline. Conversation mode is
        exclusive, disconnects any other voice satellites, and bypasses the
        wakeword; a None request uses the configured default. Normal mode starts
        wakeword-gated for both browser and native clients.

        `label`/`server_vad`/`auth_token`/`device_id` are the satellite-v2 forward-compat
        fields (#12/#13) — the browser path leaves them at their defaults
        (`None`/`True`/`None`/`None`); only the `/ws/satellite-v2` handler passes
        real values. Browser satellites pass their selected HA area ID from
        `?area=` and display name from `?area_name=`. Native satellites pass
        their provisioned device location (sent as device.name) as `ha_area`
        and `ha_area_name`. Room-local actions resolve that name or ID against
        Home Assistant rather than treating the display label as an entity.
        """
        # A reboot can establish a new WebSocket before the previous TCP
        # connection is declared dead. A native device ID has one active
        # session, so stop the old recorder and sender before replacing it.
        if device_id:
            prior_ids = [
                sid for sid, existing in self.satellites.items() if existing.device_id == device_id
            ]
            for prior_id in prior_ids:
                logger.info(
                    "Replacing existing satellite session %s for device %s", prior_id, device_id
                )
                self.disconnect_satellite(prior_id)

        chunk_q: "queue.Queue" = queue.Queue(maxsize=100)
        session = SatelliteSession(
            id=satellite_id,
            chunk_q=chunk_q,
            label=label,
            ha_area=ha_area,
            ha_area_name=ha_area_name,
            server_vad=server_vad,
            auth_token=auth_token,
            device_id=device_id,
            browser_tab=browser_tab,
            learning_session=learning_session,
            conversation_mode=bool(learning_session),
            recognise_speakers=bool(recognise_speakers),
            profile_session_token=profile_session_token,
        )
        # Check and register under one lock. Otherwise a satellite could pass
        # the ownership check just as another connection enables Conversation
        # mode, then appear after that mode's disconnect snapshot.
        with self._conversation_lock:
            if learning_session:
                if (self._learning_owner_id != learning_session or self._learning_browser_tab != browser_tab
                        or any(sat.learning_session for sat in self.satellites.values())):
                    raise ConversationModeUnavailable("That learning voice session is unavailable.")
            elif self._conversation_owner_id is not None or getattr(self, "_learning_owner_id", None):
                raise ConversationModeUnavailable("Conversation mode is active on another device.")
            voice_sessions = [sid for sid in self.satellites if sid != "dashboard-text"]
            if len(voice_sessions) >= self.max_voice_satellites:
                raise ConversationModeUnavailable(
                    "The maximum number of voice satellites is connected."
                )
            self.satellites[satellite_id] = session
            if learning_session and self._learning_phrases:
                self._set_learning_decoder(self._learning_phrases)
        requested_mode = (
            self.conversation_mode_default if conversation_mode is None else conversation_mode
        )
        if learning_session:
            self.audio_capture.arm_follow_up(session, 3600)
        elif requested_mode:
            enabled, reason = self.set_satellite_conversation_mode(satellite_id, True)
            if not enabled:
                self.satellites.pop(satellite_id, None)
                raise ConversationModeUnavailable(reason)
        session.recorder_thread = threading.Thread(
            target=self.audio_capture.satellite_recorder_thread,
            args=(session,),
            daemon=True,
            name="satellite-recorder",
        )
        session.recorder_thread.start()
        logger.info(
            "Satellite %s connected (conversation_mode=%s)", satellite_id, session.conversation_mode
        )
        self._dispatch_event({"type": "satellites.changed"})
        return chunk_q

    def disconnect_satellite(self, satellite_id: str) -> None:
        """Tear down one satellite session; stop its recorder thread.

        Only touches `satellite_id`'s own session — a second connected
        satellite's queue/sink/recorder thread is untouched.
        """
        self.set_satellite_conversation_mode(satellite_id, False)
        # A reconnect receives a new server session ID. Discard any utterances
        # queued by the retired recorder so the shared ASR worker cannot process
        # stale audio after its replacement is already active.
        self.audio_capture.flush(satellite_id)
        session = self.satellites.pop(satellite_id, None)
        if session is not None:
            # Cancel the active turn before losing its session/sink. The recorder
            # gets a sentinel immediately; a short join releases its per-session
            # VAD/KWS models promptly without delaying a slow model turn.
            if session.active_session is not None:
                session.active_session.stop()
            if session.turn_session is not None:
                session.turn_session.stop()
            self._clear_pending_conversation_turn(session)
            self._satellite_idle(session)
            if session.tts_sink is not None:
                sink = _safe_sink(session.tts_sink)
                tts_mod = getattr(self, "_tts_module", None)
                if tts_mod is not None:
                    tts_mod.force_cancel_playback(sink)
                sink.put(("stop",))
            try:
                session.chunk_q.put_nowait(None)  # sentinel → recorder exits
            except queue.Full:
                # Drop stale microphone data to make shutdown observable now.
                try:
                    session.chunk_q.get_nowait()
                    session.chunk_q.put_nowait(None)
                except queue.Empty:
                    pass
            if (
                session.recorder_thread is not None
                and session.recorder_thread is not threading.current_thread()
            ):
                session.recorder_thread.join(timeout=1.0)
        # A mid-turn disconnect must release the arbiter like a stop would —
        # otherwise a satellite that vanished mid-reply would wedge every
        # other satellite's turns behind a lock nobody will ever release.
        self._turn_arbiter.release(satellite_id)
        self._dispatch_event({"type": "satellites.changed"})
        logger.info("Satellite %s disconnected", satellite_id)

    @property
    def conversation_owner_id(self) -> Optional[str]:
        with self._conversation_lock:
            return self._conversation_owner_id

    def conversation_reservation(self) -> tuple[str | None, str | None, str | None]:
        with self._conversation_lock:
            return (
                self._conversation_owner_id, getattr(self, "_conversation_owner_token", None),
                getattr(self, "_conversation_browser_tab", None),
            )

    def acquire_learning(self, owner_id: str, browser_tab: str) -> bool:
        """Reserve voice connections for the dashboard that owns Learn."""
        with self._conversation_lock:
            if self._conversation_owner_id or self._learning_owner_id:
                return False
            self._learning_owner_id = owner_id
            self._learning_browser_tab = browser_tab
            others = [satellite_id for satellite_id in self.satellites if satellite_id != "dashboard-text"]
        try:
            for satellite_id in others:
                self.disconnect_satellite(satellite_id)
        except Exception:
            self.release_learning(owner_id)
            raise
        return True

    def _set_learning_decoder(self, phrases: tuple[str, ...]) -> None:
        # NeMo decodes live frames before the ASR queue. Qwen instead gets
        # its hints per capture in the queue drainer below.
        configure = getattr(self.asr_pipe, "set_learning_phrases", None)
        if configure is not None:
            try:
                configure(phrases)
            except Exception:
                logger.exception("Could not update lesson speech recognition hints")

    def set_learning_phrases(self, owner_id: str, phrases: tuple[str, ...]) -> None:
        with self._conversation_lock:
            if not self.asr_context_hint or owner_id != self._learning_owner_id or phrases == self._learning_phrases:
                return
            self._learning_phrases = phrases
            if any(sat.learning_session == owner_id for sat in self.satellites.copy().values()):
                self._set_learning_decoder(phrases)

    def _learning_context(self, satellite_id: str) -> str:
        sat = self.satellites.get(satellite_id)
        phrases = self._learning_phrases
        if not sat or not phrases or sat.learning_session != self._learning_owner_id:
            return ""
        return "Technical terms: " + ", ".join(phrases)

    def release_learning(self, owner_id: str) -> None:
        with self._conversation_lock:
            if self._learning_owner_id != owner_id:
                return
            if self._learning_phrases:
                self._set_learning_decoder(())
                self._learning_phrases = ()
            self._learning_owner_id = None
            self._learning_browser_tab = None
            voice_ids = [sat.id for sat in self.satellites.values() if sat.learning_session == owner_id]
        for satellite_id in voice_ids:
            self.disconnect_satellite(satellite_id)

    def route_learning_transcript(self, sat, text, onset, capture_id):
        """Accept final learner speech before it can enter assistant routing."""
        if not re.search(r"\w", text) or sat.learning_session != self._learning_owner_id:
            return
        if self._context_prompt_marker and self._context_prompt_marker in text.lower():
            return
        # Learners may deliberately repeat the prompt verbatim after it ends.
        if (sat.tts_active.is_set() or onset < sat.last_turn_end) and self._is_self_echo(sat.id, text.lower()):
            return
        if capture_id is not None:
            sat.committed_capture_id = capture_id
            self.audio_capture.commit_capture(sat, capture_id)
        self._dispatch_event({
            "type": "learn.transcript", "session": sat.learning_session,
            "satellite_id": sat.id, "text": text,
        })

    def set_satellite_conversation_mode(
        self, satellite_id: str, enabled: bool, *,
        expected_token: str | None = None, browser_tab: str | None = None,
    ) -> tuple[bool, str]:
        """Enable or disable exclusive Conversation mode for one satellite."""
        satellites_to_disconnect: list[str] = []
        if not enabled:
            with self._conversation_lock:
                if expected_token is not None and (
                    self._conversation_owner_id != satellite_id or self._conversation_owner_token != expected_token
                ):
                    return False, "That exclusive session has already changed."
                session = self.satellites.get(satellite_id)
                if session is None:
                    return False, "Satellite is no longer connected."
                was_enabled = session.conversation_mode
                session.conversation_mode = False
                session.conversation_listening_pending = False
                self._clear_pending_conversation_turn(session)
                if self._conversation_owner_id == satellite_id:
                    self._conversation_owner_id = None
                    self._conversation_owner_token = None
                    self._conversation_browser_tab = None
                session.manual_listen_deadline = 0.0
                self.audio_capture.clear_follow_up(session)
                self._satellite_idle(session)
            if was_enabled:
                self._dispatch_event({"type": "satellites.changed"})
            return True, ""
        with self._conversation_lock:
            session = self.satellites.get(satellite_id)
            if session is None:
                return False, "Satellite is no longer connected."
            if getattr(self, "_learning_owner_id", None) or self._conversation_owner_id not in (None, satellite_id):
                return False, "Conversation mode is active on another device."
            was_enabled = session.conversation_mode
            self._conversation_owner_id = satellite_id
            if not was_enabled:
                self._conversation_owner_token = uuid.uuid4().hex
                self._conversation_browser_tab = session.browser_tab or browser_tab
            session.conversation_mode = True
            if not was_enabled:
                session.conversation_listening_pending = True
            self.audio_capture.arm_follow_up(session, 3600)
            # Native satellites require a lifecycle turn ID before they can
            # accept a wakeword-free request. Dashboard activation previously
            # changed only the mode flag, leaving the ESP32 idle with no turn.
            if session.device_id and not was_enabled:
                self._begin_satellite_follow_up_turn(session)
            satellites_to_disconnect = [
                sid for sid in self.satellites if sid not in ("dashboard-text", satellite_id)
            ]

        # Tear down other voice paths outside the conversation lock: disconnect
        # clears their own conversation state and takes the same lock.
        for other_id in satellites_to_disconnect:
            self.request_stop(other_id)
            self.disconnect_satellite(other_id)
        self._play_conversation_listening_phrase(session)
        self._dispatch_event({"type": "satellites.changed"})
        logger.info("Conversation mode enabled for satellite %s", satellite_id)
        return True, ""

    def set_satellite_user_muted(self, satellite_id: str, muted: bool) -> tuple[bool, str]:
        """Persistently pause or resume listening for one connected satellite."""
        session = self.satellites.get(satellite_id)
        if session is None or satellite_id == "dashboard-text":
            return False, "Satellite is no longer connected."
        session.user_muted = muted
        if muted:
            session.manual_listen_deadline = 0.0
            self.audio_capture.clear_follow_up(session)
        elif session.learning_session:
            self.audio_capture.arm_follow_up(session, 3600)
        self._dispatch_event({"type": "satellites.changed"})
        return True, ""

    def set_satellite_recognise_speakers(self, satellite_id: str, enabled: bool) -> tuple[bool, str]:
        """Toggle household speaker recognition for one connected satellite.

        Off by default: the dashboard switch is the only way to opt a shared
        microphone in. Enabling never retroactively recognises anyone — each
        following utterance is matched independently, and a satellite with an
        unlocked profile session never needs matching at all.
        """
        session = self.satellites.get(satellite_id)
        if session is None or satellite_id == "dashboard-text":
            return False, "Satellite is no longer connected."
        session.recognise_speakers = bool(enabled)
        self._dispatch_event({"type": "satellites.changed"})
        logger.info(
            "Speaker recognition %s for satellite %s", "enabled" if enabled else "disabled", satellite_id
        )
        return True, ""

    def activate_satellite_listening(self, satellite_id: str) -> tuple[bool, str]:
        """Interrupt the selected satellite and open a short manual listening window."""
        sat = self.satellites.get(satellite_id)
        if sat is None or satellite_id == "dashboard-text":
            return False, "Satellite is no longer connected."
        if sat.user_muted or not self.audio_capture.mic_globally_enabled:
            return False, "Microphone is muted."
        self.request_stop(satellite_id)
        now = time.monotonic()
        window = 10.0
        sat.last_turn_end = now
        sat.manual_listen_deadline = now + window
        self.audio_capture.arm_follow_up(sat, window, start_at=now)
        self._begin_satellite_follow_up_turn(sat)
        self._schedule_satellite_follow_up(sat, now, window)
        return True, ""

    def interrupt_satellite(self, satellite_id: str) -> None:
        """Stop a turn without silently disabling an active conversation."""
        self.request_stop(satellite_id)
        sat = self.satellites.get(satellite_id)
        if sat is not None and sat.conversation_mode:
            self.audio_capture.arm_follow_up(sat, 3600)
            self._begin_satellite_follow_up_turn(sat)

    def send_satellite_control(self, satellite_id: str, event: dict) -> None:
        """Best-effort delivery of a dashboard-originated control event."""
        session = self.satellites.get(satellite_id)
        if session is None or session.control_sink is None:
            return
        try:
            session.control_sink.put_nowait(event)
        except queue.Full:
            logger.warning("Satellite %s control queue is full", satellite_id)

    def set_satellite_sink(self, satellite_id: str, q: Optional["queue.Queue"]) -> None:
        """Route TTS output to `satellite_id`'s WebSocket queue (or None to clear it)."""
        session = self.satellites.get(satellite_id)
        if session is not None:
            session.tts_sink = q
            self._play_conversation_listening_phrase(session)

    def _play_conversation_listening_phrase(self, sat: SatelliteSession) -> None:
        """Play the one-time acknowledgement when Conversation mode starts."""
        if not sat.conversation_listening_pending or sat.tts_sink is None:
            return
        if not self.conversation_listening_cache:
            return
        sat.conversation_listening_pending = False
        chunks, sr = self.conversation_listening_cache[0]
        prev_sink = getattr(self._turn_local, "sink", None)
        prev_active = getattr(self._turn_local, "tts_active_event", None)
        self._turn_local.sink = _safe_sink(sat.tts_sink)
        self._turn_local.tts_active_event = sat.tts_active
        try:
            matcher = getattr(self, "_hassil_fastpath", None)
            languages = {language for language, _ in getattr(matcher, "tables", ())}
            language = next(iter(languages)) if len(languages) == 1 else "en"
            if language == "en":
                self.play_chunks(chunks, sr, session=self.tts_session)
                playback_end = time.monotonic() + sum(len(chunk) for chunk in chunks) / sr
            else:
                from core.satellite_context import (
                    current_response_intents_dir,
                    current_response_language,
                )
                from utils.response_language import response

                language_token = current_response_language.set(language)
                dir_token = current_response_intents_dir.set(getattr(self, "_hassil_intents_dir", "./data/intents"))
                try:
                    playback_end = self.speak_stream(response("conversation_listening"), self.voice_clone_prompt, session=self.tts_session)
                finally:
                    current_response_intents_dir.reset(dir_token)
                    current_response_language.reset(language_token)
            self._mark_turn_end(sat.id, playback_end)
        except Exception:
            logger.exception("Conversation-mode acknowledgement playback failed")
        finally:
            self._turn_local.sink = prev_sink
            self._turn_local.tts_active_event = prev_active

    def _tts_lock_for_sink(self, sink) -> Optional[threading.RLock]:
        """Find the owning satellite's stream lock through sink decorators."""
        raw_sink = sink
        while isinstance(raw_sink, (_GainSink, _NonBlockingSink)):
            raw_sink = raw_sink._sink
        for sat in self.satellites.values():
            if sat.tts_sink is raw_sink:
                return sat.tts_stream_lock
        return None

    def play_chunks(
        self,
        chunks,
        sample_rate: int,
        session: Optional[TtsSession] = None,
        sink: Optional["queue.Queue"] = None,
        tts_active_event: Optional[threading.Event] = None,
    ):
        """Route pre-synthesized chunks to whichever satellite the current
        turn belongs to (`self._turn_local`, set by whichever of
        `_run_half_duplex`/`_run_turn`/`speak_proactive` is running on *this*
        thread). A thin bound wrapper around the active TTS backend's
        `play_chunks` — kept so the ~15 call sites in agent_loop.py (stall/ack
        phrases, fallback replies) need no changes to pass a sink explicitly;
        the sink is resolved once per turn instead.

        `sink` / `tts_active_event` can be passed explicitly for callers on a
        different thread (ThinkingWatchdog, daemon ack threads) that don't have
        `self._turn_local` set.
        """
        if sink is None:
            sink = getattr(self._turn_local, "sink", None)
        if tts_active_event is None:
            tts_active_event = getattr(self._turn_local, "tts_active_event", None)
        gain = getattr(self._turn_local, "tts_gain", 1.0)
        if sink is not None and gain != 1.0:
            sink = _GainSink(sink, gain)
        lock = self._tts_lock_for_sink(sink)
        if lock is None:
            return self._tts_module.play_chunks(
                chunks, sample_rate, session=session, sink=sink, tts_active_event=tts_active_event
            )
        with lock:
            return self._tts_module.play_chunks(
                chunks, sample_rate, session=session, sink=sink, tts_active_event=tts_active_event
            )

    def speak_stream(
        self,
        text: str,
        prompt,
        session: Optional[TtsSession] = None,
        stats: Optional[TurnStats] = None,
        on_first_audio: Optional[Callable[[], None]] = None,
    ):
        """Synthesise and speak on whichever satellite the current turn
        belongs to (`self._turn_local`). See `play_chunks` for why this is a
        bound wrapper rather than a raw rebinding of the tts module function.
        """
        sink = getattr(self._turn_local, "sink", None)
        gain = getattr(self._turn_local, "tts_gain", 1.0)
        if sink is not None and gain != 1.0:
            sink = _GainSink(sink, gain)
        kwargs = {
            "session": session,
            "stats": stats,
            "on_first_audio": on_first_audio,
            "sink": sink,
            "tts_active_event": getattr(self._turn_local, "tts_active_event", None),
        }
        lock = self._tts_lock_for_sink(sink)
        from core.satellite_context import current_response_language

        language = getattr(self._turn_local, "response_language", None) or current_response_language.get()
        if getattr(self, "_tts_backend", None) == "pocket-tts-pytorch":
            from .tts_pocket import _speech_language

            language = _speech_language(text, language)
            kwargs["language"] = language
        if lock is None:
            return self._tts_module.speak_stream(
                spoken_for_tts(text, language), prompt, **kwargs
            )
        with lock:
            return self._tts_module.speak_stream(
                spoken_for_tts(text, language), prompt, **kwargs
            )

    def _prepare_delivery_request(self, user_prompt: str, sat: SatelliteSession) -> str:
        """Extract delivery controls and retain the cross-backend quiet setting."""
        expressive_tts = {"higgs-gguf", "breeze-tts-2-gguf"}
        previous = sat.higgs_delivery if self._tts_backend in expressive_tts else ""
        if self._tts_backend == "breeze-tts-2-gguf":
            agent_prompt, delivery = extract_breeze_delivery_request(user_prompt, previous)
            whisper_delivery = "(whispers)"
        else:
            agent_prompt, delivery = extract_delivery_request(user_prompt, previous)
            whisper_delivery = "<|style:whispering|>"
        sat.tts_gain = self.whisper_gain if delivery == whisper_delivery else 1.0

        if self._tts_backend in expressive_tts:
            sat.higgs_delivery = delivery
            return agent_prompt

        # Other backends cannot honour Higgs pacing tags. Only remove explicit
        # whisper wording when it has the equivalent, model-agnostic gain.
        sat.higgs_delivery = ""
        return agent_prompt if sat.tts_gain != 1.0 else user_prompt

    def _play_alarm_tone(self, session: Optional[TtsSession] = None) -> float:
        """Push the pre-rendered alarm tone straight to the current turn's sink.

        Uses the same ("start", sr) / (chunk, None) / ("end",) sink protocol
        as speak_stream, so it queues seamlessly ahead of a spoken reminder on
        the browser (satPlayAt in index.js chains consecutive tts_start/end
        pairs back-to-back rather than resetting). Returns the tone's
        duration in seconds (0.0 if it couldn't be played) so the caller can
        add it to the reminder's own playback-end estimate.
        """
        sink = getattr(self._turn_local, "sink", None)
        if sink is None or (session is not None and session.cancelled):
            return 0.0
        try:
            import soundfile as sf

            data, sr = sf.read(ALARM_WAV_PATH, dtype="float32", always_2d=False)
        except Exception as e:
            logger.warning(f"Alarm tone failed to load from {ALARM_WAV_PATH}: {e}")
            return 0.0
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32)
        sink.put(("start", sr))
        sink.put((data, None))
        sink.put(("end",))
        return len(data) / sr

    def set_vault_context(self, current_file: Optional[dict]) -> None:
        """Update the currently-open Obsidian note context injected into the agent prompt."""
        self._vault_current_file = current_file

    # Config paths the running assistant can apply without a restart. Voice
    # options are conditional on the active TTS backend — see apply_hot_config.
    _HOT_CONFIG_PATHS = frozenset(
        {
            "general.log_level",
            "general.intent_languages",
            "general.barge_in",
            "general.conversation_mode_default",
            "general.follow_up_time",
            "general.tts_speed",
            "general.whisper_gain",
            "general.voice_clone",
            "general.use_vad",
            "general.barge_in_threshold_dbfs",
            "general.vad_threshold",
            "general.vad_endpoint_silence_ms",
            "general.vad_min_speech_ms",
            "general.vad_soft_endpoint_silence_ms",
        }
    )

    def _render_phrase_caches(self) -> None:
        acknowledgements = [
            self.synthesize(phrase, self.voice_clone_prompt) for phrase in ACK_PHRASES
        ]
        for attr in ACK_CACHE_ATTRS:
            setattr(self, attr, acknowledgements)
        rendered = len(acknowledgements)
        for attr, phrases, llm_only in STARTUP_CACHE_SPECS:
            if llm_only and not self.llm_enabled:
                continue
            setattr(
                self, attr, [self.synthesize(phrase, self.voice_clone_prompt) for phrase in phrases]
            )
            rendered += len(getattr(self, attr))
        logger.info("Cached %d reusable startup phrase clips", rendered)

    def _rerender_phrase_caches(self) -> None:
        """Re-synthesise the pre-rendered phrase clips in the current voice.

        Each cache is rebuilt fully then rebound (atomic), so the transcriber
        thread reading a cache mid-rebuild sees the old or new list, never a
        partial one — same discipline as the HA deny-list swap.
        """
        self._render_phrase_caches()
        logger.info("Phrase caches re-rendered for voice %r", self.voice_clone)

    def apply_hot_config(self, changes: list) -> set:
        """Apply config changes to the running assistant where possible.

        `changes` is `[{"path", "value"}, ...]` of already-coerced values (from
        update_config). Returns the set of dotted-paths actually applied live;
        anything not in that set still needs a restart, which is how the route
        decides `restart_required`. Each branch is best-effort and isolated so
        one failure doesn't block the others.
        """
        applied: set = set()
        live_voice = self._tts_backend in {
            "kokoro-onnx",
            "pocket-tts-onnx",
            "pocket-tts-gguf",
            "pocket-tts-pytorch",
            "audio8",
            "audio8-small",
        }
        for ch in changes:
            path, value = ch["path"], ch["value"]
            if path == "proactive.enabled":
                # Gates the investigation daemon at startup; restart-only.
                continue
            if path.startswith("proactive."):
                # The engine, the announcement scheduler and per-turn recall
                # all re-read the shared tools._config snapshot on every
                # tick/turn, so refreshing that dict is the hot-apply for
                # every tuning field at once.
                try:
                    from tools import _config as tools_config

                    block = tools_config.config.get("proactive")
                    if not isinstance(block, dict):
                        block = tools_config.config["proactive"] = {}
                    key = path.split(".", 1)[1]
                    if value is None:
                        block.pop(key, None)
                    else:
                        block[key] = value
                    if key == "investigate_min_hours" and (engine := getattr(self, "_proactive_engine", None)):
                        engine.reschedule()
                    applied.add(path)
                except Exception as e:  # noqa: BLE001
                    logger.warning("Hot-apply of %s failed: %s", path, e)
                continue
            if path not in self._HOT_CONFIG_PATHS:
                continue
            try:
                if path == "general.log_level":
                    lvl = _LOG_LEVELS.get(str(value).lower())
                    if lvl is None:
                        continue
                    logging.getLogger().setLevel(lvl)
                elif path == "general.intent_languages":
                    self.configure_hassil(value or ["en"], self._hassil_intents_dir)
                elif path == "general.barge_in":
                    self.barge_in = value
                elif path == "general.conversation_mode_default":
                    self.conversation_mode_default = bool(value)
                elif path == "general.follow_up_time":
                    self.follow_up_seconds = parse_barge_time(value)
                elif path == "general.tts_speed":
                    # Qwen and Pocket TTS have no speed knob — the change is a
                    # no-op there, so a restart would not help either.
                    if live_voice and hasattr(self._tts_module, "set_speed"):
                        self._tts_module.set_speed(value)
                        self.tts_speed = value
                elif path == "general.whisper_gain":
                    self.whisper_gain = _whisper_gain(value)
                elif path == "general.voice_clone":
                    # Kokoro and Pocket TTS can swap their cached voice prompt
                    # immediately; Qwen needs a clone warmup, so leave it restart-only.
                    if not live_voice:
                        continue
                    self.voice_clone_prompt = self._tts_module.set_voice(value)
                    self.voice_clone = value
                    threading.Thread(
                        target=self._rerender_phrase_caches,
                        daemon=True,
                        name="voice-rerender",
                    ).start()
                elif path == "general.use_vad":
                    if not self.audio_capture.set_use_vad(bool(value)):
                        continue  # VAD model wasn't loaded — needs a restart
                elif path == "general.barge_in_threshold_dbfs":
                    self.audio_capture.set_barge_in_threshold_dbfs(value)
                elif path == "general.vad_threshold":
                    self.audio_capture.set_vad_params(threshold=value)
                elif path == "general.vad_endpoint_silence_ms":
                    self.audio_capture.set_vad_params(endpoint_silence_ms=value)
                elif path == "general.vad_min_speech_ms":
                    self.audio_capture.set_vad_min_speech_ms(value)
                elif path == "general.vad_soft_endpoint_silence_ms":
                    self.audio_capture.set_vad_params(soft_endpoint_silence_ms=value)
                applied.add(path)
            except Exception as e:  # noqa: BLE001 — one bad field mustn't block the rest
                logger.warning("Hot-apply of %s failed: %s", path, e)
        return applied

    def configure_hassil(self, languages: list[str], intents_dir: str = "./data/intents") -> None:
        """Load a complete replacement before publishing it to turn threads."""
        from server.downloader import ensure_hassil_intents
        from utils.hassil_fastpath import HassilFastPath

        ensure_hassil_intents(languages, intents_dir)
        matcher = HassilFastPath(languages, intents_dir)
        self._hassil_intents_dir = intents_dir
        self._hassil_fastpath = matcher

        # HA discovery can retry for tens of seconds. Start it off-thread and
        # let the matcher read the shared cache after it has loaded.
        matcher.start_discovery()

    def handle_text_turn(
        self, text: str, *, ha_area: Optional[str] = None, image: ChatImage | None = None,
    ) -> str:
        """Run a typed input through the full intent/SLM/tool pipeline.

        Same routing as a voice turn — wakeword strip + regex catch +
        SLM intent + chat fallback — but the answer is returned to the
        caller instead of spoken. Suitable for the dashboard's POST
        /chat endpoint.

        Waits for models to finish loading and serialises against
        in-flight voice turns via `_turn_lock`.

        `ha_area` is the browser's selected room for this request only. Never
        store it on the shared dashboard-text session: other browsers and
        integration callers may have a different room (or none).

        Image turns share cancellation and conversation bookkeeping, but only
        request a reply. Attachment content never enters the tool pipeline.
        """
        prompt = (text or "").strip()
        if not prompt:
            return ""

        if not self.models_ready.wait(timeout=120):
            from core.satellite_context import (
                current_response_intents_dir,
                current_response_language,
            )
            from utils.response_language import detect_response_language, response

            language_token = current_response_language.set(detect_response_language(prompt))
            dir_token = current_response_intents_dir.set(getattr(self, "_hassil_intents_dir", "./data/intents"))
            try:
                return response("assistant_starting")
            finally:
                current_response_intents_dir.reset(dir_token)
                current_response_language.reset(language_token)

        # Strip a leading wakeword if the user typed "Computer, ..." — keeps
        # parity with the voice path's pre-handle wakeword stripping.
        lowered = prompt.lower()
        leading = self._wakeword_re.match(lowered)
        if leading is not None and image is None:
            prompt = prompt[leading.end() :].lstrip(" ,.:;-")
            if not prompt:
                return ""

        # Text turns get the same per-turn bookkeeping a real satellite would,
        # via the reserved "dashboard-text" pseudo-session (see __init__).
        text_session = self.satellites["dashboard-text"]
        if not self._turn_arbiter.try_acquire("dashboard-text"):
            if image is not None:
                raise ImageTurnBusy
            # A satellite's voice turn already owns the arbiter — text turns
            # have no TTS, so the bounce is just a spoken-style text reply
            # rather than an audio clip.
            busy = random.choice(BUSY_PHRASES)
            token = current_conversation_id.set(current_conversation_id.get() or self._current_chat_id())
            try:
                self._emit_turn_event("user", prompt, "text", satellite_id="dashboard-text", busy=True)
                self._emit_turn_event("assistant", busy, "text", satellite_id="dashboard-text")
            finally:
                current_conversation_id.reset(token)
            return busy
        # Per-turn cancel handle so the dashboard Stop button can abort the SLM
        # stream mid-turn (request_stop signals `active_session`).
        session = TtsSession()
        text_session.active_session = session
        chat_token = None
        try:
            chat_token = self._bind_chat_turn()
            stats = TurnStats()  # text turns have no ASR/TTS
            if image is not None:
                stats.route = "image"

                def analyse(model):
                    return model.generate(
                        user_prompt=prompt, system_prompt=IMAGE_ANALYSIS_SYSTEM_PROMPT,
                        image_url=image.data_url, cancel_check=lambda: session.cancelled, stats=stats,
                    )

                if self.model_cascade is not None:
                    answer = self.model_cascade.generate(
                        analyse, stats=stats, cancel_check=lambda: session.cancelled, image=True,
                    )
                else:
                    answer = analyse(self.slm_model)
            else:
                user_event_ts = self._emit_turn_event("user", prompt, "text", satellite_id="dashboard-text")
                self._maybe_reset_session()
                answer = self._handle_wakeword(
                    prompt, session=session, source="text", stats=stats, satellite_id="dashboard-text",
                    ha_area=ha_area or "", user_event_ts=user_event_ts,
                )
            if session.cancelled:
                # Stopped from the dashboard — stand down silently, no bubble.
                return ""
            # Typed replies are read on the dashboard's Markdown renderer, so
            # keep the structure; only reasoning channels come out.
            cleaned = clean_for_display(answer)
            if image is not None:
                if not cleaned:
                    raise RemoteUnreachable("The model returned no image analysis")
                self._emit_turn_event(
                    "user", prompt, "text", satellite_id="dashboard-text",
                    attachment={"filename": image.filename, "media_type": image.media_type},
                )
            self._emit_turn_event(
                "assistant", cleaned, "text", stats=stats, satellite_id="dashboard-text"
            )
            logger.info(stats.log_line())
            self._last_turn_stats = stats.to_payload()
            return cleaned
        except Exception as e:
            if image is not None:
                if session.cancelled:
                    return ""
                raise
            logger.error(f"Text turn error: {e}")
            self._note_runtime_error(e)
            err = "Sorry, something went wrong handling that."
            self._emit_turn_event("assistant", err, "text", satellite_id="dashboard-text")
            return err
        finally:
            if chat_token is not None:
                current_conversation_id.reset(chat_token)
            text_session.active_session = None
            text_session.last_turn_end = time.monotonic()
            self._turn_arbiter.release("dashboard-text")
            self._queue_idle_history_summary("dashboard-text")

    def _record_spoken(self, spoken: str) -> None:
        """Append the actual spoken reply after a tool or fallback response."""
        if not spoken:
            return
        self._history_for(None).append(
            {
                "role": "assistant",
                "content": json.dumps({"reply": spoken}),
            }
        )
        self._trim_history()

    def _play_random_ack(
        self,
        session: Optional[TtsSession] = None,
        cache: Optional[list] = None,
        sink: Optional["queue.Queue"] = None,
        tts_active_event: Optional[threading.Event] = None,
        language: Optional[str] = None,
        intents_dir: Optional[str] = None,
    ) -> None:
        """Play one pre-rendered ack chunk. Safe no-op if the cache is empty
        (e.g. an early failure before `_warm_and_announce` populated it).
        Pass `cache` to use an alternate phrase pool (e.g. replan_stall_cache).

        `sink` and `tts_active_event` are accepted explicitly because this is
        almost always called from a daemon thread spawned by the SLM worker;
        `self._turn_local` is a `threading.local()`, so that thread otherwise
        sees no sink and the ack falls through to "TTS chunks dropped on the
        floor". When omitted we fall back to the caller's thread-local.
        """
        c = cache if cache is not None else self.ack_cache
        if not c:
            return
        chunks, sr = random.choice(c)
        prev_sink = getattr(self._turn_local, "sink", None)
        prev_active = getattr(self._turn_local, "tts_active_event", None)
        if sink is not None:
            self._turn_local.sink = sink
        if tts_active_event is not None:
            self._turn_local.tts_active_event = tts_active_event
        try:
            from core.satellite_context import (
                current_response_intents_dir,
                current_response_language,
            )

            lang = language or current_response_language.get()
            if lang != "en":
                from utils.response_language import response

                key = ("ack_music" if c is self.music_search_stall_cache else
                       "ack_web" if c is self.web_search_stall_cache else "ack_generic")
                lang_token = current_response_language.set(lang)
                dir_token = current_response_intents_dir.set(intents_dir or current_response_intents_dir.get())
                previous_language = getattr(self._turn_local, "response_language", None)
                self._turn_local.response_language = lang
                try:
                    self.speak_stream(response(key), self.voice_clone_prompt, session=session or self.tts_session)
                finally:
                    current_response_intents_dir.reset(dir_token)
                    current_response_language.reset(lang_token)
                    if previous_language is None:
                        self._turn_local.__dict__.pop("response_language", None)
                    else:
                        self._turn_local.response_language = previous_language
            else:
                self.play_chunks(chunks, sr, session=session or self.tts_session)
        except Exception:
            logger.exception("ack playback failed")
        finally:
            self._turn_local.sink = prev_sink
            self._turn_local.tts_active_event = prev_active

    def _play_busy_phrase(self, sat: SatelliteSession, language: str = "en") -> bool:
        """Play a `BUSY_PHRASES` clip on `sat`'s own sink — the audible
        bounce when `sat` loses the `TurnArbiter` to another satellite (or
        the dashboard's text turn). Not wrapped in a turn, so resolves
        `self._turn_local` explicitly against `sat` rather than relying on
        the usual per-turn setup in `_run_half_duplex`/`_run_turn`.
        """
        if not self.busy_cache:
            return False
        chunks, sr = random.choice(self.busy_cache)
        self._emit_satellite_stand_down_after_tts(sat)
        self._turn_local.sink = _safe_sink(sat.tts_sink)
        self._turn_local.tts_active_event = sat.tts_active
        try:
            if language == "en":
                self.play_chunks(chunks, sr, session=self.tts_session)
            else:
                from core.satellite_context import (
                    current_response_intents_dir,
                    current_response_language,
                )
                from utils.response_language import response

                language_token = current_response_language.set(language)
                dir_token = current_response_intents_dir.set(getattr(self, "_hassil_intents_dir", "./data/intents"))
                try:
                    self.speak_stream(response("busy_phrase"), self.voice_clone_prompt, session=self.tts_session)
                finally:
                    current_response_intents_dir.reset(dir_token)
                    current_response_language.reset(language_token)
        except Exception:
            logger.exception("busy-phrase playback failed")
        finally:
            self._turn_local.sink = None
            self._turn_local.tts_active_event = None
        return True

    def _speak_no_ai_fallback(
        self, session: Optional[TtsSession], source: str, satellite_id: Optional[str] = None
    ) -> str:
        """No-LLM miss handler: surface a 'basic commands only' phrase.

        Records the phrase in `_history`. For a voice turn with a populated
        cache it plays the matching pre-rendered clip and emits the assistant
        bubble itself, returning "" so the voice caller doesn't speak it again
        (see the `if cleaned:` guards in `_run_turn` / `_run_half_duplex`).
        Otherwise it returns the phrase for the caller to speak/show.
        """
        from utils.response_language import response

        phrase = response("fallback_no_ai") or NO_AI_PHRASES[0]
        self._record_spoken(phrase)
        if source == "voice" and phrase == NO_AI_PHRASES[0] and self.no_ai_cache:
            self._emit_turn_event("assistant", phrase, "voice", satellite_id=satellite_id)
            chunks, sr = self.no_ai_cache[0]
            try:
                self.play_chunks(chunks, sr, session=session or self.tts_session)
            except Exception:
                logger.exception("no-AI fallback playback failed")
            return ""
        return phrase

    def _speak_llm_error_fallback(
        self, session: Optional[TtsSession], source: str, satellite_id: Optional[str] = None
    ) -> str:
        """Remote LLM failure handler: surface an 'AI server unreachable' phrase.

        Used when `RemoteUnreachable` fires during an agent turn and the regex
        fast-path didn't catch the request. Same contract as
        `_speak_no_ai_fallback`: records phrase in `_history`; voice path plays
        the pre-rendered clip and returns "" so the caller doesn't double-speak.
        """
        from utils.response_language import response

        phrase = response("fallback_ai_unreachable") or LLM_ERROR_PHRASES[0]
        thread_id = satellite_id or _current_satellite_id.get() or "dashboard-text"
        self._backend_status_events[thread_id] = {
            "state": "OUTAGE", "occurred_at": time.time(),
            "generation": getattr(self.slm_model, "_fulloch_process_generation", 0),
        }
        if source == "voice" and phrase == LLM_ERROR_PHRASES[0] and self.llm_error_cache:
            self._emit_turn_event("assistant", phrase, "voice", satellite_id=satellite_id)
            chunks, sr = self.llm_error_cache[0]
            try:
                self.play_chunks(chunks, sr, session=session or self.tts_session)
            except Exception:
                logger.exception("LLM-error fallback playback failed")
            return ""
        return phrase

    def _speak_tool_unavailable_fallback(
        self, session: Optional[TtsSession], source: str, satellite_id: Optional[str] = None
    ) -> str:
        """Hallucinated-tool guard handler: the agent named a tool that isn't
        loaded. Speak a canned 'can't do that' instead of letting the model
        fabricate an answer from priors.

        Same contract as `_speak_no_ai_fallback`: records the phrase in
        `_history`; for a voice turn with a populated cache it plays the matching
        pre-rendered clip, emits the assistant bubble, and returns "" so the
        caller doesn't speak it again. Otherwise returns the phrase to speak/show.
        """
        from utils.response_language import response

        phrase = response("fallback_tool_unavailable") or TOOL_UNAVAILABLE_PHRASES[0]
        self._record_spoken(phrase)
        if source == "voice" and phrase == TOOL_UNAVAILABLE_PHRASES[0] and self.tool_unavailable_cache:
            self._emit_turn_event("assistant", phrase, "voice", satellite_id=satellite_id)
            chunks, sr = self.tool_unavailable_cache[0]
            try:
                self.play_chunks(chunks, sr, session=session or self.tts_session)
            except Exception:
                logger.exception("tool-unavailable fallback playback failed")
            return ""
        return phrase

    def _summarise_search_result(self, payload: str, cancel_check, stats=None) -> str:
        """Compress a `User question:` web-search payload into a short spoken answer.

        `payload` is the raw tool return: snippets + the rephrased query.
        Runs a free-text SLM call (no agent grammar) with the focused
        web-summary prompt. Result replaces the raw snippets in `_history`
        so the agent's next call sees a clean 2-4 sentence summary instead
        of kilobytes of HTML.
        """
        from .satellite_context import current_medical_lookup

        # A medical/health question gets the deliberate path: thinking mode so
        # the snippets are weighed against clinical source authority (the
        # untrusted-snippet rule alone let a phobia-list site's invented
        # diagnosis through unchallenged), with the larger token budget that
        # covers the reasoning tokens.
        medical = current_medical_lookup.get()

        def summarise(model):
            return generate_slm(
                model, user_prompt=payload, system_prompt=self.web_summary_prompt,
                cancel_check=cancel_check,
                max_new_tokens=(SUMMARY_MAX_NEW_TOKENS_MEDICAL if medical
                                else SUMMARY_MAX_NEW_TOKENS),
                thinking_mode=medical, stats=stats,
            )

        cascade = getattr(self, "model_cascade", None)
        if cascade is not None:
            return cascade.generate(summarise, stats=stats, cancel_check=cancel_check)
        return summarise(self.slm_model)

    def _context_exhausted_reply(self) -> str:
        """Clear irrecoverable context under the caller-owned turn lock."""
        return turn_history.exhausted_reply(_active_conversation_history(self))

    def _handle_wakeword(
        self,
        user_prompt: str,
        session: Optional[TtsSession] = None,
        source: str = "voice",
        on_slm_start: Optional[Callable[[], None]] = None,
        stats: Optional[TurnStats] = None,
        satellite_id: Optional[str] = None,
        ha_area: Optional[str] = None,
        user_event_ts: Optional[float] = None,
    ) -> str:
        """Run a user prompt through the unified agent loop.

        Regex fast-path catches common phrasings and synthesises the first
        agent emission. Otherwise the SLM is called with the full history.
        The loop dispatches `actions` emissions in order, replans on
        sentinel/error step results, and exits when the agent emits
        `{"reply": "..."}` or all actions complete without replan.

        `session` (if given) carries a `cancelled` flag that barge-in flips
        to abort mid-stream; pass None for warmup paths. May return an
        empty or partial string on cancel.

        `on_slm_start` fires exactly once, just before the first SLM call —
        skipped entirely when the regex fast-path satisfies the turn.
        Voice callers use it to kick off a parallel "got it" ack.

        `satellite_id` identifies the calling satellite (or `"dashboard-text"`
        for a typed turn) — forwarded to `AgentLoop` so tools can later read
        the calling satellite's identity via the `_current_satellite_id`
        contextvar (only HA's per-satellite area default, #14, uses this so far).

        `ha_area` overrides the satellite's room for this turn only. Typed
        browser requests supply their selected area; voice callers use the
        satellite default. An empty string explicitly means no room selected.

        Serialised under `_turn_lock` so local model turns and history remain ordered
        and dashboard text turns share this method with voice turns.
        """
        with self._turn_lock:
            previous_turn_id = getattr(self._turn_local, "turn_id", None)
            self._turn_local.turn_id = getattr(stats, "turn_id", uuid.uuid4().hex)
            chat_token = current_conversation_id.set(current_conversation_id.get() or self._current_chat_id())
            try:
                return AgentLoop(
                    self,
                    session=session,
                    source=source,
                    stats=stats,
                    on_slm_start=on_slm_start,
                    satellite_id=satellite_id,
                    satellite=self.satellites.get(satellite_id),
                    ha_area=ha_area,
                    user_event_ts=user_event_ts,
                ).run(user_prompt)
            finally:
                current_conversation_id.reset(chat_token)
                if previous_turn_id is None:
                    self._turn_local.__dict__.pop("turn_id", None)
                else:
                    self._turn_local.turn_id = previous_turn_id

    def _run_half_duplex(
        self,
        user_prompt: str,
        satellite_id: Optional[str] = None,
        stt_seconds=None,
        endpoint_wait_seconds=None,
        endpoint_kind=None,
        speaker_pcm=None,
    ) -> None:
        """Synchronous handle + speak, with mic muted during TTS playback."""
        sat = self.satellites.get(satellite_id)
        if sat is None:
            logger.info("Dropping turn: satellite %s no longer connected", satellite_id)
            return
        session = TtsSession()
        if self._claim_voice_turn(sat, user_prompt):
            self._run_turn(
                user_prompt, session, satellite_id, stt_seconds,
                endpoint_wait_seconds, endpoint_kind,
                half_duplex=True, speaker_pcm=speaker_pcm,
            )

    def _claim_voice_turn(self, sat: SatelliteSession, prompt: str) -> bool:
        if self._turn_arbiter.try_acquire(sat.id):
            return True
        logger.info("Turn bounced (busy): satellite %s", sat.id)
        from utils.response_language import detect_response_language

        language = detect_response_language(prompt)
        if not self._play_busy_phrase(sat, **({"language": language} if language != "en" else {})):
            self._satellite_idle(sat)
        return False

    def _start_turn(
        self,
        user_prompt: str,
        satellite_id: Optional[str] = None,
        stt_seconds=None,
        endpoint_wait_seconds=None,
        endpoint_kind=None,
        speaker_pcm=None,
    ) -> None:
        """Start a barge-in turn on a worker thread."""
        sat = self.satellites.get(satellite_id)
        if sat is None:
            logger.info("Dropping turn: satellite %s no longer connected", satellite_id)
            return
        # Let a cancelled turn on this satellite release its state before a
        # redirect can take over.
        previous_turn = sat.turn_thread
        if previous_turn is not None and previous_turn.is_alive():
            previous_turn.join(timeout=2.0)
        session = TtsSession()
        if not self._claim_voice_turn(sat, user_prompt):
            return
        started = False
        try:
            if self.satellites.get(satellite_id) is not sat:
                return
            self._satellite_thinking(sat)
            self.audio_capture.clear_follow_up(sat)
            sat.turn_session = sat.active_session = session
            sat.turn_active = True
            thread = threading.Thread(
                target=self._run_turn,
                args=(user_prompt, session, satellite_id, stt_seconds, endpoint_wait_seconds, endpoint_kind),
                kwargs={"speaker_pcm": speaker_pcm},
                daemon=True,
            )
            # Publish only after start: every reader of sat.turn_thread joins
            # it (barge-in cancel, redirect, tests), and joining an
            # assigned-but-unstarted thread raises RuntimeError.
            thread.start()
            sat.turn_thread = thread
            started = True
        finally:
            if not started:
                if sat.active_session is session:
                    sat.turn_thread = None
                    sat.turn_session = sat.active_session = None
                    sat.turn_active = False
                self._turn_arbiter.release(satellite_id)

    def _clear_pending_conversation_turn(self, sat: SatelliteSession) -> None:
        """Cancel an unstarted conversation-mode request for `sat`."""
        with sat.conversation_turn_lock:
            sat.conversation_turn_generation += 1
            if sat.pending_conversation_turn is not None:
                sat.pending_conversation_turn.cancel()
                sat.pending_conversation_turn = None

    def _queue_conversation_turn(
        self,
        user_prompt: str,
        satellite_id: str,
        stt_seconds=None,
        endpoint_wait_seconds=None,
        endpoint_kind=None,
        speaker_pcm=None,
    ) -> None:
        """Dispatch only the latest conversation transcript after a short settle."""
        sat = self.satellites.get(satellite_id)
        if sat is None:
            return
        with sat.conversation_turn_lock:
            sat.conversation_turn_generation += 1
            generation = sat.conversation_turn_generation
            if sat.pending_conversation_turn is not None:
                sat.pending_conversation_turn.cancel()

            def dispatch() -> None:
                with sat.conversation_turn_lock:
                    if generation != sat.conversation_turn_generation or not sat.conversation_mode:
                        return
                    sat.pending_conversation_turn = None
                self._start_turn(
                    user_prompt,
                    satellite_id=satellite_id,
                    stt_seconds=stt_seconds,
                    endpoint_wait_seconds=endpoint_wait_seconds,
                    endpoint_kind=endpoint_kind,
                    # The PCM snapshot was taken on the dispatch thread before
                    # the settle timer started — a replaced (superseded) queue
                    # entry simply never dispatches, so its snapshot is GC'd
                    # with the closure and the next utterance re-snapshots.
                    speaker_pcm=speaker_pcm,
                )

            timer = threading.Timer(CONVERSATION_TURN_SETTLE_S, dispatch)
            timer.daemon = True
            sat.pending_conversation_turn = timer
            timer.start()
        logger.info(
            "Conversation request queued for %.2fs settle: %r",
            CONVERSATION_TURN_SETTLE_S,
            user_prompt,
        )

    def _run_turn(
        self,
        user_prompt: str,
        session: TtsSession,
        satellite_id: Optional[str] = None,
        stt_seconds=None,
        endpoint_wait_seconds=None,
        endpoint_kind=None,
        *,
        half_duplex: bool = False,
        speaker_pcm=None,
    ) -> None:
        """Handle the prompt and speak the reply while owning the voice turn."""
        sat = None
        chat_token = None
        identity_token = None
        ack_thread = None
        playback_end = None
        mic_muted = False
        try:
            sat = self.satellites.get(satellite_id)
            if sat is None:
                logger.info("Dropping turn: satellite %s no longer connected", satellite_id)
                return
            if half_duplex:
                sat.active_session = session
                self._satellite_thinking(sat)
                self.audio_capture.clear_follow_up(sat)
            if self.satellites.get(satellite_id) is not sat or session.cancelled:
                return
            self._turn_local.sink = _safe_sink(sat.tts_sink)
            self._turn_local.tts_active_event = sat.tts_active
            # Household identity resolves BEFORE anything that could touch a
            # personal store: chat pinning, session reset, the user-turn event
            # and every later personal lookup. A voice match happens here at
            # most once per turn — tool loops and retries reuse the binding.
            identity_token = self._bind_voice_identity(sat, speaker_pcm)
            chat_token = self._bind_chat_turn()
            if self._maybe_reset_session(satellite_id):
                self._emit_turn_event("context_reset", "", "voice", satellite_id=satellite_id)
            user_event_ts = self._emit_turn_event("user", user_prompt, "voice", satellite_id=satellite_id)
            agent_prompt = self._prepare_delivery_request(user_prompt, sat)
            from utils.response_language import detect_response_language

            self._turn_local.response_language = detect_response_language(agent_prompt)
            self._turn_local.tts_gain = sat.tts_gain
            stats = TurnStats(
                stt_seconds=stt_seconds,
                endpoint_wait_seconds=endpoint_wait_seconds,
                endpoint_kind=endpoint_kind,
            )

            def _start_ack() -> None:
                nonlocal ack_thread, mic_muted
                # Cached audio cannot follow per-turn gain or delivery controls.
                if session.cancelled or sat.tts_gain != 1.0 or (
                    self._tts_backend in {"higgs-gguf", "breeze-tts-2-gguf"} and sat.higgs_delivery
                ):
                    return
                if half_duplex:
                    sat.transcribing = False
                    mic_muted = True
                t = threading.Thread(
                    target=self._play_random_ack,
                    args=(session,),
                    kwargs={
                        "sink": getattr(self._turn_local, "sink", None),
                        "tts_active_event": getattr(self._turn_local, "tts_active_event", None),
                        **({"language": self._turn_local.response_language,
                            "intents_dir": getattr(self, "_hassil_intents_dir", "./data/intents")}
                           if getattr(self._turn_local, "response_language", "en") != "en" else {}),
                    },
                    daemon=True,
                )
                t.start()
                ack_thread = t

            answer = self._handle_wakeword(
                agent_prompt,
                session=session,
                source="voice",
                on_slm_start=_start_ack,
                stats=stats,
                satellite_id=satellite_id,
                user_event_ts=user_event_ts,
            )
            if ack_thread is not None and (half_duplex or not session.cancelled):
                ack_thread.join()
            if session.cancelled:
                return
            if half_duplex:
                sat.transcribing = False
                mic_muted = True
            cleaned = clean_for_tts(answer)
            if self._tts_backend == "higgs-gguf":
                cleaned = apply_delivery(cleaned, sat.higgs_delivery)
            elif self._tts_backend == "breeze-tts-2-gguf":
                cleaned = apply_breeze_delivery(cleaned, sat.higgs_delivery)
            # Empty answer = the no-LLM bypass already played a pre-rendered
            # fallback clip (and emitted its bubble), so don't speak again.
            if cleaned:
                if not half_duplex:
                    # ASR may transcribe spoken numbers as either words or digits.
                    language = self._turn_local.response_language
                    if self._tts_backend == "pocket-tts-pytorch":
                        from .tts_pocket import _speech_language

                        language = _speech_language(cleaned, language)
                    spoken = spoken_for_tts(cleaned, language)
                    sat.last_spoken_text = (f"{spoken} {cleaned}" if spoken != cleaned else cleaned).lower()
                # Emit before speaking so the dashboard reveals the text while TTS
                # plays. Barge-in may cut speech short; the full text still shows,
                # while _history is reconciled to the spoken text via _record_spoken.
                ts = self._emit_turn_event(
                    "assistant", cleaned, "voice", stats=stats, satellite_id=satellite_id
                )
                # Emit the TTS stat as soon as the first audio chunk is ready, so the
                # panel doesn't wait for the whole reply to finish playing.
                playback_end = self.speak_stream(
                    cleaned,
                    self.voice_clone_prompt,
                    session=session,
                    stats=stats,
                    on_first_audio=lambda: self._emit_stats_patch(
                        ts,
                        "voice",
                        {"tts": stats.tts_payload(), "total": stats.total_with_tts()},
                    ),
                )
            logger.info(stats.log_line())
            self._last_turn_stats = stats.to_payload()
            if not half_duplex and not session.cancelled:
                # Mic stays live during barge-in TTS, so the queue contains
                # audio of our own voice captured while we were speaking.
                # Flush it before opening the follow-up window — same treatment
                # as a barge-in cancel — otherwise the tail chunk arrives with
                # onset ≈ last_turn_end (speech_onset_t was never set because
                # the residue stayed below the barge-in floor) and falls
                # inside the follow-up window as a spurious new turn.
                self.audio_capture.flush(satellite_id)
                sat.drop_results_until = time.monotonic() + DROP_AFTER_CANCEL_S
                self._mark_turn_end(satellite_id, playback_end)
        except Exception as e:
            session.stop()
            if half_duplex:
                raise
            logger.error(f"Turn error: {e}")
            self._note_runtime_error(e)
        finally:
            if identity_token is not None:
                from core.satellite_context import current_user_identity

                current_user_identity.reset(identity_token)
            if chat_token is not None:
                current_conversation_id.reset(chat_token)
            if sat is not None:
                if mic_muted:
                    sat.transcribing = True
                if not half_duplex:
                    sat.turn_active = False
                if sat.active_session is session:
                    sat.active_session = None
                self._turn_local.sink = None
                self._turn_local.tts_active_event = None
                self._turn_local.tts_gain = 1.0
                self._turn_local.__dict__.pop("response_language", None)
            self._turn_arbiter.release(satellite_id)
            if sat is not None:
                self._queue_idle_history_summary(satellite_id)
        if half_duplex and not session.cancelled:
            self._mark_turn_end(satellite_id, playback_end)

    def _cancel_turn(self, satellite_id: str) -> None:
        """Signal `satellite_id`'s active turn to abort and wait briefly for
        it to wind down. Barge-in is always self-referential — a satellite's
        mic can't hear another's speaker — so this only ever cancels the
        satellite whose own utterance triggered the barge-in.
        """
        sat = self.satellites.get(satellite_id)
        if sat is None:
            return
        # sat.tts_sink is a plain attribute (not the turn's thread-local), so
        # it's safe to read here even though this runs on the transcriber
        # thread while the turn itself runs on its own worker thread.
        sink = _safe_sink(sat.tts_sink)
        if sat.turn_session is not None:
            sat.turn_session.stop()
        if sat.turn_thread is not None:
            sat.turn_thread.join(timeout=2.0)
        # Belt-and-suspenders: on fast (GPU) hardware, generation can outrun
        # playback enough that speak_stream's send loop already exited
        # before the flag above was set — nothing is left to emit the
        # mid-stream "cancel" message, and the browser keeps playing
        # everything already queued. Force it regardless of turn state.
        tts_mod = getattr(self, "_tts_module", None)
        if tts_mod is not None:
            tts_mod.force_cancel_playback(sink)

    def request_stop(self, satellite_id: Optional[str] = None) -> None:
        """Stop whatever the agent is doing right now — SLM generation, TTS
        playback, an in-flight turn — silently, and stand down with no
        follow-up window. Safe no-op when idle. This is the dashboard Stop
        button's effect; the voice equivalent is a pure-stop barge-in. An
        in-flight tool dispatch runs to completion (see Known Gaps); the turn
        cancels at the next checkpoint.

        `satellite_id` (or `"dashboard-text"`) picks which turn to stop.
        Omit it to fall back to whichever satellite currently owns the
        `TurnArbiter` — with the arbiter enforcing exclusivity, that's the
        only turn that could possibly be running. A "stop everywhere"
        admin action is out of scope (TODO #14 stretch) — wire it later as
        `for sid in self.satellites: self.request_stop(sid)`.
        """
        target = satellite_id if satellite_id is not None else self._turn_arbiter.owner
        chat_id = current_conversation_id.get() or self._current_chat_id()
        active_job = self.active_thinking_task(chat_id) if chat_id else self.active_thinking_task()
        if (
            active_job is not None
            and active_job.get("origin_source") == "conversation"
            and (target is None or active_job.get("origin_satellite_id") == target)
        ):
            self.cancel_thinking_task(active_job["id"])
        if target is None:
            # Proactive speech (dashboard replay, alarms) does not own an
            # agent turn, but still exposes its TtsSession on its output satellite.
            target = next(
                (sid for sid, sat in self.satellites.items() if sat.active_session is not None),
                None,
            )
        if target is None:
            # A conversation request may still be settling and therefore not
            # own the arbiter or expose an active session yet.
            for sat in self.satellites.values():
                self._clear_pending_conversation_turn(sat)
        sat = None
        if target is not None:
            sat = self.satellites.get(target)
            if sat is not None:
                self._clear_pending_conversation_turn(sat)
                # A stop stands down even if only a listening window is active.
                sat.manual_listen_deadline = 0.0
                sat.last_turn_end = 0.0
                self.audio_capture.clear_follow_up(sat)
                self._satellite_idle(sat)
            if sat is not None and sat.active_session is not None:
                sat.active_session.stop()
                # On fast (GPU) hardware, generation can outrun playback
                # enough that speak_stream's send loop already exited — and
                # its mid-stream "cancel" path with it — before either flag
                # above was ever checked, so the browser keeps playing
                # everything already queued. Force a cancel unconditionally
                # rather than relying on those flags alone.
                tts_mod = getattr(self, "_tts_module", None)
                if tts_mod is not None:
                    tts_mod.force_cancel_playback(_safe_sink(sat.tts_sink))
                if sat.turn_active:
                    # Barge-in worker: flush the mic and drop in-flight ASR
                    # so our own speech captured mid-turn doesn't replay,
                    # mirroring a voice barge-in.
                    self.audio_capture.flush(target)
                    sat.drop_results_until = time.monotonic() + DROP_AFTER_CANCEL_S
            self._turn_arbiter.release(target)
        # Belt-and-suspenders for any out-of-band playback on the shared
        # session (greeting replay / warmup — not a satellite's own turn).
        if satellite_id is None or (
            sat is not None and sat.active_session is None and sat.tts_active.is_set()
        ):
            self.tts_session.stop()
        self._dispatch_event({"role": "stopped", "ts": time.time()})
        logger.info("Stop requested — standing down")

    def shutdown(self) -> None:
        """Stop active work and owned native subprocesses before process exit."""
        if engine := getattr(self, "_proactive_engine", None):
            engine.stop()
        self.request_stop()
        tts_mod = getattr(self, "_tts_module", None)
        if tts_mod is not None and hasattr(tts_mod, "shutdown"):
            tts_mod.shutdown()
        asr_worker = getattr(self.asr_pipe, "worker", None)
        if asr_worker is not None and hasattr(asr_worker, "close"):
            asr_worker.close()
        live_asr_worker = getattr(self.asr_pipe, "live_worker", None)
        if live_asr_worker is not None:
            live_asr_worker.close()
        cascade = getattr(self, "model_cascade", None)
        if cascade is not None:
            cascade.stop()
        process = getattr(cascade.local if cascade else self.slm_model, "_fulloch_local_process", None)
        if process is not None:
            from .slm import _stop_local_server

            _stop_local_server(process)
        self.audio_capture.stop()

    def _mark_turn_end(
        self, satellite_id: Optional[str], playback_end: Optional[float] = None
    ) -> None:
        """Record `satellite_id`'s turn-end time and open its wakeword-free
        follow-up window.

        `playback_end` is the estimated monotonic-clock time the TTS audio
        actually finishes playing on the browser (`speak_stream`'s return
        value). Generation can finish before playback does, so the follow-up
        window is armed from that estimate rather than generation completion.
        Without this, the follow-up window was armed (and
        could silently expire) while the reply was still audibly playing, so
        a user who replied the instant the voice stopped could still land
        outside the window. Falls back to now() when no estimate is available
        (e.g. no satellite connected).

        The recorder reads the armed window to accept short replies (which the
        full min-utterance length would otherwise drop); the transcriber gauges
        the window itself from the satellite's own `last_turn_end` against
        each utterance's onset. In satellite always-listen mode the recorder
        window is kept open indefinitely so short utterances are never dropped.
        """
        sat = self.satellites.get(satellite_id)
        if sat is None:
            return
        now = time.monotonic()
        sat.last_turn_end = max(now, playback_end) if playback_end is not None else now
        window = 3600.0 if sat.conversation_mode else self.follow_up_seconds
        if window > 0:
            # The recorder's short-utterance exemption must start only after
            # browser playback, matching the transcript-side onset gate below.
            self.audio_capture.arm_follow_up(sat, window, start_at=sat.last_turn_end)
            self._schedule_satellite_follow_up(sat, sat.last_turn_end, window)
        else:
            self._satellite_idle(sat)

    def _query_firewall_reject(
        self,
        sat: SatelliteSession,
        text_lower: str,
        user_prompt: str,
        wakeword_match: Optional[re.Match],
        *,
        provisional: bool = False,
        reply_to: str = "",
    ) -> Optional[str]:
        """Query-firewall screen for one transcript; None means "let it through".

        Outside Conversation mode, check that any wakeword is used as an
        address and that the request passes the speech and repetition screens.

        The repetition gate only counts *hard* endpoints: one utterance arrives
        as a rolling provisional and then again as its hard endpoint, so
        recording partials would double-count a single command and reject a
        legitimate second repetition.
        """
        if sat.conversation_mode:
            return None
        if wakeword_match is not None:
            if any(
                word not in FILLER_TOKENS and word not in _WAKE_GREETINGS
                for word in re.findall(r"\w+", text_lower[:wakeword_match.start()])
            ):
                return "wakeword embedded in other speech"
        reason = screen_query(user_prompt).reason
        if not reason and user_prompt and not self._has_voice_request_signal(user_prompt, reply_to):
            reason = "no clear question, instruction, or prompted reply"
        if not reason and not provisional and self._note_query_repeat(sat, user_prompt):
            reason = "same transcript repeated within the repeat window"
        # The multilingual command matcher is authoritative for recognized
        # instructions, even when the text screen finds no signal.
        return reason if reason and not self._catches_deterministic_command(sat, user_prompt) else None

    def _has_voice_request_signal(self, text: str, reply_to: str = "") -> bool:
        language = (self.asr_language or "").casefold().split("-")[0]
        return has_request_signal(
            text, reply_to=reply_to,
            allow_question_mark=language not in {"", "auto", "en", "eng", "english"},
        )

    def _fastpath_catch(self, sat: SatelliteSession, user_prompt: str):
        """Run the deterministic fast-path matcher on one prompt.

        Side-effect free: returns the matcher's emission (a dict) or the
        original string when nothing matched; dispatch happens elsewhere.
        Shared by the provisional-commit gate, the conversation-mode gate,
        the query firewall and the shared-mic recognition skip decision, so
        every one of them sees the exact same verdict for the same utterance.
        """
        matcher = getattr(self, "_hassil_fastpath", None)
        if matcher is not None:
            from core.satellite_context import current_satellite_ha_area
            from utils.intent_catch import catch_with_hassil

            area_token = current_satellite_ha_area.set(sat.ha_area)
            try:
                return catch_with_hassil(user_prompt, matcher, voice=True,
                                         context=sat.fastpath_light_context,
                                         ha_area=sat.ha_area)
            finally:
                current_satellite_ha_area.reset(area_token)
        return catchAll(user_prompt)

    def _catches_deterministic_command(self, sat: SatelliteSession, user_prompt: str) -> bool:
        """True when the regex/hassil fast-path resolves `user_prompt` to a command.

        Used as the query firewall's safety valve: the firewall screens with an
        English marker vocabulary, but the deterministic matcher is multilingual
        and is the authority on whether text is a recognised command. Matching
        is side-effect free (it returns a plan; dispatch happens elsewhere), so
        this is safe to call on the transcript hot path — and only runs when the
        firewall is about to reject, never on allowed transcripts.
        """
        text = (user_prompt or "").strip()
        if not text:
            return False
        try:
            caught = self._fastpath_catch(sat, text)
        except Exception:  # noqa: BLE001 — a matcher failure must never crash routing
            logger.warning("Query firewall deterministic catch failed", exc_info=True)
            return False
        return isinstance(caught, dict)

    # -- Phase 5: shared-microphone speaker recognition ------------------------

    def _speaker_snapshot_for_dispatch(
        self,
        sat: SatelliteSession,
        audio,
        user_prompt: str,
        *,
        provisional: bool,
        caught=None,
    ) -> Optional[np.ndarray]:
        """Bounded PCM copy for shared-microphone speaker recognition.

        Taken on the dispatch thread, *before* the turn is queued: the shared
        `_asr_audio` slot is overwritten by the next result, and
        conversation-mode dispatch fires from a settle timer afterwards — the
        worker must never fetch "latest audio". Live-ASR results carry their
        own capture-time PCM (`.pcm`); plain ndarray buffers are copied.

        Returns None — "do not recognise this turn" — when the satellite's
        switch is off, the audio is missing or too short to embed reliably,
        or the utterance is a deterministic fast-path command that executes
        without any personal memory. Long clips are truncated to the
        enrolment bound so the embedding cost stays fixed.
        """
        if not sat.recognise_speakers:
            return None
        if provisional:
            # Only speculation-safe deterministic commands commit early, and
            # those never touch a personal store.
            return None
        pcm = audio if isinstance(audio, np.ndarray) else getattr(audio, "pcm", None)
        if not isinstance(pcm, np.ndarray) or pcm.size == 0:
            return None
        seconds = pcm.size / float(SAMPLE_RATE)
        if seconds < SPEAKER_PCM_MIN_SECONDS:
            return None
        if seconds > SPEAKER_PCM_MAX_SECONDS:
            pcm = pcm[: int(SPEAKER_PCM_MAX_SECONDS * SAMPLE_RATE)]
        if caught is not None:
            deterministic = isinstance(caught, dict)
        else:
            deterministic = self._catches_deterministic_command(sat, user_prompt)
        if deterministic:
            return None
        return np.array(pcm, dtype=np.float32, copy=True, order="C")

    def _bind_voice_identity(self, sat: SatelliteSession, speaker_pcm) -> Optional[object]:
        """Bind this voice turn's household identity; return the reset token.

        Resolution order (Phase 5 decision table):

        1. A valid profile session captured at the WebSocket handshake wins —
           a personal browser microphone never needs matching, so recognition
           is skipped entirely and the session's own identity is bound.
        2. Otherwise, when the satellite's "Recognise speakers" switch is on
           and at least one profile consented, match the bounded PCM snapshot
           exactly once. The embedding runs on a helper thread under a hard
           wait bound (`SPEAKER_IDENTIFY_TIMEOUT_S`): a cold model import or
           a scoring failure degrades to a guest turn, never a stalled one,
           and a late result is dropped.
        3. No match, nobody identifiable, household mode off → stay unbound,
           i.e. the shared guest bucket with no personal memory.

        Returns the `current_user_identity` token for the caller's finally
        block, or None when nothing was bound.
        """
        from server.household import household_enabled, identity_for_session, identity_for_user

        if not household_enabled():
            return None

        # 1. Personal browser satellite with an unlocked profile session.
        if sat.profile_session_token:
            session_identity = identity_for_session(sat.profile_session_token)
            if session_identity is not None:
                from core.satellite_context import current_user_identity

                telemetry_event(
                    "speaker_identity", satellite_id=sat.id, outcome="session",
                    source=session_identity.source,
                )
                return current_user_identity.set(session_identity)

        # 2. Shared-microphone recognition from the dispatch-time snapshot.
        if speaker_pcm is None or not sat.recognise_speakers:
            return None
        from server.speaker_registry import get_registry

        registry = get_registry()
        if not registry.identifiable():
            # No consented, enrolled reference: never import the model.
            telemetry_event("speaker_identity", satellite_id=sat.id, outcome="no_enrolments")
            return None
        result: dict = {}
        started = time.monotonic()

        def _match() -> None:
            try:
                result["match"] = registry.identify(speaker_pcm)
            except Exception as e:  # noqa: BLE001 — recognition must never fail a turn
                result["error"] = e

        worker = threading.Thread(target=_match, daemon=True, name="speaker-identify")
        worker.start()
        worker.join(SPEAKER_IDENTIFY_TIMEOUT_S)
        latency_ms = round((time.monotonic() - started) * 1000, 1)
        if worker.is_alive():
            # Late result: the turn answers as a guest and the helper thread
            # (daemonic, holding no turn state) is left to finish and be GC'd.
            telemetry_event(
                "speaker_identity", satellite_id=sat.id, outcome="timeout",
                latency_ms=latency_ms,
            )
            return None
        match = result.get("match")
        if match is None:
            telemetry_event(
                "speaker_identity", satellite_id=sat.id,
                outcome="error" if "error" in result else "guest",
                latency_ms=latency_ms,
            )
            return None
        user_id, score = match
        identity = identity_for_user(user_id, source="voice")
        if identity is None:
            # Matched profile was disabled or deleted between match and bind.
            telemetry_event(
                "speaker_identity", satellite_id=sat.id, outcome="profile_gone",
                latency_ms=latency_ms,
            )
            return None
        # Consent may have been revoked while the match was running: a
        # revoked profile is excluded from matching immediately.
        from server.profile_store import get_profile

        profile = get_profile(user_id)
        if profile is None or not profile.enabled or not profile.allow_shared_mic or not profile.voice_ref:
            telemetry_event(
                "speaker_identity", satellite_id=sat.id, outcome="consent_revoked",
                latency_ms=latency_ms,
            )
            return None
        from core.satellite_context import current_user_identity

        telemetry_event(
            "speaker_identity", satellite_id=sat.id, outcome="matched",
            user_id=user_id, score=round(score, 3), latency_ms=latency_ms,
        )
        return current_user_identity.set(identity)

    def _note_query_repeat(self, sat: SatelliteSession, text: str) -> bool:
        """Record one screened transcript; True once it repeats (firewall R3).

        The tracker lives on the satellite, so one room's chatter never
        suppresses another room's identical command.
        """
        gate = getattr(sat, "query_repeat_gate", None)
        if gate is None:
            gate = RepeatGate()
            sat.query_repeat_gate = gate
        return gate.hit(text)

    def _is_context_echo(self, command: str) -> bool:
        """True if `command` is built solely from ASR context-bias tokens.

        The Qwen3-ASR context prompt biases the decoder toward the wakeword and
        `asr_context_terms`. Fed a few seconds of contentless voiced noise (a
        sigh or cough Silero scored as speech), the decoder regurgitates those
        bias words verbatim — e.g. "Atticus, <term>" from a cough. A genuine
        command always carries non-bias words, so a wakeword command made
        *entirely* of context tokens is treated as an echo hallucination and
        dropped. Works for any number of terms (single/multi-word): all are
        pooled into `_asr_context_tokens` at init.
        """
        if not self._asr_context_tokens:
            return False
        tokens = re.sub(r"[^\w\s]", "", command.lower()).split()
        return bool(tokens) and all(t in self._asr_context_tokens for t in tokens)

    def _verify_bare_wakeword(self, loudness_db, baseline_db) -> bool:
        """Guard a bare (command-less) wakeword against context-bias hallucination.

        A wakeword with no command is the shape the ASR decoder most readily
        invents from voiced non-speech (a cough/sigh/TV burst): the
        `asr_context_hint` prompt primes the wakeword spelling with nothing to
        anchor it. Two cheap checks gate opening the follow-up window on one:

        1. **Loudness** — a genuine wakeword spoken to the device sits above the
           background-speech baseline (the user is closer/louder than ambient
           media). A bare wakeword at or below baseline is almost certainly the
           room, so reject it for free. (In a quiet room the baseline floors low,
           so most utterances clear this and fall through to check 2.)
        2. **Unbiased re-transcribe** — re-run ASR on the same buffer with the
           context bias removed. If the wakeword no longer appears, the bias
           prompt fabricated it. Only runs when a bias is actually active
           (skipped for non-biasing backends / hint off), so the extra transcribe
           is paid rarely and during the natural pause after a bare wakeword.

        Returns True to proceed (genuine), False to drop.
        """
        # (1) Loudness gate — free, catches the loud-background case.
        if (
            loudness_db is not None
            and loudness_db < baseline_db + BARE_WAKEWORD_MIN_OVER_BASELINE_DB
        ):
            logger.info(
                f"Bare wakeword rejected (at/below background baseline: "
                f"{loudness_db:.1f} < {baseline_db:.1f} dBFS) — likely noise"
            )
            return False

        # (2) Unbiased re-transcribe — only meaningful when a context bias is
        # actually steering the decoder.
        supports_unbias = getattr(self.asr_pipe, "supports_context_unbias", None)
        if not isinstance(supports_unbias, bool):
            supports_unbias = bool(getattr(self.asr_pipe, "context", ""))
        if self.asr_context_hint and supports_unbias:
            buf = self._asr_audio.get("buf")
            if buf is not None and not self._wakeword_in_unbiased_pass(buf):
                logger.info(
                    "Bare wakeword rejected (absent in unbiased re-transcribe) — context-bias echo"
                )
                return False

        return True

    def _wakeword_in_unbiased_pass(self, buf) -> bool:
        """Re-transcribe `buf` with the ASR context bias dropped; True if the
        wakeword still appears.

        Tells a genuine bare wakeword from a bias-prompt hallucination: if the
        decoder only produced the wakeword because the "Technical terms" prompt
        steered it there, an unbiased pass over the same audio won't reproduce it.
        Best-effort — on any ASR error, assume genuine (True) so a transient
        failure never silently swallows real wakewords. Runs in the transcriber
        thread (the only caller of `self.asr_pipe`), so mutating `.context` here
        is safe.
        """
        pipe = self.asr_pipe
        saved = pipe.context
        try:
            pipe.context = ""
            results = pipe(buf, batch_size=1, generate_kwargs={"max_new_tokens": 256})
            # Backends normally return a list for a single buffer, but some
            # streaming wrappers return an iterator here. Verification must not
            # turn a false wakeword into a transcriber error.
            if not isinstance(results, (list, tuple)):
                results = list(results)
        except Exception:  # noqa: BLE001 — verification must never break routing
            logger.debug("Unbiased re-transcribe failed; assuming genuine", exc_info=True)
            return True
        finally:
            pipe.context = saved
        text = (results[0].get("text") if results else "") or ""
        appears = bool(self._wakeword_re.search(text.lower()))
        logger.debug(
            f"Unbiased re-transcribe: {text!r} (wakeword {'present' if appears else 'absent'})"
        )
        return appears

    def _is_self_echo(
        self, satellite_id: Optional[str], text_lower: str, short_only: bool = False
    ) -> bool:
        """True if `text_lower` looks like AEC residue of `satellite_id`'s own
        assistant voice.

        AEC suppresses the speaker-into-mic energy but isn't a phoneme filter,
        so ASR can still re-transcribe parts of the assistant's own answer —
        and if the answer happened to contain the wakeword (or a homophone),
        the assistant would interrupt itself. We sidestep that by checking
        whether the incoming utterance is mostly drawn from the words we just
        spoke *on this satellite*. Real user speech rarely overlaps the
        assistant's prior answer by more than half.
        """
        sat = self.satellites.get(satellite_id)
        spoken = sat.last_spoken_text if sat is not None else ""
        if not spoken:
            return False
        # Strip *all* non-word chars (punctuation and whitespace) from
        # both sides. Per-word substring match against the compacted
        # spoken side handles ASR concatenations like "1254" ↔ "12 54".
        spoken_norm = _NON_WORD_RE.sub("", spoken)
        words = [_NON_WORD_RE.sub("", w) for w in text_lower.split()]
        words = [w for w in words if w]
        while words and words[0] in _SELF_ECHO_PREFIX_TOKENS:
            words.pop(0)
        if not words:
            return False
        # In the follow-up window, only short utterances (≤ 3 words) are
        # plausibly AEC reverb; longer ones are deliberate user speech even
        # if their words happen to overlap the assistant's prior reply.
        if short_only and len(words) > 3:
            return False
        if len(words) == 1:
            # Single-word transcript — too short to score by overlap.
            # Treat as echo if the word (or the wakeword) appears in what
            # we just said. Catches single-letter residue like the "A"
            # tail of a spoken time ("...12:28 A M."). The wakeword check
            # runs against the un-stripped `spoken` so it still resolves
            # multi-word wakewords like "hey jarvis" (spoken_norm has no
            # whitespace, so a substring check there would always miss).
            return words[0] in spoken_norm or self._wakeword_re.search(spoken) is not None
        # AEC residue always starts from a fragment the assistant actually spoke.
        # If the first word isn't in the spoken text at all, this is user speech
        # anchored by their own word (e.g. "yes, save a recipe..." after the
        # assistant offered to save one) — not an echo.
        if words[0] not in spoken_norm:
            return False
        overlap = sum(1 for w in words if w in spoken_norm) / len(words)
        return overlap >= 0.6

    def _is_speaking(self, satellite_id: Optional[str]) -> bool:
        """True while `satellite_id`'s own turn is generating, or its TTS is
        still estimated to be playing on the browser.

        Judged purely against this satellite's own state — a turn on A never
        makes B read as "speaking". `last_turn_end` holds the *estimated*
        playback-end timestamp (see `_mark_turn_end`), not when generation
        handed off its last chunk — on fast (GPU) hardware, generation can
        finish handing chunks to the satellite sink well before the browser
        actually finishes playing them. Gating barge-in on `turn_active`
        alone leaves a dead zone between those two moments where the reply is
        still audibly playing but nothing treats it as interruptible:
        `turn_active` has already flipped False, and the follow-up window
        hasn't opened yet either (its own gate requires the elapsed time
        since `last_turn_end` to be *non-negative*). Checking `last_turn_end`
        here too closes that gap.
        """
        sat = self.satellites.get(satellite_id)
        if sat is None:
            return False
        return sat.turn_active or time.monotonic() < sat.last_turn_end

    def _check_barge_in(self, satellite_id: Optional[str], text_lower: str) -> bool:
        """Return True if `text_lower` should interrupt `satellite_id`'s own
        active turn."""
        if not self._is_speaking(satellite_id):
            return False
        if self._is_self_echo(satellite_id, text_lower):
            return False
        sat = self.satellites.get(satellite_id)
        if sat is not None and sat.conversation_mode:
            return bool(re.search(r"\w", text_lower))
        if self.barge_in == "off":
            return False
        return (
            self._barge_re.search(text_lower) is not None
            or _BARGE_STOP_RE.search(text_lower) is not None
        )

    def _is_bare_barge_wakeword(self, text_lower: str) -> bool:
        """True when a barge-in contains only the assistant's name."""
        stripped = text_lower.strip(_PROMPT_STRIP_CHARS)
        return (
            _BARGE_STOP_RE.search(stripped) is None
            and self._barge_re.fullmatch(stripped) is not None
        )

    def _verify_strict_barge_wakeword(
        self, text_lower: str, loudness_db, baseline_db: float
    ) -> bool:
        """Reject a strict wakeword barge-in fabricated by playback echo.

        Wakeword barge-in deliberately leaves the microphone live. A fast reply
        can therefore leave a short playback/AEC residue whose biased ASR result
        starts with the wakeword but has meaningless trailing text. Explicit stop
        commands bypass this check. Only matches of the configured idle
        wakeword pay for an unbiased re-transcribe.
        """
        if self._is_pure_stop(text_lower):
            return True
        if self._wakeword_re.search(text_lower) is None:
            return True
        return self._verify_bare_wakeword(loudness_db, baseline_db)

    def _is_pure_stop(self, text_lower: str) -> bool:
        """True if a barge-in utterance is *only* a stop/cancel command.

        A bare "stop" (or "Atticus, stop") means *terminate and stand down* —
        the user wants the assistant to cease entirely, not to acknowledge or
        wait for more. So we cancel the turn and return to idle without opening
        a follow-up window (the wakeword is required again). A redirect like
        "Atticus, stop — play jazz instead" carries a real command after the
        stop word, so it keeps the follow-up behaviour.

        We require a stop word to be present, then strip the wakeword/bare-name
        occurrences and the stop words themselves; if every remaining token is a
        greeting or innocuous filler (`_STOP_FILLER_TOKENS`), nothing meaningful
        was asked and it's a pure stop.
        """
        if _BARGE_STOP_RE.search(text_lower) is None:
            return False
        stripped = self._barge_re.sub(" ", text_lower)
        stripped = " ".join(re.sub(r"[^\w\s]", " ", stripped).split())
        stripped = _POLITE_STOP_PREFIX_RE.sub("", stripped)
        stripped = _BARGE_STOP_RE.sub(" ", stripped)
        return all(t in _WAKE_GREETINGS or t in _STOP_FILLER_TOKENS for t in stripped.split())

    def _is_follow_up_dismissal(self, text: str, spoken: str) -> bool:
        """Recognize complete dismissals, without swallowing corrections or answers."""
        stripped = self._barge_re.sub(" ", text.lower(), count=1)
        normalized = re.sub(r"[^\w\s]", "", stripped).strip()
        normalized = " ".join(normalized.split())
        if _FOLLOW_UP_DISMISSAL_RE.fullmatch(normalized):
            return True
        return normalized in {"no", "no thanks", "no thank you"} and bool(
            _DECLINED_OFFER_RE.search(spoken)
        )

    def _transcriber_thread(self):
        """ASR results → wakeword/intent/TTS. Owns model loading on first call."""
        try:
            self._load_models()
        except Exception as exc:  # noqa: BLE001 — surface any load failure to the UI
            _, detail = self._diagnose_failure(exc, spec=getattr(self, "_loading_backend", None))
            logger.exception("Model loading failed — switching to setup")
            self._enter_error_state(detail)
            return
        logger.info("Transcriber started")

        try:
            self._run_transcriber_loop()
        except Exception as exc:  # noqa: BLE001 — the ASR pipeline itself died
            _, detail = self._diagnose_failure(exc)
            logger.exception("Transcriber loop crashed — switching to setup")
            self._enter_error_state(detail)

    def _route_live_asr_events(self, worker) -> None:
        """Put Parakeet worker events onto the normal ASR routing queue.

        The result object is recognized by the Parakeet wrapper, so this keeps
        all existing wakeword/follow-up routing while avoiding endpoint rework.
        """
        while True:
            event = worker.get_event()
            if event is None:
                if getattr(worker, "_closed", None) is not None and worker._closed.is_set():
                    return
                continue
            if hasattr(event, "error"):
                self._note_runtime_error(event.error)
                return
            if not worker.is_current_result(event.item[4], event.result):
                continue
            item = list(event.item)
            item[0] = event.result
            item[3] = not event.final
            self.audio_capture._put_utterance(
                tuple(item),
                satellite_id=item[4],
                kind="live_final" if event.final else "live_partial",
                candidate=bool(item[7]) if len(item) > 7 else False,
                _live_result=True,
            )

    def _is_asr_candidate_current(
        self, satellite_id, generation, expires_at, wav_path, capture_id, early_verification
    ) -> bool:
        """Reject stale or expired wake work before it enters the ASR model."""
        sat = self.satellites.get(satellite_id)
        if sat is None or generation != sat.protocol_state_generation:
            self.audio_capture.mark_wakeword_wav(wav_path, accepted=False)
            telemetry_event(
                "asr_candidate_stale", satellite_id=satellite_id, capture_id=capture_id,
                reason="generation_changed",
            )
            return False
        if not isinstance(expires_at, (int, float)) or time.monotonic() >= expires_at:
            self.audio_capture.mark_wakeword_wav(wav_path, accepted=False)
            self.wakeword_metrics["rejected"] += 1
            telemetry_event(
                "asr_candidate_expired", satellite_id=satellite_id, capture_id=capture_id,
                reason="expired_before_inference",
            )
            kind = "wake_verification" if early_verification else "wake_candidate"
            self._on_asr_work_dropped(satellite_id, kind, True, "expired")
            return False
        return True

    def _run_transcriber_loop(self):
        """Drain the ASR pipeline, routing each utterance through a turn."""
        stream_args = (
            self.audio_capture.audio_queue,
            self._asr_onset,
            self._asr_loudness,
            self._asr_provisional,
            self._asr_audio,
            self._asr_satellite_id,
            self._asr_endpoint_wait,
            self._asr_wake_probe,
        )
        # Third-party/test ASR stream generators retain the original eight-arg
        # contract. The KWS metadata is optional for them, and available to the
        # bundled queue drainer without forcing a compatibility break.
        stream_params = inspect.signature(self.asr_stream_generator).parameters
        stream_kwargs = {}
        if "verification_context" in stream_params:
            stream_kwargs["verification_context"] = self._asr_verification_context
        if "learning_context" in stream_params:
            stream_kwargs["learning_context"] = self._learning_context
        if "kws_candidate_sink" in stream_params:
            stream_kwargs["kws_candidate_sink"] = self._asr_kws_candidate
        if "kws_wav_path_sink" in stream_params:
            stream_kwargs["kws_wav_path_sink"] = self._asr_kws_wav_path
        if "wake_generation_sink" in stream_params:
            stream_kwargs["wake_generation_sink"] = self._asr_wake_generation
        if "kws_early_verification_sink" in stream_params:
            stream_kwargs["kws_early_verification_sink"] = self._asr_kws_early_verification
        if "kws_capture_id_sink" in stream_params:
            stream_kwargs["kws_capture_id_sink"] = self._asr_kws_capture_id
        if "capture_id_sink" in stream_params:
            stream_kwargs["capture_id_sink"] = self._asr_capture_id
        if "candidate_expiration_sink" in stream_params:
            stream_kwargs["candidate_expiration_sink"] = self._asr_candidate_expiration
        if "guarded_pause_sink" in stream_params:
            stream_kwargs["guarded_pause_sink"] = self._asr_guarded_pause
        if "candidate_is_current" in stream_params:
            stream_kwargs["candidate_is_current"] = self._is_asr_candidate_current
        else:
            self._asr_capture_id["value"] = None
        for result in self.asr_pipe(
            self.asr_stream_generator(*stream_args, **stream_kwargs),
            batch_size=1,
            generate_kwargs={"max_new_tokens": 256},
        ):
            try:
                text = result.get("text", "").strip()
                # Which satellite recorded this utterance — set by the ASR
                # stream generator just before yielding it, so it's still
                # correct for this exact result. Resolved up front since
                # every gating check below (barge-in, follow-up, echo,
                # noise-baseline) is judged against this satellite's own
                # state, never another connected satellite's.
                turn_satellite_id = self._asr_satellite_id.get("id")
                sat = self.satellites.get(turn_satellite_id)
                if sat is None:
                    # The satellite disconnected between recording this
                    # utterance and it reaching the transcriber.
                    self.audio_capture.mark_wakeword_wav(
                        self._asr_kws_wav_path.get("path"), accepted=False
                    )
                    logger.debug(
                        "Dropping ASR result for disconnected satellite %s",
                        turn_satellite_id,
                    )
                    continue

                provisional = self._asr_provisional.get("flag", False)
                wake_probe = self._asr_wake_probe.get("flag", False)
                kws_early_verification = self._asr_kws_early_verification.get("flag", False)
                capture_id = self._asr_capture_id.get("value")
                audio = self._asr_audio.get("buf")
                audio_duration = round(float(audio.size) / 16000, 3) if isinstance(audio, np.ndarray) else None
                live_worker = self.audio_capture.live_asr_backend
                if getattr(audio, "generation", None) is not None and live_worker is not None:
                    if not live_worker.is_current_result(turn_satellite_id, audio):
                        logger.debug("Dropping retired live ASR result (%s)", turn_satellite_id)
                        continue

                # Capture identity, not rolling onset/text, makes execution
                # one-shot. Check before empty-text/noise/wake/cancel gates so a
                # filtered or missing final cannot leave the next command stuck.
                if capture_id is not None:
                    if capture_id <= sat.committed_capture_id:
                        logger.debug("Dropping committed capture %s (%s)", capture_id, turn_satellite_id)
                        continue
                if sat.learning_session:
                    if not provisional and not wake_probe and not sat.user_muted:
                        self.route_learning_transcript(sat, text, self._asr_onset.get("t", 0.0), capture_id)
                    continue
                if capture_id is None and sat.provisional_committed_onset > 0 and not (wake_probe or kws_early_verification):
                    # Compatibility for external ASR streams without identity.
                    onset = self._asr_onset.get("t", 0.0)
                    same_onset = abs(onset - sat.provisional_committed_onset) < 0.5
                    hard_text = re.sub(r"[^\w\s]", "", text.lower()).strip()
                    same_text = bool(
                        sat.provisional_committed_text
                        and hard_text.endswith(sat.provisional_committed_text)
                    )
                    if not provisional:
                        sat.provisional_committed_onset = 0.0
                        sat.provisional_committed_text = ""
                    if same_onset or (not provisional and same_text):
                        logger.debug("Dropping duplicate of committed soft endpoint capture=%s", capture_id)
                        continue

                wake_generation = self._asr_wake_generation.get("value")
                if wake_generation is not None and wake_generation != sat.protocol_state_generation:
                    self.audio_capture.mark_wakeword_wav(
                        self._asr_kws_wav_path.get("path"), accepted=False
                    )
                    logger.debug(
                        "Dropping expired wake verification result (%s)", turn_satellite_id
                    )
                    continue

                kws_candidate = self._asr_kws_candidate.get("flag", False)
                kws_capture_id = self._asr_kws_capture_id.get("value")
                kws_wav_path = self._asr_kws_wav_path.get("path")
                candidate_expiration = self._asr_candidate_expiration.get("value")
                if (kws_candidate and isinstance(candidate_expiration, (int, float))
                        and time.monotonic() >= candidate_expiration):
                    self.audio_capture.mark_wakeword_wav(kws_wav_path, accepted=False)
                    self.wakeword_metrics["rejected"] += 1
                    telemetry_event(
                        "asr_candidate_result_expired", satellite_id=turn_satellite_id,
                        capture_id=kws_capture_id, reason="expired_before_acceptance",
                    )
                    kind = "wake_verification" if kws_early_verification else "wake_candidate"
                    self._on_asr_work_dropped(turn_satellite_id, kind, True, "expired")
                    continue
                telemetry_event(
                    "asr_complete",
                    satellite_id=turn_satellite_id,
                    turn_id=sat.protocol_turn_id,
                    process_generation=getattr(self.slm_model, "_fulloch_process_generation", None),
                    capture_id=capture_id,
                    seconds=getattr(self.asr_pipe, "last_transcribe_seconds", None),
                    audio_seconds=round(float(audio.size) / 16000, 3)
                    if isinstance(audio, np.ndarray)
                    else None,
                    kws_candidate=kws_candidate,
                    provisional=provisional,
                    has_text=bool(text),
                )
                if kws_early_verification:
                    accepted = bool(text and self._wakeword_re.search(text.lower()))
                    self.audio_capture.mark_wakeword_wav(kws_wav_path, accepted=accepted)
                    if accepted and isinstance(kws_capture_id, int):
                        self.audio_capture.resolve_wakeword_candidate(sat, kws_capture_id, accepted)
                    if not accepted:
                        logger.info("Early wake verification inconclusive; awaiting final audio")
                    continue
                if not text:
                    if kws_candidate:
                        self.wakeword_metrics["rejected"] += 1
                        self.audio_capture.mark_wakeword_wav(kws_wav_path, accepted=False)
                    if not provisional:
                        self._reject_pending_satellite_wake(sat)
                    continue

                acoustic_wake_accepted = kws_candidate and not sat.conversation_mode and not self.verify_asr_wakeword
                if kws_candidate and not sat.conversation_mode:
                    # The recorder only tags an utterance after openWakeWord
                    # fires; this transcript used the normal ASR term context.
                    if self.verify_asr_wakeword and self._wakeword_re.search(text.lower()) is None:
                        if provisional:
                            logger.debug("Holding incomplete wakeword candidate until another transcript")
                            continue
                        self.wakeword_metrics["rejected"] += 1
                        self.audio_capture.mark_wakeword_wav(kws_wav_path, accepted=False)
                        logger.info("openWakeWord activation rejected by ASR")
                        telemetry_event(
                            "wakeword_rejected", satellite_id=turn_satellite_id,
                            turn_id=sat.protocol_turn_id, capture_id=capture_id,
                        )
                        self._reject_pending_satellite_wake(sat)
                        continue
                    self.wakeword_metrics["accepted"] += 1
                    self.audio_capture.mark_wakeword_wav(kws_wav_path, accepted=True)
                    telemetry_event(
                        "wakeword_accepted", satellite_id=turn_satellite_id,
                        turn_id=sat.protocol_turn_id, capture_id=capture_id,
                    )

                manual_onset = (
                    sat.manual_listen_deadline > 0
                    and sat.last_turn_end <= self._asr_onset.get("t", 0.0) < sat.manual_listen_deadline
                )
                onset_gap = self._asr_onset.get("t", 0.0) - sat.last_turn_end
                automatic_follow_up = sat.last_turn_end > 0 and 0 <= onset_gap < self.follow_up_seconds
                reply_to = sat.last_spoken_text if automatic_follow_up else ""
                if time.monotonic() < sat.drop_results_until and not manual_onset:
                    logger.debug("Dropping post-cancel ASR result")
                    continue

                # Drop known ASR noise hallucinations before any routing.
                # Enforcing English causes taps and ambient sounds to surface as
                # short filler tokens ("Yeah.", "Okay.") that would otherwise
                # trigger the follow-up window. Strip punctuation before matching
                # so "Yeah." and "yeah" both hit.
                _text_bare = re.sub(r"[^\w\s]", "", text.lower()).strip()
                prompted_ack = _text_bare in _VOICE_ACK_TOKENS and self._has_voice_request_signal(text, reply_to)
                follow_up_thanks = automatic_follow_up and not sat.conversation_mode and _text_bare in _FOLLOW_UP_THANKS
                if not sat.conversation_mode and _text_bare in _ASR_NOISE_TOKENS and not (
                    prompted_ack or follow_up_thanks
                ):
                    if not provisional:
                        self._reject_pending_satellite_wake(sat)
                    logger.debug("Dropped ASR noise token duration=%s capture=%s", audio_duration, capture_id)
                    continue

                # Context-prompt echo: the decoder occasionally regurgitates the
                # asr_context_hint scaffolding verbatim off non-speech
                # ("Technical terms: atticus, <garbage>"). That carries the
                # wakeword plus a non-term tail, so neither _is_context_echo nor
                # the bare-wakeword guard catches it — but the leading marker is
                # an unambiguous tell a user never utters. Drop the whole result.
                if (
                    not sat.conversation_mode and self._context_prompt_marker
                    and self._context_prompt_marker in text.lower()
                ):
                    if not provisional:
                        self._reject_pending_satellite_wake(sat)
                    logger.debug("Dropped context-prompt echo duration=%s capture=%s", audio_duration, capture_id)
                    continue

                if wake_probe:
                    # This is deliberately feedback-only. The final endpointed
                    # transcript remains responsible for accepting and routing
                    # the command, so an incomplete phrase cannot execute early.
                    wake_match = self._wakeword_re.search(text.lower())
                    probe_command = (
                        text[wake_match.end() :].strip(_PROMPT_STRIP_CHARS)
                        if wake_match is not None
                        else ""
                    )
                    if (
                        not sat.conversation_mode
                        and wake_match is not None
                        and not self._is_context_echo(probe_command)
                        and not self._is_speaking(turn_satellite_id)
                        and sat.protocol_turn_id is None
                    ):
                        self._begin_satellite_turn(sat)
                        self._set_pending_satellite_wake(sat)
                    continue

                # Provisional (soft-endpoint) snapshot of an unfinished
                # utterance. It may only *commit* a turn at the dispatch gate
                # below; the side-effecting special cases (stand-down, follow-up
                # open, baseline feed) all guard on `provisional` and drop it so
                # the real hard endpoint stays authoritative. Mid-turn a partial
                # is ignored outright — barge-in waits for the hard endpoint.
                if (
                    provisional
                    and sat.turn_active
                    and (
                        (not sat.conversation_mode and self.barge_in != "wakeword")
                        # A rolling Parakeet partial contains TTS until its hard
                        # endpoint. In conversation mode, wait for that endpoint
                        # before accepting an interruption; an explicit stop stays
                        # immediate.
                        or (sat.conversation_mode and _BARGE_STOP_RE.search(text) is None)
                    )
                ):
                    logger.debug("Ignoring provisional ASR during active turn duration=%s capture=%s",
                                 audio_duration, capture_id)
                    continue

                text_lower = text.lower()
                wakeword_match = self._wakeword_re.search(text_lower)
                wakeword_present = not sat.conversation_mode and (
                    wakeword_match is not None or acoustic_wake_accepted
                )
                pure_stop = self._is_pure_stop(text_lower)
                in_follow_up = False
                speaking = self._is_speaking(turn_satellite_id)

                address = wakeword_match
                if sat.conversation_mode and address is not None and (
                    text_lower[:address.start()].strip(_PROMPT_STRIP_CHARS)
                ):
                    # Conversation mode can strip an optional greeting, but
                    # a name inside the utterance is part of what was said.
                    address = None
                if address is None and speaking and not sat.conversation_mode:
                    address = self._barge_re.search(text_lower)
                prompt_start = address.end() if address is not None else 0
                if address is not None:
                    # Consume consecutive wakewords without treating later
                    # mentions of the name in the request as new activations.
                    for repeat in self._wakeword_re.finditer(text_lower, prompt_start):
                        if text_lower[prompt_start:repeat.start()].strip(_PROMPT_STRIP_CHARS):
                            break
                        prompt_start = repeat.end()
                user_prompt = text_lower[prompt_start:].strip(_PROMPT_STRIP_CHARS).replace('"', "")
                if sat.conversation_mode and not user_prompt and address is not None:
                    user_prompt = text_lower.strip(_PROMPT_STRIP_CHARS)

                # Tag every transcription with its dBFS volume and the current
                # background-speech baseline (logged for tuning; the baseline
                # also gates bare wakewords — see `_verify_bare_wakeword`). It is
                # fed only by *genuine background* — see
                # the background-suppression branch below, which is the single
                # feed site. Non-wakeword alone isn't enough: an accepted
                # follow-up is the user (loud, close) and our own TTS bleed
                # mid-turn is us, not the room — feeding either would poison the
                # "background is quieter than the user" estimate.
                loudness_db = self._asr_loudness.get("db")
                baseline_db = sat.noise_baseline.value()
                _vol = f"{loudness_db:.1f}" if loudness_db is not None else "n/a"
                logger.debug(
                    f"Transcribed: {text} [volume={_vol} dBFS, baseline={baseline_db:.1f} dBFS]"
                )

                if (
                    not sat.conversation_mode and not pure_stop
                    and (wakeword_present or address is not None)
                    and self._is_context_echo(user_prompt)
                ):
                    if not (provisional or speaking):
                        self._reject_pending_satellite_wake(sat)
                    logger.debug("Suppressed likely context-bias echo duration=%s capture=%s",
                                 audio_duration, capture_id)
                    continue

                if speaking:
                    # Mid-turn (or still-audibly-playing-back) transcriptions
                    # are only acted on as potential barge-ins; otherwise
                    # they're echo of our own voice (or cross-talk during SLM
                    # thinking) and must be ignored.
                    if not self._check_barge_in(turn_satellite_id, text_lower):
                        logger.debug("Suppressed mid-turn ASR without barge-in match duration=%s capture=%s",
                                     audio_duration, capture_id)
                        continue

                    if not sat.conversation_mode:
                        if not pure_stop and self._query_firewall_reject(
                            sat, text_lower, user_prompt, address, provisional=provisional,
                        ):
                            logger.debug("Query firewall ignored undirected speech during playback (%s)", sat.id)
                            continue
                        if not self._verify_strict_barge_wakeword(text_lower, loudness_db, baseline_db):
                            logger.info("Strict wakeword barge-in rejected as playback/context echo")
                            continue

                    logger.info(f"BARGE-IN: {text}")
                    bare_barge_wakeword = not sat.conversation_mode and self._is_bare_barge_wakeword(text_lower)
                    if not (user_prompt or bare_barge_wakeword or pure_stop):
                        continue
                    self._cancel_turn(turn_satellite_id)
                    # Buffer contains TTS-bleed accumulated during the
                    # cancelled turn; flush so the next user utterance is
                    # captured cleanly. Then open a short drop window so
                    # any ASR inference still finishing on contaminated
                    # audio gets discarded — without swallowing the user's
                    # real reply, which can't arrive for ≥1.5s.
                    if not bare_barge_wakeword:
                        self.audio_capture.flush(turn_satellite_id)
                        sat.drop_results_until = time.monotonic() + DROP_AFTER_CANCEL_S
                elif not wakeword_present:
                    # A bounded rolling partial eventually drops the opening
                    # wakeword. Its earlier partial already opened a tentative,
                    # capture-scoped turn; ignore tail-only snapshots until the
                    # full endpoint can verify or reject that wakeword.
                    if provisional and sat.protocol_wake_pending:
                        logger.debug("Holding live ASR tail after pending wake duration=%s capture=%s",
                                     audio_duration, capture_id)
                        continue
                    # Follow-up window: a brief grace period after TTS ends
                    # during which wakeword-free input is treated as a reply
                    # to the assistant's last answer. Measured from when this
                    # utterance's *speech began* (`_asr_onset`), not now — so
                    # the window means "started replying within N seconds",
                    # and a long answer isn't disqualified by its own length
                    # plus the silence-detection tail and ASR latency.
                    in_follow_up = automatic_follow_up or sat.conversation_mode or manual_onset
                    if not in_follow_up:
                        self._reject_pending_satellite_wake(sat)
                        # Genuine background: non-wakeword, not an accepted
                        # follow-up, and not mid-turn (that path is handled by
                        # the `turn_active` branch above). This is the only
                        # site that feeds the noise baseline — the room/TV
                        # talking to itself, which is exactly what we estimate.
                        # A provisional is not a final utterance — never feed it
                        # into the background-noise baseline estimate.
                        if loudness_db is not None and not provisional:
                            sat.noise_baseline.add(loudness_db)
                        logger.debug(
                            f"Suppressed (no wakeword, outside follow-up window "
                            f"[gap={onset_gap:.1f}s, window={self.follow_up_seconds:.0f}s]): {text!r}"
                        )
                        continue
                    if provisional and not (sat.conversation_mode or manual_onset):
                        # Wait for the whole wakeword-free reply. An early
                        # command-shaped fragment can turn into side talk.
                        continue
                if not speaking and (in_follow_up or automatic_follow_up or manual_onset):
                    # "No" in "know" is not an echo of a declined offer.
                    declines_offer = (
                        re.fullmatch(r"no[\s.!?,]*", text_lower)
                        and not re.search(r"\bno\b", sat.last_spoken_text, re.IGNORECASE)
                        and self._is_follow_up_dismissal(text_lower, sat.last_spoken_text)
                    )
                    if not declines_offer and self._is_self_echo(
                        turn_satellite_id,
                        text_lower,
                        # Conversation mode accepts wakeword-free input forever.
                        # Its live ASR can finish decoding a complete TTS sentence
                        # after playback ends, so do not exempt long echoes there.
                        short_only=not sat.conversation_mode,
                    ):
                        # Suppress brief AEC reverb after TTS ends (typically
                        # 1–3 word fragments). Longer utterances are user
                        # speech — even if the words overlap the assistant's
                        # reply (e.g. user picks an option Atticus just offered).
                        logger.debug("Suppressed follow-up echo duration=%s capture=%s",
                                     audio_duration, capture_id)
                        continue
                    if in_follow_up:
                        logger.info(f"FOLLOW-UP: {text}")

                if speaking:
                    if bare_barge_wakeword:
                        # A short barge-in capture can split "Atticus, stop"
                        # into separate ASR results. Stop TTS now, then keep the
                        # queued tail available as the follow-up command.
                        self._mark_turn_end(turn_satellite_id)
                        logger.info("Barge-in wakeword alone — awaiting follow-up")
                        continue
                    if pure_stop:
                        # Pure "stop"/"cancel": the turn is already cancelled.
                        # Stand down to idle — no follow-up window, no spoken
                        # acknowledgement. A bare stop is an instruction to
                        # cease entirely, not a preface to a new request, so the
                        # wakeword is required again before the next turn.
                        # Reset last_turn_end so `_is_speaking()` (and thus
                        # barge-in eligibility) doesn't keep reading True off
                        # a stale future playback-end estimate now that the
                        # audio has been force-cancelled — same as
                        # `request_stop()`.
                        sat.last_turn_end = 0.0
                        self._clear_pending_conversation_turn(sat)
                        self.audio_capture.clear_follow_up(sat)
                        self._satellite_idle(sat)
                        logger.info("Barge-in (pure stop) — standing down")
                        continue
                    # A completed non-stop barge-in is the user's replacement
                    # request. Keep processing its transcript below rather than
                    # making them repeat it in a follow-up window.
                    logger.info("Barge-in — dispatching replacement request")

                # Explicit "Atticus, stop" is a local control even when idle.
                # Dismissals need a completed transcript so "no ..." can still
                # become "no, use the kitchen lights".
                follow_up_context = in_follow_up or (
                    not speaking and (sat.conversation_mode or automatic_follow_up)
                )
                explicit_stop = wakeword_present and pure_stop and re.search(r"\bstop\b", text_lower)
                if explicit_stop or (follow_up_context and (
                    follow_up_thanks or pure_stop
                    or self._is_follow_up_dismissal(text_lower, sat.last_spoken_text)
                )):
                    if provisional:
                        continue
                    if capture_id is not None:
                        sat.committed_capture_id = max(sat.committed_capture_id, capture_id)
                        self.audio_capture.commit_capture(sat, capture_id)
                    sat.last_turn_end = 0.0
                    sat.manual_listen_deadline = 0.0
                    self._clear_pending_conversation_turn(sat)
                    self.audio_capture.clear_follow_up(sat)
                    self._satellite_idle(sat)
                    logger.info("Voice stop or dismissal — standing down")
                    continue

                if wakeword_present and wakeword_match is not None:
                    logger.debug(f"WAKEWORD: {text}")

                # A wake admits audio for transcription. The resulting
                # request still needs screening, including after a manual
                # listen or a wakeword-only follow-up.
                firewall_reject = None if speaking else self._query_firewall_reject(
                    sat, text_lower, user_prompt, address, provisional=provisional, reply_to=reply_to,
                )
                if firewall_reject is not None:
                    if provisional:
                        # A partial may still grow into a real command; only
                        # the hard endpoint is authoritative enough to act on.
                        logger.debug("Query firewall holding provisional (%s): %r",
                                     firewall_reject, text)
                        continue
                    logger.info("Query firewall dropped turn (%s): %r", firewall_reject, text)
                    if capture_id is not None:
                        sat.committed_capture_id = max(sat.committed_capture_id, capture_id)
                        self.audio_capture.commit_capture(sat, capture_id)
                    self._reject_pending_satellite_wake(sat)
                    sat.last_turn_end = 0.0
                    sat.manual_listen_deadline = 0.0
                    self._clear_pending_conversation_turn(sat)
                    self.audio_capture.clear_follow_up(sat)
                    self._satellite_idle(sat)
                    logger.info("Query firewall stand-down — wakeword required again")
                    continue

                # A soft endpoint is an in-progress transcript, not a turn
                # commit. Once it contains a credible wakeword, notify the
                # satellite immediately and keep the recorder buffer intact so
                # the hard endpoint can supply the complete command.
                started_in_follow_up = automatic_follow_up or sat.conversation_mode
                if (
                    provisional
                    and wakeword_present
                    and not speaking
                    and not started_in_follow_up
                    and not sat.protocol_wake_pending
                ):
                    self._begin_satellite_turn(sat)
                    self._set_pending_satellite_wake(sat)

                if not user_prompt:
                    # A provisional with no command yet (e.g. "Atticus…"
                    # mid-pause) must not open the follow-up window early; let
                    # the hard endpoint decide.
                    if provisional:
                        continue
                    if wakeword_present:
                        # A bare wakeword is the ASR's favourite context-bias
                        # hallucination (a cough decoded as "Atticus"). Gate
                        # it on loudness + an unbiased re-transcribe before
                        # opening the follow-up window; a rejected one is noise.
                        if not self._verify_bare_wakeword(loudness_db, baseline_db):
                            self._reject_pending_satellite_wake(sat)
                            continue
                        # Wakeword said alone (often to barge in and then
                        # pause before asking) — open the follow-up window
                        # from this moment so the next utterance is heard
                        # without re-saying the wakeword.
                        if sat.protocol_wake_pending:
                            self._clear_pending_satellite_wake(sat)
                        else:
                            self._begin_satellite_turn(sat)
                        self._mark_turn_end(turn_satellite_id)
                        logger.info("Wakeword alone — awaiting follow-up")
                    else:
                        logger.debug("Nothing in utterance")
                    continue

                # Early-commit gate: a provisional reaches here only as a genuine
                # wakeword/follow-up command. Commit the turn before the hard
                # endpoint only if the partial reads as a complete and
                # speculation-safe command (lights/time/etc.); otherwise drop it
                # and let the buffer grow to the hard endpoint, which re-runs
                # this path on the full utterance.
                if provisional:
                    matcher = getattr(self, "_hassil_fastpath", None)
                    caught = self._fastpath_catch(sat, user_prompt)
                    guarded_generation = self._asr_guarded_pause.get("flag")
                    endpointer = sat.vad_endpointer
                    guarded_pause = bool(
                        guarded_generation and endpointer is not None
                        and endpointer.soft_endpointed
                        and endpointer.soft_pause_generation == guarded_generation
                    )
                    voice_rules = getattr(matcher, "voice_fastpath", None) if matcher else None
                    if voice_rules and not guarded_pause and voice_rules.hold_partial(user_prompt):
                        logger.debug("Provisional held for possible area target continuation: %r", user_prompt)
                        continue
                    if not should_commit_provisional(user_prompt, caught, guarded_pause=guarded_pause):
                        logger.debug(f"Provisional held (awaiting hard endpoint): {user_prompt!r}")
                        continue
                    if capture_id is None:
                        self.audio_capture.flush(turn_satellite_id)
                        sat.drop_results_until = time.monotonic() + DROP_AFTER_CANCEL_S
                        sat.provisional_committed_onset = self._asr_onset.get("t", 0.0)
                        sat.provisional_committed_text = re.sub(
                            r"[^\w\s]", "", user_prompt.lower()
                        ).strip()
                    logger.info(f"Committing early on soft endpoint: {user_prompt!r}")

                if capture_id is not None:
                    # No satellite-wide flush/drop window: newer speech may
                    # already be queued and must remain eligible immediately.
                    # Retire hard commits too: a prioritised candidate final can
                    # overtake an older live partial still in the routing queue.
                    sat.committed_capture_id = max(sat.committed_capture_id, capture_id)
                    self.audio_capture.commit_capture(sat, capture_id)

                sat.manual_listen_deadline = 0.0
                # Snapshot the ASR latency of the utterance that triggered this
                # turn before later (echo/cross-talk) transcriptions overwrite it.
                stt_seconds = getattr(self.asr_pipe, "last_transcribe_seconds", None)
                # A2: how long the utterance sat queued after the recorder
                # detected its endpoint, before ASR dequeued it — and whether
                # this turn committed on the 500ms soft endpoint or the full
                # 1.5s hard endpoint (see A0). Both snapshotted here for the
                # same reason as stt_seconds above.
                endpoint_wait_seconds = self._asr_endpoint_wait.get("s")
                endpoint_kind = "soft" if provisional else "hard"
                # A soft wake probe already established the turn ID while the
                # recorder kept listening. Without one, the hard endpoint is
                # the first authoritative wakeword-acceptance point.
                if wakeword_present and not in_follow_up:
                    if sat.protocol_wake_pending:
                        self._clear_pending_satellite_wake(sat)
                    else:
                        self._begin_satellite_turn(sat)
                elif in_follow_up:
                    self._begin_satellite_follow_up_turn(sat)
                if sat.conversation_mode:
                    # Provisional actions have already passed the common safety
                    # gate. For a hard endpoint, independently match only known
                    # deterministic commands; free-form conversation still settles.
                    if not provisional:
                        caught = self._fastpath_catch(sat, user_prompt)
                    actions = caught.get("actions", []) if isinstance(caught, dict) else []
                    action = actions[0] if len(actions) == 1 else {}
                    immediate = action.get("intent") in {
                        "turn_on", "turn_off", "ha_set_brightness", "ha_set_color",
                        "ha_hassil_area", "ha_set_climate", "ha_open_cover", "ha_close_cover",
                        "ha_set_cover_position", "ha_volume_up", "ha_volume_down", "ha_volume_set",
                        "ha_mute", "pause", "resume", "skip", "previous", "get_current_time",
                        "get_weather_forecast", "get_exchange_rate", "get_timer_status",
                        "start_countdown", "cancel_timer", "play_song", "get_entities_in_area_state",
                    }
                    # Snapshot on this thread, before the settle timer: the
                    # shared `_asr_audio` slot and the live buffer are not
                    # valid "the next turn's audio" sources.
                    speaker_pcm = self._speaker_snapshot_for_dispatch(
                        sat, audio, user_prompt, provisional=provisional, caught=caught
                    )
                    if immediate:
                        self._clear_pending_conversation_turn(sat)
                        self._start_turn(
                            user_prompt, satellite_id=turn_satellite_id,
                            stt_seconds=stt_seconds, endpoint_wait_seconds=endpoint_wait_seconds,
                            endpoint_kind=endpoint_kind, speaker_pcm=speaker_pcm,
                        )
                    else:
                        self._satellite_thinking(sat)
                        self._queue_conversation_turn(
                            user_prompt,
                            turn_satellite_id,
                            stt_seconds=stt_seconds,
                            endpoint_wait_seconds=endpoint_wait_seconds,
                            endpoint_kind=endpoint_kind,
                            speaker_pcm=speaker_pcm,
                        )
                elif self.barge_in == "off":
                    speaker_pcm = self._speaker_snapshot_for_dispatch(
                        sat, audio, user_prompt, provisional=provisional
                    )
                    self._run_half_duplex(
                        user_prompt,
                        satellite_id=turn_satellite_id,
                        stt_seconds=stt_seconds,
                        endpoint_wait_seconds=endpoint_wait_seconds,
                        endpoint_kind=endpoint_kind,
                        speaker_pcm=speaker_pcm,
                    )
                else:
                    speaker_pcm = self._speaker_snapshot_for_dispatch(
                        sat, audio, user_prompt, provisional=provisional
                    )
                    self._start_turn(
                        user_prompt,
                        satellite_id=turn_satellite_id,
                        stt_seconds=stt_seconds,
                        endpoint_wait_seconds=endpoint_wait_seconds,
                        endpoint_kind=endpoint_kind,
                        speaker_pcm=speaker_pcm,
                    )

            except Exception as e:
                logger.error(f"Transcription error: {e}")
                self._note_runtime_error(e)

    def get_state(self) -> str:
        """Return the current assistant state: idle | thinking | speaking.

        Scans every satellite (plus the "dashboard-text" pseudo-session) —
        with only one turn normally active at a time (until Phase 3's
        arbiter), this reports the same thing the old single global flags
        did, just found by looking rather than read directly.
        """
        if any(s.tts_active.is_set() for s in self.satellites.values()):
            return "speaking"
        if any(s.turn_active or s.active_session is not None for s in self.satellites.values()):
            return "thinking"
        return "idle"

    def speak_proactive(
        self,
        text: str,
        alarm: bool = False,
        emit_event: bool = True,
        satellite_id: Optional[str] = None,
        follow_up: bool = False,
        requires_current_chat: bool = False,
    ) -> None:
        """Speak `text` through the cloned voice without a user turn.

        Waits for any in-progress voice turn (SLM + TTS) to fully complete
        before speaking. `_turn_lock` covers only the SLM phase; TTS runs
        without it, so we also spin on every satellite's `turn_active`
        (barge-in worker) and `tts_active` (half-duplex TTS) to avoid two
        audio streams overlapping. Mutes every satellite's mic for the
        duration. Blocks until playback finishes.

        `alarm=True` (timer completions) plays the pre-rendered alert tone
        immediately before the spoken text. `satellite_id` targets one connected
        voice satellite; an explicit target never falls back to another device.
        `follow_up` is only for proactive questions that expect an immediate
        spoken response, such as a completed deep-think report prompt.
        `requires_current_chat` ties a spoken prompt to the chat that requested it.
        """
        if getattr(self, "_learning_owner_id", None):
            # A lesson owns the voice, so this announcement cannot be spoken.
            # Record it as text instead of dropping it, so it stays readable
            # in the conversation after the lesson ends.
            if emit_event:
                cleaned = clean_for_tts(text)
                if cleaned:
                    self._emit_turn_event(
                        "assistant", cleaned, "proactive", satellite_id=satellite_id,
                    )
            return
        if not self.models_ready.wait(timeout=30):
            logger.warning("speak_proactive: models not ready")
            return
        deadline = time.monotonic() + 60.0
        while any(s.turn_active or s.tts_active.is_set() for s in self.satellites.values()):
            if time.monotonic() > deadline:
                logger.warning("speak_proactive: timed out waiting for active turn")
                break
            time.sleep(0.05)
        with self._turn_lock:
            if getattr(self, "_learning_owner_id", None):
                # Learning began while this announcement was waiting for the
                # voice; record the text the same way.
                if emit_event:
                    cleaned = clean_for_tts(text)
                    if cleaned:
                        self._emit_turn_event(
                            "assistant", cleaned, "proactive", satellite_id=satellite_id,
                        )
                return
            chat_id = current_conversation_id.get()
            if requires_current_chat and self._current_chat_id() != chat_id:
                return
            if satellite_id is None:
                proactive_sats = [
                    sat for sat in self.satellites.values() if sat.tts_sink is not None
                ]
            else:
                proactive_sat = self.satellites.get(satellite_id)
                if proactive_sat is None or proactive_sat.tts_sink is None:
                    logger.info(
                        "speak_proactive: target satellite %s is no longer connected", satellite_id
                    )
                    return
                proactive_sats = [proactive_sat]
            for s in self.satellites.values():
                s.transcribing = False
            if len(proactive_sats) == 1:
                self._turn_local.sink = _safe_sink(proactive_sats[0].tts_sink)
                self._turn_local.tts_active_event = proactive_sats[0].tts_active
            elif proactive_sats:
                self._turn_local.sink = _BroadcastSink(
                    [_safe_sink(sat.tts_sink) for sat in proactive_sats]
                )
                self._turn_local.tts_active_event = _BroadcastEvent(
                    [sat.tts_active for sat in proactive_sats]
                )
            else:
                self._turn_local.sink = None
                self._turn_local.tts_active_event = None
            session = TtsSession()
            playback_end = None
            for sat in proactive_sats:
                sat.active_session = session
            proactive_lifecycle_started = False
            try:
                cleaned = clean_for_tts(text)
                if not cleaned:
                    return
                if proactive_sats:
                    # Proactive speech is not a conversational reply: establish
                    # a short lifecycle turn which explicitly returns to idle
                    # after its final PCM frame instead of opening follow-up.
                    for sat in proactive_sats:
                        sat.protocol_state_generation += 1
                        if sat.protocol_follow_up_timer is not None:
                            sat.protocol_follow_up_timer.cancel()
                            sat.protocol_follow_up_timer = None
                        self.audio_capture.clear_follow_up(sat)
                        sat.protocol_turn_id = uuid.uuid4().hex
                        self._emit_satellite_state(sat.id, "thinking", turn_id=sat.protocol_turn_id)
                    proactive_lifecycle_started = True
                if alarm:
                    self._play_alarm_tone(session)
                if emit_event:
                    self._emit_turn_event(
                        "assistant",
                        cleaned,
                        "proactive",
                        satellite_id=satellite_id,
                    )
                playback_end = self.speak_stream(cleaned, self.voice_clone_prompt, session=session)
            finally:
                for sat in proactive_sats:
                    sat.active_session = None
                    if proactive_lifecycle_started:
                        if follow_up:
                            self._mark_turn_end(sat.id, playback_end)
                        else:
                            self._emit_satellite_stand_down_after_tts(sat)
                            sat.protocol_turn_id = None
                for s in self.satellites.values():
                    s.transcribing = True
                self._turn_local.sink = None
                self._turn_local.tts_active_event = None

    def speak_learning(self, text: str, language: str, satellite_id: str) -> bool:
        """Replay one learning bubble in its own language on its own stream.

        Learning sessions hold exclusive control of voice, so this bypasses
        `speak_proactive`'s learning guard and targets exactly one learning
        satellite. It blocks until playback finishes (or the stream is
        cancelled) and serialises with that satellite's in-flight tutor
        speech through the satellite's stream lock. Returns True once audio
        started; False when the backend, satellite, or text can't speak.
        """
        from core.learning_languages import speech_options

        voice = speech_options(self._tts_backend, language)
        if voice is None:
            return False
        sat = self.satellites.get(satellite_id)
        if sat is None or not sat.learning_session or sat.tts_sink is None:
            return False
        from core.text_utils import spoken_for_tts

        spoken = spoken_for_tts(text, language).strip()
        if not spoken:
            return False
        session = TtsSession()
        sat.active_session = session
        # Echo screening compares learner speech against what was last spoken
        # here, so a replayed bubble must register like tutor speech.
        sat.last_spoken_text = spoken.lower()
        started = None

        def first_audio():
            nonlocal started
            started = time.monotonic()

        playback_end = None
        try:
            with sat.tts_stream_lock:
                # Drop anything still playing on this stream so a replay never
                # overlaps the tail of the previous bubble.
                self._tts_module.force_cancel_playback(sat.tts_sink)
                playback_end = self._tts_module.speak_stream(
                    spoken, self.voice_clone_prompt, session=session,
                    sink=_safe_sink(sat.tts_sink), tts_active_event=sat.tts_active,
                    on_first_audio=first_audio, **voice,
                )
            if started is not None and not session.cancelled and playback_end is not None:
                sat.last_turn_end = max(started, sat.last_turn_end) + max(0, playback_end - started)
            return started is not None
        finally:
            sat.active_session = None

    def run(self):
        """Start the transcriber thread and block until Ctrl+C.

        Voice I/O is exclusively through the WebSocket satellite
        (`/ws/satellite`); the satellite recorder thread is started per
        session inside `connect_satellite`, so there's no per-process
        recorder thread here.
        """
        trans_thread = threading.Thread(target=self._transcriber_thread, daemon=True)
        trans_thread.start()

        logger.info("Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            logger.info("Stopping...")
            self.shutdown()
            trans_thread.join(timeout=2)
