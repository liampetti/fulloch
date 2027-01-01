"""Per-connection state for one browser or native satellite."""

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .noise_baseline import BackgroundNoiseBaseline
from .query_firewall import RepeatGate
from .tts_session import TtsSession

if TYPE_CHECKING:
    from .vad import VadEndpointer


@dataclass
class SatelliteSession:
    """Mutable state for one connected satellite (or the reserved
    `"dashboard-text"` pseudo-session `Assistant` uses for typed turns, which
    has no real audio — hence `chunk_q`/`tts_sink` defaulting to None).

    `tts_sink` carries tuples of the stable internal TTS sink contract:
    `("start", sample_rate)` -> `(np.float32_chunk, None)` ... -> `("end",)`
    or `("cancel",)`. The browser dashboard's `/ws/satellite` translator
    consumes it directly; the satellite-v2 protocol (Phase 5) translates the
    same contract into its own JSON event shape at the WS edge rather than
    inventing a second one.
    """

    id: str
    chunk_q: Optional["queue.Queue"] = None
    tts_sink: Optional["queue.Queue"] = None
    # TTS producers can run on agent, acknowledgement, and watchdog threads.
    # A transport stream's start/PCM/end markers must remain contiguous.
    tts_stream_lock: threading.RLock = field(default_factory=threading.RLock)
    control_sink: Optional["queue.Queue"] = None
    recorder_thread: Optional[threading.Thread] = None
    conversation_mode: bool = False
    browser_tab: str | None = None
    learning_session: str | None = None
    # A connection can enter Conversation mode before its WebSocket TTS sink is
    # attached. Deliver the listening acknowledgement once that route exists.
    conversation_listening_pending: bool = False

    # --- Turn / echo / follow-up / noise-baseline state ---------------------
    # A barge-in / follow-up / self-echo / noise-baseline decision for this
    # satellite is judged purely against its own history here, never another
    # connected satellite's. `_history` (the shared agent conversation memory)
    # stays global across every satellite — only this per-connection audio/
    # turn bookkeeping is per-satellite.
    turn_active: bool = False  # only meaningful in barge-in mode; see turn_thread
    turn_session: Optional[TtsSession] = None
    active_session: Optional[TtsSession] = None  # drives get_state(); None when idle
    turn_thread: Optional[threading.Thread] = None
    last_turn_end: float = 0.0
    fastpath_light_context: Optional[dict] = None
    pending_light_clarification: Optional[dict] = None
    last_spoken_text: str = ""  # self-echo suppression compares against this
    higgs_delivery: str = ""  # explicit active/follow-up delivery control (Higgs or Breeze syntax)
    tts_gain: float = 1.0  # per-turn output gain for explicit quiet/whisper requests
    drop_results_until: float = 0.0
    # Conversation mode waits briefly for competing speech to settle before
    # dispatching. Each new transcript replaces the pending request.
    pending_conversation_turn: Optional[threading.Timer] = None
    conversation_turn_generation: int = 0
    conversation_turn_lock: threading.Lock = field(default_factory=threading.Lock)
    follow_up_start: float = 0.0  # monotonic playback end
    follow_up_deadline: float = 0.0  # latest speech onset; 0.0 = window closed
    # A manual activation accepts one wakeword-free utterance even when normal
    # follow-ups are disabled. Judged against speech onset, not ASR completion.
    manual_listen_deadline: float = 0.0
    # Query-firewall repetition tracker (core/query_firewall.py RepeatGate).
    # Per-satellite on purpose: one room's repeated chatter must not suppress
    # another room's identical command. Created lazily by the Assistant.
    query_repeat_gate: Optional[RepeatGate] = None
    # Native satellite-v2 lifecycle. The ID remains stable through a
    # wake-word-free continuation and is cleared only when the window closes.
    protocol_turn_id: Optional[str] = None
    protocol_state_generation: int = 0
    protocol_follow_up_timer: Optional[threading.Timer] = None
    protocol_wake_timer: Optional[threading.Timer] = None
    # True after a soft-endpoint transcript matched the wakeword. The recorder
    # keeps collecting the same utterance; its hard endpoint either accepts
    # this turn ID or rejects the provisional match and returns to idle.
    protocol_wake_pending: bool = False
    noise_baseline: BackgroundNoiseBaseline = field(default_factory=BackgroundNoiseBaseline)
    # Per-satellite half-duplex self-mute (muted while *this* satellite's own
    # reply plays) — distinct from AudioCapture.mic_globally_enabled, the
    # HA-switch-facing "don't listen anywhere" override that ANDs with this.
    transcribing: bool = True
    # Dashboard-controlled listening pause. Unlike `transcribing`, this survives
    # half-duplex and TTS state transitions.
    user_muted: bool = False
    tts_active: threading.Event = field(default_factory=threading.Event)
    # Per-satellite streaming VAD endpointer (see core/vad.py:VadEndpointer) and
    # its soft-endpoint provisional-probe debounce. `VADIterator` advances its
    # model's LSTM state on every window, so a shared singleton across satellites
    # would corrupt every endpoint — each session gets its own instance, built
    # by `AudioCapture.satellite_recorder_thread` at recorder start. None when
    # VAD is unavailable/disabled (the RMS fallback is used instead).
    vad_endpointer: Optional["VadEndpointer"] = None
    soft_probe_emitted: bool = False
    guarded_soft_probe_emitted: bool = False
    # A single ASR snapshot sent after VAD speech onset. It may establish the
    # native lifecycle early, but never dispatches an incomplete command.
    early_wake_probe_started_at: float = 0.0
    early_wake_probe_emitted: bool = False
    # The recorder starts live Parakeet/Orukeet snapshots only after VAD detects
    # speech; idle browser PCM must never enter the live model buffer.
    live_asr_speech_active: bool = False
    # Recorder-owned, monotonically increasing identity of the buffered utterance.
    # Unlike a rolling partial's onset, this survives pauses and window trimming.
    audio_capture_id: int = 0
    # Transcriber-owned watermark. Retired captures stay retired even when their
    # final is empty, filtered, flushed, or never queued. New captures are larger.
    committed_capture_id: int = 0
    # Idle openWakeWord gate state. Recorder-thread owned and reset on disconnect
    # or when an endpoint completes.
    kws_pre_roll: list = field(default_factory=list)
    kws_verification_pre_roll: list = field(default_factory=list)
    kws_candidate: bool = False
    kws_capture_id: int = 0
    kws_verified: bool = False
    kws_verdict: Optional[tuple[int, bool]] = None
    kws_verdict_lock: threading.Lock = field(default_factory=threading.Lock)
    kws_pending_final: Optional[tuple] = None
    kws_score: float = 0.0
    kws_detected_at: float = 0.0
    kws_wav_path: Optional[str] = None
    # Audio received after an acoustic match while its short ASR verification is
    # pending. On rejection the recorder replays this bounded tail through KWS,
    # so a later real wakeword is not lost with the rejected capture.
    kws_post_candidate_tail: list = field(default_factory=list)
    # The acoustic gate only evaluates active VAD speech. This keeps room audio
    # from repeatedly triggering expensive ASR verification while idle.
    kws_speech_active: bool = False
    # Legacy fallback for ASR integrations without capture metadata.
    # Onset timestamp of a soft-endpoint provisional that was committed early.
    # The hard VAD endpoint fires ~200ms later for the same speech; without this
    # guard the duplicate transcription is treated as a barge-in and cancels the
    # turn that the soft endpoint just started. Checked in the transcriber loop:
    # if the hard endpoint's onset matches this, it's the same utterance — drop.
    # 0.0 = no committed provisional pending.
    provisional_committed_onset: float = 0.0
    # Text fallback for the duplicate guard: VAD/ASR timing can differ by more
    # than the onset tolerance after a soft endpoint has flushed the recorder.
    provisional_committed_text: str = ""

    # Household speaker recognition (Phase 5). Off by default per satellite:
    # the dashboard's "Recognise speakers" switch opts a shared microphone in,
    # and only profiles that explicitly allowed shared-mic use are ever
    # matched. A valid profile session on this connection wins over matching.
    recognise_speakers: bool = False
    # Profile-session token captured at the WebSocket handshake (browser
    # `/ws/satellite` only). The turn worker re-validates it per turn, so a
    # lock, PIN reset or disable mid-connection drops the session identity.
    profile_session_token: Optional[str] = None

    # Native-satellite metadata is optional for browser clients.
    label: Optional[str] = None  # human-readable ("kitchen"); #13/#14
    ha_area: Optional[str] = None  # HA area_id default for this satellite; #14
    # Display name for ha_area, as resolved client-side from GET /ha/areas
    # (the browser one-time room-picker bubble) — the server only ever learns
    # the area_id from the `?area=` query param, and re-resolving it to a name
    # server-side isn't worth a second HA round-trip. Used as the
    # `satellite_label` fallback in `Assistant._emit_turn_event`/
    # `_emit_agent_event` so a browser satellite that picked a room gets the
    # same "location" pill a labelled native satellite gets, without
    # conflating the two concepts in `label` itself.
    ha_area_name: Optional[str] = None
    server_vad: bool = True  # False => client pre-endpoints audio; #12
    auth_token: Optional[str] = None  # satellite-v2 identity token; #12
    device_id: Optional[str] = None  # stable satellite-v2 device identity
    connected_at: float = field(default_factory=time.time)
    device_info: dict[str, str | int | bool] = field(default_factory=dict)  # public display metadata only
