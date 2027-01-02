"""Configuration schema, wizard presets, and settings-form metadata."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Apply modes.
HOT = "hot"  # can take effect without a restart
RESTART = "restart"  # read once at startup; needs a restart to apply

# UI groups (render order).
GROUPS = (
    "General",
    "Voice",
    "Satellites",
    "Endpointing",
    "Dashboard",
    "Household",
    "Home Assistant",
    "Notes",
    "Information Search",
    "Thinking",
    "Proactive",
    "Finance",
    "Obsidian",
    "Language Learning",
)


@dataclass(frozen=True)
class Field:
    section: str  # top-level YAML block ("general", "home_assistant", ...)
    name: str  # key within the section
    type: str  # "str" | "bool" | "int" | "float" | "enum" | "list"
    group: str
    default: Any = None
    help: str = ""
    choices: tuple = ()  # for type == "enum"
    apply: str = RESTART

    @property
    def path(self) -> str:
        return f"{self.section}.{self.name}"

    def to_dict(self) -> dict:
        return {
            "section": self.section,
            "name": self.name,
            "path": self.path,
            "type": self.type,
            "group": self.group,
            "default": self.default,
            "help": self.help,
            "choices": list(self.choices),
            "apply": self.apply,
        }


# Every config.yml key. Order within a group is the render order.
SCHEMA: tuple = (
    # --- General -----------------------------------------------------------
    Field(
        "general",
        "wakeword",
        "str",
        "General",
        "atticus",
        "Activation phrase (case-insensitive, multi-word ok). Also the "
        "fallback if wakeword_pattern fails to compile.",
    ),
    Field(
        "general",
        "wakeword_pattern",
        "str",
        "General",
        None,
        "Optional case-insensitive regex override to tolerate ASR variants. "
        "Leave blank to auto-build a tolerant matcher from the wakeword.",
    ),
    Field(
        "general",
        "asr_language",
        "str",
        "General",
        None,
        "Optional single-language transcription override. Leave blank for "
        "automatic detection where supported. Cohere defaults to English for commands under four seconds. "
        "This is independent of intent languages and requires a restart.",
    ),
    Field(
        "general",
        "intent_languages",
        "list",
        "General",
        ["en"],
        "Languages to use for Home Assistant intent matching.",
        apply=HOT,
    ),
    Field(
        "general",
        "log_level",
        "enum",
        "General",
        "info",
        "Logging verbosity (debug = verbose project logs).",
        choices=("debug", "info", "warning", "error"),
        apply=HOT,
    ),
    Field(
        "general",
        "persistent_logging_enabled",
        "bool",
        "General",
        False,
        "Save application and local llama-server logs under data/logs/. Off by default; "
        "container stdout/stderr logging remains enabled. A restart is required.",
    ),
    Field(
        "general",
        "telemetry_enabled",
        "bool",
        "General",
        False,
        "Write local, content-free performance events to data/logs/telemetry.jsonl. "
        "Off by default; a restart is required.",
    ),
    Field(
        "general",
        "save_wakeword_wavs",
        "bool",
        "General",
        False,
        "Save paired early-verification and final openWakeWord WAV files under "
        "data/logs/wake_wavs/. Matching filename prefixes identify the same capture; "
        "accepted/rejected labels describe each ASR pass. Contains microphone audio; off by default.",
    ),
    Field(
        "general",
        "asr_context_hint",
        "bool",
        "General",
        True,
        "Bias ASR toward your wakeword spelling. Qwen uses a decoder prompt; "
        "Parakeet/Orukeet boost configured context phrases in NeMo's decoder.",
    ),
    Field(
        "general",
        "asr_context_terms",
        "list",
        "General",
        None,
        "Extra proper nouns/names that get mistranscribed (max 10). With "
        "Parakeet/Orukeet, these enable NeMo decoder phrase boosting.",
    ),
    # --- Thinking ----------------------------------------------------------
    Field(
        "thinking",
        "server_slots",
        "enum",
        "Thinking",
        1,
        "Local llama-server slots: 1 runs queued deliberate work while Fulloch is idle; "
        "2 reserves a foreground and background slot. A restart is required.",
        choices=(1, 2),
    ),
    Field(
        "finance",
        "watchlist",
        "list",
        "Finance",
        None,
        "Stock symbols to include in finance briefings (for example, AAPL:NASDAQ). Exchange-first symbols are also accepted. Requires a SerpApi key; restart required.",
    ),
    # --- Voice -------------------------------------------------------------
    Field(
        "general", "tts_language", "enum", "Voice", "english",
        "Pretrained TTS language weights, used only by supported models. Restart required.",
        choices=("english", "french", "german", "italian", "portuguese", "spanish", "dutch", "chinese", "hindi", "egyptian", "wolof"),
    ),
    Field(
        "general",
        "voice_clone",
        "str",
        "Voice",
        "atticus",
        "Voice. For Qwen or Pocket TTS: a data/voices/<name> clone. For Kokoro: a "
        "built-in voice name (e.g. af_heart).",
    ),
    Field(
        "general",
        "tts_speed",
        "float",
        "Voice",
        1.0,
        "Speech rate multiplier (>1 faster, <1 slower; ~0.5-2.0). Kokoro only "
        "— Qwen and Pocket TTS have no speed control; set their pace via the voice-clone "
        "reference recording.",
        apply=HOT,
    ),
    Field(
        "general",
        "whisper_gain",
        "float",
        "Voice",
        0.30,
        "Output volume for explicit whisper/quiet requests (0.0 silent to 1.0 normal). "
        "Default: 0.30.",
        apply=HOT,
    ),
    Field(
        "general",
        "personality",
        "enum",
        "Voice",
        "balanced",
        "Conversational personality for every language and TTS model.",
        choices=("balanced", "playful", "calm", "wry", "custom"),
    ),
    Field(
        "general",
        "personality_custom",
        "str",
        "Voice",
        "",
        "Custom conversational personality, used only when personality is custom.",
    ),
    Field(
        "general",
        "barge_in",
        "enum",
        "Voice",
        "wakeword",
        "'off' (half-duplex) or 'wakeword' (interrupt mid-response).",
        choices=("off", "wakeword"),
        apply=HOT,
    ),
    Field(
        "general",
        "conversation_mode_default",
        "bool",
        "Voice",
        False,
        "Let the first connected voice satellite enter exclusive Conversation mode. "
        "It disconnects other satellites, keeps the mic live during replies, and skips the wakeword.",
        apply=HOT,
    ),
    Field(
        "general",
        "max_voice_satellites",
        "int",
        "Voice",
        6,
        "Maximum connected voice satellites. Each has its own VAD and optional wake-word state; reduce on low-RAM hosts.",
    ),
    Field(
        "general",
        "follow_up_time",
        "str",
        "Voice",
        "5s",
        "Wakeword-free reply window after TTS ('0s' to disable), for "
        "back-and-forth in quiet rooms.",
        apply=HOT,
    ),
    # --- Satellites --------------------------------------------------------
    Field(
        "satellite",
        "uplink_channels",
        "enum",
        "Satellites",
        1,
        "Preferred maximum AEC output channels for native satellites. One channel preserves the existing mono uplink.",
        choices=(1, 2),
    ),
    Field(
        "satellite",
        "dual_mic_processing",
        "enum",
        "Satellites",
        "best_channel",
        "Server processing for a negotiated two-channel uplink. Select one echo-cancelled channel for each utterance.",
        choices=("best_channel",),
    ),
    # --- Endpointing -------------------------------------------------------
    Field(
        "general",
        "use_vad",
        "bool",
        "Endpointing",
        True,
        "Endpoint on Silero speech probability rather than mic energy — "
        "robust in noisy rooms; drops coughs/taps before ASR.",
        apply=HOT,
    ),
    Field(
        "general",
        "barge_in_threshold_dbfs",
        "float",
        "Endpointing",
        -48,
        "Silence floor while speaking, in dBFS. Lower improves barge-in; "
        "raise if the assistant interrupts itself.",
        apply=HOT,
    ),
    Field(
        "general",
        "vad_threshold",
        "float",
        "Endpointing",
        0.6,
        "Probability (0..1) above which a window counts as voice. Raise "
        "toward 0.7 in noisy rooms; lower for quiet/soft speech.",
        apply=HOT,
    ),
    Field(
        "general",
        "vad_endpoint_silence_ms",
        "int",
        "Endpointing",
        1500,
        "Low-probability duration before end-of-speech is declared.",
        apply=HOT,
    ),
    Field(
        "general",
        "vad_min_speech_ms",
        "int",
        "Endpointing",
        300,
        "Minimum voiced duration to filter coughs and taps. Follow-ups and "
        "acoustic wake candidates awaiting ASR verification are exempt.",
        apply=HOT,
    ),
    Field(
        "general",
        "vad_soft_endpoint_silence_ms",
        "int",
        "Endpointing",
        100,
        "Early-commit pause: a complete + speculation-safe command acts "
        "before the full endpoint, cutting latency. 0 disables.",
        apply=HOT,
    ),
    # --- Dashboard ---------------------------------------------------------
    Field(
        "general",
        "dashboard_theme",
        "enum",
        "Dashboard",
        "auto",
        "Dashboard colour scheme. 'auto' follows the browser or operating system preference.",
        choices=("auto", "dark", "light"),
        apply=HOT,
    ),
    Field(
        "general",
        "dashboard_show_turn_details",
        "bool",
        "Dashboard",
        False,
        "Expand agent-loop and inference details for every dashboard turn by default.",
        apply=HOT,
    ),
    Field(
        "general",
        "dashboard_port",
        "int",
        "Dashboard",
        8765,
        "Web dashboard port. Required to reach the settings console.",
    ),
    Field(
        "general",
        "dashboard_host",
        "str",
        "Dashboard",
        "127.0.0.1",
        "Bind address. '127.0.0.1' = local only; '0.0.0.0' exposes it to "
        "your network (set a dashboard password via the setup wizard first).",
    ),
    Field(
        "general",
        "dashboard_discovery_url",
        "str",
        "Dashboard",
        None,
        "Override the automatically advertised LAN IP and port with a client-facing dashboard URL.",
    ),
    Field(
        "general",
        "integration_api_enabled",
        "bool",
        "Dashboard",
        True,
        "Run the token-authenticated plain-HTTP API used by the Home Assistant integration.",
    ),
    Field(
        "general",
        "integration_api_port",
        "int",
        "Dashboard",
        8766,
        "Plain-HTTP Home Assistant integration API port. Uses dashboard_host as its bind address.",
    ),
    Field(
        "general",
        "dashboard_ssl_certfile",
        "str",
        "Dashboard",
        None,
        "Optional HTTPS cert path (both cert + key required, or TLS is "
        "skipped). In Docker the files must live under ./data.",
    ),
    Field(
        "general",
        "dashboard_ssl_keyfile",
        "str",
        "Dashboard",
        None,
        "Optional HTTPS key path (pairs with dashboard_ssl_certfile).",
    ),
    Field(
        "general",
        "timezone",
        "str",
        "General",
        None,
        "IANA timezone name (e.g. 'Australia/Sydney'). Seeded from the browser "
        "during initial setup; change it here to update the household timezone.",
        apply=HOT,
    ),
    # --- Home Assistant ----------------------------------------------------
    Field(
        "home_assistant",
        "url",
        "str",
        "Home Assistant",
        None,
        "Home Assistant base URL, e.g. http://192.168.1.50:8123.",
    ),
    Field(
        "home_assistant",
        "ca_cert",
        "str",
        "Home Assistant",
        None,
        "Optional path to a PEM CA certificate or bundle for verifying Home Assistant HTTPS. "
        "The file must be accessible to Fulloch; restart after changing it.",
    ),
    Field(
        "home_assistant", "timeout", "int", "Home Assistant", 10, "HTTP request timeout in seconds."
    ),
    Field(
        "home_assistant",
        "music_entity",
        "str",
        "Home Assistant",
        None,
        "Optional default Music Assistant player name or entity ID.",
        apply=HOT,
    ),
    Field(
        "home_assistant", "music_everywhere", "str", "Home Assistant", None,
        "Music Assistant player or synchronized group for 'everywhere'.",
        apply=HOT,
    ),
    Field(
        "home_assistant", "music_explicit_only", "str", "Home Assistant", None,
        "Comma-separated Music Assistant entity IDs that must be requested by name.",
        apply=HOT,
    ),
    Field(
        "home_assistant",
        "todo_entity",
        "str",
        "Home Assistant",
        None,
        "HA todo list for voice items. Auto-detected if blank.",
    ),
    Field(
        "home_assistant",
        "calendar",
        "str",
        "Home Assistant",
        None,
        "HA calendar Fulloch reads/writes reminders to (e.g. 'Fulloch').",
    ),
    Field(
        "home_assistant",
        "reminder_poll",
        "bool",
        "Home Assistant",
        True,
        "Poll the reminder calendar every 60s and speak upcoming events. "
        "Disable if a HA automation calls fulloch.speak instead.",
    ),
    # --- Notes -------------------------------------------------------------
    Field(
        "notes",
        "path",
        "str",
        "Notes",
        "./data/notes",
        "Where Fulloch stores normal Markdown notes and fulloch_facts.md. This can be an Obsidian vault; it remains the notes location when the plugin is disconnected.",
    ),
    Field(
        "notes",
        "daily_subdir",
        "str",
        "Notes",
        "daily",
        "Subfolder for daily-journal notes (YYYY-MM-DD.md).",
    ),
    # --- Obsidian plugin bridge --------------------------------------------
    Field(
        "obsidian",
        "path_translation",
        "dict",
        "Obsidian",
        {},
        "Map of host-prefix → container-prefix for vault paths reported by "
        "the Obsidian plugin. The plugin runs on the host, so it sends paths "
        "like '/Users/example/Documents/MyVault' — under Docker that path is "
        "invisible to Fulloch unless the same folder is bind-mounted into "
        "the container. Set this when running Fulloch in Docker: e.g. "
        "{'/Users/example': '/vault'} maps the host path to '/vault/...' "
        "inside the container. README has a docker run template that "
        "includes the matching -v mount.",
    ),
    Field(
        "obsidian",
        "allow_edit_delete",
        "bool",
        "Obsidian",
        False,
        "Allow explicit voice insertion, rename, and deletion of the active Obsidian note. Off by default.",
    ),
    # --- Search ------------------------------------------------------------
    Field(
        "search",
        "searxng_url",
        "str",
        "Information Search",
        None,
        "SearXNG search endpoint. Leave blank to disable SearXNG.",
    ),
    Field(
        "serpapi", "enabled", "bool", "Information Search", True,
        "Use SerpApi when a key is configured. Restart required after changing this setting.",
    ),
    # --- Language Learning -------------------------------------------------
    Field(
        "language_learning", "enabled", "bool", "Language Learning", False,
        "Enable the Learn sidebar and language practice sessions. A restart is required.",
    ),
    # --- Proactive ----------------------------------------------------------
    Field(
        "proactive", "turn_context", "bool", "Proactive", True,
        "Quick per-turn recall of your notes, calendar and todo list into the "
        "agent prompt, so answers can use your history without you repeating "
        "it. Bounded and cached; off disables recall entirely.",
        apply=HOT,
    ),
    Field(
        "proactive", "turn_context_max_chars", "int", "Proactive", 700,
        "Maximum characters of recalled context injected per turn (clamped 200-2000).",
        apply=HOT,
    ),
    Field(
        "proactive", "min_relevance", "float", "Proactive", 0.55,
        "Minimum semantic similarity or keyword coverage for retrieved context (0–1). Higher is stricter.",
        apply=HOT,
    ),
    Field(
        "proactive", "min_confidence", "float", "Proactive", 0.80,
        "Minimum confidence and usefulness for an investigation card (0–1). Suggested facts require at least 0.90.",
        apply=HOT,
    ),
    Field(
        "proactive", "suggest_facts", "bool", "Proactive", True,
        "Allow idle investigations to propose personal facts for review in Insights.",
        apply=HOT,
    ),
    Field(
        "proactive", "enabled", "bool", "Proactive", True,
        "Preemptive investigation: while the house is idle, Fulloch wakes at "
        "randomised intervals, checks your entity history, notes, "
        "conversations and saved checks in full, and files what it finds as "
        "suggestion cards in the Insights inbox. It never acts without your "
        "confirm, and stays dormant while your model is remote unless "
        "allow_remote_model opts in. A restart is required.",
    ),
    Field(
        "proactive", "investigate_min_hours", "int", "Proactive", 6,
        "Minimum hours between general investigations, randomised up to 1.5x "
        "this value (clamped 1-72). Saved checks have their own intervals.",
        apply=HOT,
    ),
    Field(
        "proactive", "max_runs_per_day", "int", "Proactive", 4,
        "Daily run budget across all profiles and saved checks (1-12). "
        "When above one, a slot is reserved for general discovery. Resets on restart.",
        apply=HOT,
    ),
    Field(
        "proactive", "quiet_hours", "str", "Proactive", "23:00-07:00",
        "Local-time window when the engine never runs (HH:MM-HH:MM; may wrap "
        "midnight).",
        apply=HOT,
    ),
    Field(
        "proactive", "allow_web", "bool", "Proactive", True,
        "Allow proactive Deep Think reports to use web sources (SearXNG or "
        "SerpApi, whichever is configured) and enable external monitoring. "
        "Set false to keep every investigation on this machine. Each saved "
        "external query also needs approval in Insights → Saved checks.",
        apply=HOT,
    ),
    Field(
        "proactive", "allow_remote_model", "bool", "Proactive", False,
        "Allow proactive investigations, saved checks and the Deep Think "
        "reports they queue to run on a remote or capable model tier. Keep "
        "false to keep all background work on this machine.",
        apply=HOT,
    ),
    Field(
        "proactive", "auto_deep_think", "bool", "Proactive", True,
        "Findings may queue a read-only Deep Think report; the finished "
        "report links from the card instead of a second card appearing.",
        apply=HOT,
    ),
    Field(
        "proactive", "create_automations", "bool", "Proactive", False,
        "Allow reviewed automations, scripts and scenes to be installed in "
        "Home Assistant via its admin UI endpoints. Fulloch checks the saved "
        "configuration. If installation is uncertain, inspect HA before retrying.",
        apply=HOT,
    ),
    Field(
        "proactive", "announce_enabled", "bool", "Proactive", True,
        "Offer new insight cards by voice. When off, insights are only "
        "collected in the Insights panel; announce_max sets the daily count "
        "and announce_window the hours they may be spoken.",
        apply=HOT,
    ),
    Field(
        "proactive", "announce_max", "int", "Proactive", 2,
        "Randomised voice check-ins per day about unread cards "
        "(0 = cards only).",
        apply=HOT,
    ),
    Field(
        "proactive", "announce_window", "str", "Proactive", "08:00-21:00",
        "Local-time window for voice check-ins (HH:MM-HH:MM).",
        apply=HOT,
    ),
    Field(
        "proactive", "max_cards", "int", "Proactive", 40,
        "Notification store trim limit — most cards kept (clamped 5-500).",
        apply=HOT,
    ),
    Field(
        "proactive", "retain_days", "int", "Proactive", 14,
        "Notification store retention — cards older than this are dropped "
        "(clamped 1-365).",
        apply=HOT,
    ),
    # --- Household (multi-user profiles) -------------------------------------
    Field(
        "household", "enabled", "bool", "Household", False,
        "Enable household profiles: each person gets a display name, a "
        "six-digit PIN, a private notes vault with their own facts, and "
        "their own chat history. Requires a dashboard password. Enabling it "
        "keeps your existing notes and chat history as the general household "
        "store for everyone not signed in — optionally claim them as one "
        "person's private vault afterwards. A restart is required.",
    ),
)


def field_for(path: str) -> Optional[Field]:
    """Return the Field for a dotted 'section.name' path, or None."""
    for f in SCHEMA:
        if f.path == path:
            return f
    return None


def schema_as_dicts() -> list:
    """Schema serialized for the UI (one dict per field, in render order)."""
    return [f.to_dict() for f in SCHEMA]


# --- Wakeword presets -------------------------------------------------------
# The bundled Atticus model uses a hand-tuned ASR-tolerant regex. A custom
# free-text wakeword can optionally use a user-supplied openWakeWord model, or
# fall back to ASR-only detection.
@dataclass(frozen=True)
class WakewordPreset:
    id: str
    label: str
    wakeword: str
    pattern: str
    model: str
    recommended: bool = False
    threshold: float = 0.5
    smoothing_frames: int = 1
    cooldown_ms: int = 1500


WAKEWORD_PRESETS: tuple = (
    WakewordPreset(
        "atticus",
        "Atticus",
        "atticus",
        r"\b(?:[ao][dtl]{1,2}i?c\W*u[sz]|anikas|anakin|anne\s+case|addiciss)\b",
        model="data/models/wakeword/atticus_v0.9.onnx",
        recommended=True,
        threshold=0.875,
        smoothing_frames=3,
    ),
    WakewordPreset(
        "alexa", "Alexa", "alexa", r"\balexa\b",
        model="third_party/openwakeword-models/alexa_v0.1.onnx",
    ),
    WakewordPreset(
        "hey_jarvis", "Hey Jarvis", "hey jarvis", r"\b(?:hey|hay|hi)\W+jarvi[sz]\b",
        model="third_party/openwakeword-models/hey_jarvis_v0.1.onnx",
    ),
)


def wakeword_presets_as_dicts() -> list:
    return [
        {
            "id": p.id,
            "label": p.label,
            "wakeword": p.wakeword,
            "pattern": p.pattern,
            "model": p.model,
            "model_options": [{"path": p.model, "label": p.label + (" (Recommended)" if p.recommended else "")}],
            "threshold": p.threshold,
            "smoothing_frames": p.smoothing_frames,
            "cooldown_ms": p.cooldown_ms,
            "recommended": p.recommended,
            "license": "CC BY-NC-SA 4.0 (non-commercial)" if p.id in {"alexa", "hey_jarvis"} else "",
        }
        for p in WAKEWORD_PRESETS
    ]


# --- Tier presets -----------------------------------------------------------
# Front-and-centre wizard choices, mapped to a `models:` block.
@dataclass(frozen=True)
class TierPreset:
    id: str
    label: str
    blurb: str
    models: dict
    recommended: bool = False
    vram_class_gb: int = 0


# Ready-made backend stacks offered by the wizard. Hardware-anchored tiers:
# each tier is named for the VRAM class it needs.
TIER_PRESETS: tuple = (
    TierPreset(
        "max",
        "Max — 32 GB VRAM",
        "Qwen4 35B-A3B (Q4) with automatic GPU/CPU placement, plus Qwen3 ASR and "
        "Qwen3 TTS. For a 32 GB GPU (RTX 5090 or equivalent).",
        {
            "asr": {"backend": "qwen"},
            "tts": {"backend": "qwen"},
            "llm": {"backend": "local", "local_model": "qwen4", "mtp": True},
        },
        vram_class_gb=32,
    ),
    TierPreset(
        "pro",
        "Pro — 16 GB VRAM",
        "The recommended GPU stack: Ornith 1.5 9B on the GPU, plus Qwen3 ASR and "
        "Qwen3 TTS. Fast and high quality. Needs 16 GB VRAM (RTX 4080 / "
        "5060 Ti 16GB or equivalent).",
        {
            "asr": {"backend": "qwen"},
            "tts": {"backend": "qwen"},
            "llm": {"backend": "local", "local_model": "ornith", "mtp": True},
        },
        recommended=True,
        vram_class_gb=16,
    ),
    TierPreset(
        "premium",
        "Premium — 12 GB VRAM",
        "The balanced GPU stack: Ornith 1.5 9B on the GPU, with Cohere Transcribe 2 ASR and "
        "Pocket TTS PyTorch on the GPU. Good quality at 12 GB VRAM (RTX 3060 or "
        "equivalent).",
        {
            "asr": {"backend": "cohere"},
            "tts": {"backend": "pocket-tts-pytorch"},
            "llm": {"backend": "local", "local_model": "ornith", "mtp": True},
        },
        vram_class_gb=12,
    ),
    TierPreset(
        "economy",
        "Economy — 8 GB VRAM",
        "The budget GPU stack: Ornith 1.5 9B on the GPU, with Moonshine ASR and "
        "Kokoro TTS on the CPU. Fits 8 GB VRAM (RTX 4060 or equivalent).",
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "local", "local_model": "ornith", "mtp": True},
        },
        vram_class_gb=8,
    ),
    TierPreset(
        "lite",
        "Lite — no GPU required",
        "Runs entirely on the CPU — no GPU, no network. Laya semantic + regex "
        "command routing, Moonshine ASR, and Kokoro TTS.",
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "laya"},
        },
    ),
)


def tier_presets_as_dicts() -> list:
    return [
        {
            "id": t.id,
            "label": t.label,
            "blurb": t.blurb,
            "models": t.models,
            "recommended": t.recommended,
            "vram_class_gb": t.vram_class_gb,
        }
        for t in TIER_PRESETS
    ]


def discover_obsidian_vaults() -> list[dict]:
    """Return up to 5 Obsidian vault candidates on the local filesystem.

    Scans standard locations (`~/Documents`, `~/Obsidian`, `~/.config/obsidian`)
    and returns directories containing a `.obsidian/` subfolder. Best-effort —
    a fresh machine may return an empty list, in which case the user types
    the path manually.

    Under Docker, the in-container home is usually empty — but the user
    typically bind-mounts a vault at some container path of their choosing
    (there's no fixed convention), so besides the usual host locations we
    also scan every top-level directory, skipping standard system paths
    that never hold a vault.
    """
    home = Path(os.path.expanduser("~"))
    candidates: list[dict] = []
    seen: set[str] = set()
    roots = [home / "Documents", home / "Obsidian", home / ".config" / "obsidian"]

    _SKIP_TOP_LEVEL = {
        "proc",
        "sys",
        "dev",
        "run",
        "boot",
        "lib",
        "lib64",
        "bin",
        "sbin",
        "usr",
        "etc",
        "tmp",
        "root",
        "var",
    }
    try:
        for entry in sorted(Path("/").iterdir()):
            if entry.name not in _SKIP_TOP_LEVEL and entry.is_dir() and not entry.is_symlink():
                roots.append(entry)
    except OSError:
        pass

    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob(".obsidian"):
            if path.is_dir():
                vault = path.parent
                key = str(vault)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({"path": key, "name": vault.name})
                if len(candidates) >= 5:
                    return candidates
    return candidates
