"""Preemptive investigation engine — Fulloch's background curiosity.

The engine wakes at randomised intervals while the house is idle, samples a
deliberately generic seed prompt plus a handful of data directions, and
investigates using only the read-only tools it has been allowed. A supported
finding can become a notification *card* in the dashboard inbox — a suggestion,
never an action. World-changing behaviour still waits for the user's
explicit confirm (Phase 2 routes / Phase 4 spoken path).

Privacy is structural, not behavioural:

* the engine stays dormant while the model that would serve it is remote,
  unless the user opts in with ``proactive.allow_remote_model: true``,
* the tool allow-list is curated and read-only — web tools are never
  included, so the investigation itself cannot leave the machine,
* Deep Think jobs queued from findings may use the configured web search
  (SearXNG/SerpApi) unless the user set ``proactive.allow_web: false``,
* findings and evidence are validated, bounded, and stored locally.

Every run checks all registered data directions — the engine never samples
a random subset — and records what it checked so Insights can explain a
quiet result instead of silently finding nothing.

House rule: the model owns understanding and selection; Python owns
enforcement, limits, verification and lifecycle. Every model output is
schema-constrained *and* re-validated here; one invalid finding drops the
whole run rather than shipping half-trusted payloads.
"""

import json
import logging
import random
import re
import threading
import time
from collections import Counter, deque
from datetime import datetime, timedelta

from utils import local_time, prompts

from . import fact_suggestions, proposals, relevance
from .home_data import CHART_ARTIFACT_TYPES, HOME_DATA_TOOLS
from .telemetry import event as telemetry_event

logger = logging.getLogger("fulloch.proactive")

# The curated, read-only allow-list. The Home Assistant half is the same set
# Deep Think's home mode researches with (core.home_data), so both household
# paths check the same data; the rest are already registered by the normal
# tool loader when their subsystem is configured. The engine intersects with
# what is actually registered at run time and never adds tools of its own.
# Web tools are deliberately absent: investigations stay local.
INVESTIGATION_TOOLS = frozenset(HOME_DATA_TOOLS) | {
    "search_notes",
    "whats_on",
    "get_todo_items",
    "get_conversation_history",
}

# -- hard caps ----------------------------------------------------------------
MAX_TOOL_CALLS = 10
OBSERVATION_CHARS = 3500
RUN_BUDGET_S = 240.0          # wall time for one investigation, tool loop included
STEP_MAX_TOKENS = 400
FINDINGS_MAX_TOKENS = 900
STEP_GENERATION_TIMEOUT_S = 120.0
FINDINGS_GENERATION_TIMEOUT_S = 180.0
MAX_FINDINGS = 3
# The card actions a model may offer; the engine rebuilds the actual card
# actions itself, so an invented name is sanitised away, never fatal.
_CARD_ACTIONS = ("read_aloud", "dismiss", "run_deep_think")
MAX_CARDS_PER_DAY = 2
COOLDOWN_DAYS = 7             # same fingerprint inside this window = one card
GATE_RECHECK_S = 600.0        # re-check gates every 10 min while blocked
JITTER_FRACTION = 0.5         # gap = min_hours * (1 + uniform(0, jitter))
# Deterministic facts-review nudge (no model involvement): part of every
# investigation run, at most one card per week, filed only when saved facts
# need attention — something expiring soon, or the prompt block near its cap.
FACTS_REVIEW_COOLDOWN_DAYS = 7
FACTS_REVIEW_EXPIRY_DAYS = 14


def _clean_str(value, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def _bounded_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return float(value)


def _chart_for(finding: dict, evidence: list[dict], charts):
    """Pick the chart artifact matching this finding's cited entity, if any.

    A finding may only show a timeline when the evidence it was grounded in
    actually names that entity, so an unrelated chart never rides along.
    """
    if not charts:
        return None
    cited = " ".join(
        [finding.get("topic", ""), finding.get("summary", ""),
         *(item.get("detail", "") for item in evidence)]
    ).casefold()
    for artifact in charts:
        title = str(artifact.get("title") or "").casefold()
        if len(title) >= 3 and title in cited:
            return artifact
    return None


def validate_findings(value: object) -> list[dict] | None:
    """Validate the model's findings payload; None drops the whole run.

    Strict on purpose, like ``idle_summaries.validate_summary``: one malformed
    finding rejects everything, because a half-trusted investigation is worse
    than none.
    """
    validated, _ = _validate_findings(value)
    return validated


def _validate_findings(value: object) -> tuple[list[dict] | None, str]:
    """Same contract as ``validate_findings``, plus why a payload was rejected.

    The reason reaches the log and the run record, so a dropped run can be
    diagnosed without reproducing the model's generation.
    """
    if not isinstance(value, dict) or set(value) != {"findings"}:
        return None, "payload is not an object with exactly a 'findings' key"
    items = value["findings"]
    if not isinstance(items, list):
        return None, "'findings' is not a list"
    if len(items) > MAX_FINDINGS:
        return None, f"payload has more than {MAX_FINDINGS} findings"
    required = {"topic", "summary", "why_now", "confidence", "relevance",
                "evidence", "card", "deep_think"}
    out: list[dict] = []
    for index, item in enumerate(items):
        at = f"finding {index}"
        if not isinstance(item, dict):
            return None, f"{at} is not an object"
        missing = required - set(item)
        if missing:
            return None, f"{at}: missing {', '.join(sorted(missing))}"
        extra = set(item) - required
        if extra:
            return None, f"{at}: unexpected {', '.join(sorted(extra))}"
        topic = _clean_str(item["topic"], 120)
        summary = _clean_str(item["summary"], 500)
        if not topic:
            return None, f"{at}: empty topic"
        if not summary:
            return None, f"{at}: empty summary"
        why_now = _clean_str(item["why_now"], 300)
        confidence = _bounded_float(item["confidence"])
        usefulness = _bounded_float(item["relevance"])
        if confidence is None:
            return None, f"{at}: confidence is not a number in [0, 1]"
        if usefulness is None:
            return None, f"{at}: relevance is not a number in [0, 1]"
        evidence = item["evidence"]
        if not isinstance(evidence, list):
            return None, f"{at}: evidence is not a list"
        if len(evidence) > 6:
            return None, f"{at}: more than 6 evidence quotes"
        cleaned_evidence = []
        for entry in evidence:
            text = _clean_str(entry, 240)
            if not text:
                return None, f"{at}: empty evidence quote"
            cleaned_evidence.append(text)
        card = item["card"]
        if card is not None:
            if not isinstance(card, dict):
                return None, f"{at}: card is not an object"
            if set(card) - {"until", "proposal"} != {"kind", "title", "actions"}:
                return None, f"{at}: card must carry kind, title and actions (plus optional until/proposal)"
            kind = card["kind"]
            title = _clean_str(card["title"], 160)
            actions = card["actions"]
            # Proactive cards can only carry actions the engine can payload
            # safely; richer world-changers stay user-driven from a fuller card.
            if kind not in ("insight", "automation_suggestion", "event", "fact_suggestion"):
                return None, f"{at}: card kind {kind!r} is not one of the allowed kinds"
            if not title:
                return None, f"{at}: card title is empty"
            # The engine builds card actions itself (read_aloud, dismiss, plus
            # context-driven ones); the model's list never reaches the card.
            # A model that invents an action name — as the 9B serving tier did
            # on 30/12 — must not cost a fully grounded run, so keep the
            # allowed subset instead of rejecting the payload.
            if not isinstance(actions, list):
                actions = []
            actions = list(dict.fromkeys(
                a for a in actions if isinstance(a, str) and a in _CARD_ACTIONS
            ))[:3]
            until = card.get("until")
            if kind == "fact_suggestion":
                if not fact_suggestions.valid_text(item["summary"]) or item["deep_think"] is not None:
                    return None, f"{at}: fact_suggestion requires a valid summary and no deep_think"
                if until is not None:
                    try:
                        until = datetime.strptime(until, "%Y-%m-%d").date().isoformat()
                    except (TypeError, ValueError):
                        return None, f"{at}: card until is not a YYYY-MM-DD date"
            elif until is not None:
                return None, f"{at}: only fact_suggestion cards may carry until"
            proposal = card.get("proposal")
            card = {"kind": kind, "title": title, "actions": list(dict.fromkeys(actions))}
            if proposal is not None and kind != "fact_suggestion":
                card["proposal"] = proposal
            if until:
                card["until"] = until
        deep = item["deep_think"]
        if deep is not None:
            deep = _clean_str(deep, 300)
            if not deep:
                return None, f"{at}: empty deep_think"
        out.append({
            "topic": topic,
            "summary": summary,
            "why_now": why_now,
            "confidence": confidence,
            "relevance": usefulness,
            "evidence": cleaned_evidence,
            "card": card,
            "deep_think": deep or None,
        })
    return out, ""


_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "description": "Exact tool name to call next."},
        "args": {
            "type": "object", "description": "Only the selected tool's keyword arguments.",
            "properties": {
                "query": {"type": "string"}, "entity": {"type": "string"},
                "day": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
            },
        },
        "done": {"type": "boolean", "description": "True when investigation is complete."},
    },
}

# The first reply of a run must actually investigate. A schema with no
# required fields lets small models answer {"done": true} (or even {})
# without looking at anything — the 30/12 runs ended before they began.
# Enforcing "tool" at the grammar level makes that answer impossible; the
# permissive schema takes over once at least one observation exists.
_STEP_SCHEMA_FORCED = {**_STEP_SCHEMA, "required": ["tool"]}

_FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "summary": {"type": "string"},
                    "why_now": {"type": "string"},
                    "confidence": {"type": "number"},
                    "relevance": {"type": "number"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "card": {
                        "anyOf": [
                            {"type": "null"},
                            {
                                "type": "object",
                                "properties": {
                                    "kind": {"type": "string"},
                                    "proposal": {"anyOf": [{"type": "null"}, proposals.PROPOSAL_SCHEMA]},
                                    "title": {"type": "string"},
                                    "actions": {"type": "array", "items": {"type": "string"}},
                                    "until": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                },
                                "required": ["kind", "title", "actions"],
                            },
                        ],
                    },
                    "deep_think": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": ["topic", "summary", "why_now", "confidence", "relevance", "evidence", "card", "deep_think"],
            },
        },
    },
    "required": ["findings"],
}

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: object) -> dict | None:
    """Parse one JSON object from a model reply, tolerating fences/preambles."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    match = _JSON_BLOCK.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


def _preview(text: object, limit: int = 300) -> str:
    """Single-line excerpt of a model reply, for logs and run records."""
    return " ".join(str(text).split())[:limit]


def in_time_window(now: datetime, spec: str) -> bool:
    """True when `now` falls inside an 'HH:MM-HH:MM' window (may wrap midnight)."""
    window = parse_time_window(spec)
    if window is None:
        return False
    start, end = window
    current = now.hour * 60 + now.minute
    if start <= end:
        return start <= current < end
    return current >= start or current < end


def parse_time_window(spec: str) -> tuple[int, int] | None:
    """The 'HH:MM-HH:MM' window as minute-of-day bounds, or None if invalid."""
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", spec or "")
    if not match or int(match[2]) >= 60 or int(match[4]) >= 60:
        return None
    start = int(match[1]) * 60 + int(match[2])
    end = int(match[3]) * 60 + int(match[4])
    if start >= 24 * 60 or end > 24 * 60:
        return None
    return start, end


def assistant_is_busy(assistant) -> bool:
    """True when a foreground turn, a live satellite or a Deep Think job owns
    the assistant — proactive work must never fight any of them."""
    arbiter = getattr(assistant, "_turn_arbiter", None)
    if arbiter is not None and getattr(arbiter, "owner", None) is not None:
        return True
    if any(
        getattr(s, "turn_active", False) or getattr(s, "active_session", None) is not None
        for s in getattr(assistant, "satellites", {}).values()
    ):
        return True
    jobs = getattr(assistant, "thinking_jobs", None)
    if jobs is not None:
        try:
            if jobs.active() is not None:
                return True
        except Exception:
            pass
    return False


def investigations_enabled(config: dict) -> bool:
    """Default to enabled everywhere; respect explicit opt-outs.

    Insights are not tied to Home Assistant: a run needs at least one
    registered read-only tool (notes, saved conversations or HA), which
    the ``no_tools`` gate already enforces.
    """
    settings = config.get("proactive", {})
    return isinstance(settings, dict) and settings.get("enabled", True) is True


def web_allowed() -> bool:
    """Whether proactive work may use web sources (default: yes unless opted out).

    Configured search backends (SearXNG via ``search.searxng_url`` or
    SerpApi via the credential) serve proactive Deep Think reports unless
    ``proactive.allow_web: false`` keeps everything on the machine.
    """
    try:
        from tools._config import config

        raw = config.get("proactive")
        if not isinstance(raw, dict):
            return True
        value = raw.get("allow_web", True)
        if isinstance(value, str):
            # A YAML string "false"/"no"/"off" must still opt out, matching
            # the loose truthiness rules the rest of the config uses.
            return value.strip().casefold() not in {"false", "no", "off", "0"}
        return value is not False
    except Exception:
        return False


def remote_model_allowed() -> bool:
    """Whether proactive work may run on a remote or capable model tier.

    Privacy is structural and defaults to local: investigations, saved checks
    and the Deep Think reports they queue stay on this machine unless the
    user opts in with ``proactive.allow_remote_model: true``.
    """
    try:
        from tools._config import config

        raw = config.get("proactive")
        if not isinstance(raw, dict):
            return False
        value = raw.get("allow_remote_model", False)
        if isinstance(value, str):
            # A YAML string "true"/"yes"/"on" must still opt in, matching the
            # loose truthiness rules the rest of the config uses.
            return value.strip().casefold() in {"true", "yes", "on", "1"}
        return bool(value)
    except Exception:
        return False


def deep_think_is_local_only(job) -> bool:
    """True when a job's Deep Think report must stay on local/home tools only.

    Proactive investigations queue their own Deep Think jobs; those reports
    may use the configured web search unless ``proactive.allow_web: false``
    opts out — then the Reporter is restricted to its home-tool set
    (read-only).
    """
    if getattr(getattr(job, "snapshot", None), "origin_source", None) != "proactive":
        return False
    return not web_allowed()


def shared_household():
    from server.household import household_enabled

    from .satellite_context import current_user_identity

    return household_enabled() and not current_user_identity.get()


def scoped_tools(*, discovery=False):
    from server.household import household_enabled

    # General discovery always runs in the scheduler's shared context, even
    # when a personal dashboard requests its status.
    if (household_enabled() if discovery else shared_household()):
        return INVESTIGATION_TOOLS & {"get_home_overview", "get_energy_overview"}
    return INVESTIGATION_TOOLS


# Relevant read tools and HA domains/device classes for each investigation.
_TOPIC_SOURCES = {
    "energy": (("get_energy_overview", "get_entity_history"), ("sensor:energy", "sensor:power")),
    "climate": (("get_entity_history", "get_area_measurement_history"),
                ("domain:climate", "sensor:temperature", "sensor:humidity")),
    "lighting": (("get_home_overview", "get_entity_history", "list_entities_in_area"),
                 ("domain:light", "domain:switch", "domain:fan", "domain:vacuum", "domain:media_player")),
    "security": (("get_security_overview", "get_home_overview", "get_entity_history"),
                 ("domain:lock", "domain:cover", "binary_sensor:door", "binary_sensor:window", "binary_sensor:opening")),
    "calendar": (("whats_on",), ("domain:calendar",)),
    "todos": (("get_todo_items",), ("domain:todo",)),
    "vault": (("search_notes",), ()),
    "conversations": (("get_conversation_history",), ()),
}


def discovery_topics(available):
    """Match prompts to registered tools and HA's existing discovery cache."""
    from tools import ha_client

    capabilities = ha_client._ENTITY_CAPABILITIES
    denied = ha_client.get_denylist()
    topics = {}
    for topic, (tools, categories) in _TOPIC_SOURCES.items():
        sources = [name for name in tools if name in available]
        if not sources:
            continue
        entities = set().union(*(capabilities.get(key, ()) for key in categories)) - denied
        # An empty cache means discovery hasn't completed. Let the overview
        # tools initialise it rather than requesting a second HA inventory.
        if capabilities and categories and not entities:
            continue
        topics[topic] = (sources, sorted(entities))
    return topics


class ProactiveEngine:
    """Daemon scheduler + investigator. One instance per Assistant."""

    def __init__(self, assistant, *, rng: random.Random | None = None):
        self._assistant = assistant
        self._stop = threading.Event()
        self._rng = rng or random.Random()
        self._thread: threading.Thread | None = None
        self._schedule = threading.Condition()
        self._pending = False
        self._running = False
        self._last_run = None
        self._next_run = None
        self._runs_today = 0
        self._run_date = local_time.today().isoformat()
        self._discovery_date = ""
        # Deterministic rotation index for seeds/lookbacks and the visible
        # run record shown in Insights, so every run is explainable.
        self._run_count = 0
        self._recent_runs: deque = deque(maxlen=8)

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self.reschedule()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="proactive-engine")
        self._thread.start()

    def stop(self) -> None:
        with self._schedule:
            self._stop.set()
            self._schedule.notify()

    def reschedule(self):
        with self._schedule:
            self._next_run = time.monotonic() + self._next_gap_s()
            self._schedule.notify()

    def _request_block(self):
        if self._stop.is_set() or not self._thread or not self._thread.is_alive():
            return "stopped"
        if self._pending:
            return "queued"
        if self._running:
            return "running"
        return self._discovery_block()

    def _discovery_block(self):
        from tools.capabilities import tool_registry

        if reason := self._block_reason():
            return reason
        if not scoped_tools(discovery=True) & tool_registry.registered_names():
            return "no_tools"
        return None

    def request_run(self) -> str | None:
        """Wake the single scheduler. Never run work in the HTTP user's context."""
        with self._schedule:
            if reason := self._request_block():
                return reason
            self._pending = True
            self._schedule.notify()
            return None

    def status(self) -> dict:
        """Global schedule, budget and the recent run record, without any saved check or profile details."""
        with self._schedule:
            reason = self._request_block()
            next_at = None
            if reason != "stopped" and self._next_run is not None:
                next_at = time.time() + max(0, self._next_run - time.monotonic())
            return {
                "reason": reason, "last_run": self._last_run, "next_run": next_at,
                "runs_today": self._used_today(), "daily_limit": self._settings()["max_runs_per_day"],
                "recent_runs": [dict(r) for r in self._recent_runs],
            }

    def _loop(self) -> None:
        from . import following

        while True:
            with self._schedule:
                if self._stop.is_set():
                    return
                due = time.monotonic() >= self._next_run
                discover = due or self._pending
                self._pending = False
                # Recheck at dispatch. A blocked manual request is dropped, not
                # deferred until later when the user may no longer expect it.
                if discover and (block := self._discovery_block()):
                    logger.debug("Proactive engine paused: %s", block)
                    if due:
                        self._next_run = time.monotonic() + GATE_RECHECK_S
                    discover = False
                self._running = discover
            try:
                if discover:
                    self._run_investigation()
                elif not self._reserve_discovery_run():
                    following.run_due(self)
            except Exception:
                logger.exception("Proactive investigation unavailable")
            with self._schedule:
                self._running = False
                if discover:
                    self.reschedule()
                elif not self._pending and not self._stop.is_set():
                    self._schedule.wait(min(self._next_run - time.monotonic(), 60))

    def _used_today(self):
        return self._runs_today if self._run_date == local_time.today().isoformat() else 0

    def _count_run(self):
        today = local_time.today().isoformat()
        self._runs_today = self._runs_today + 1 if self._run_date == today else 1
        self._run_date = today

    def claim_saved_run(self):
        """Claim a saved check after selection, yielding to queued discovery."""
        with self._schedule:
            if self._running or self._pending or self._stop.is_set():
                return False
            if self._reserve_discovery_run() or self._block_reason():
                return False
            self._running = True
            self._count_run()
            return True

    def _reserve_discovery_run(self):
        """Keep one slot for general discovery when saved checks would exhaust the day."""
        limit = self._settings()["max_runs_per_day"]
        return (limit > 1 and self._runs_today >= limit - 1
                and self._run_date == local_time.today().isoformat()
                and self._discovery_date != self._run_date)

    def _next_gap_s(self) -> float:
        hours = self._settings().get("investigate_min_hours", 6)
        base = max(1.0, float(hours)) * 3600.0
        return base * (1.0 + self._rng.uniform(0.0, JITTER_FRACTION))

    # -- config ----------------------------------------------------------------

    @staticmethod
    def _settings() -> dict:
        try:
            from tools._config import config

            enabled = investigations_enabled(config)
            raw = config.get("proactive")
            cfg = raw if isinstance(raw, dict) else {}
        except Exception:
            enabled = False
            cfg = {}

        def as_int(name: str, default: int, low: int, high: int) -> int:
            try:
                value = int(cfg.get(name, default))
            except (TypeError, ValueError):
                value = default
            return max(low, min(value, high))

        return {
            "enabled": enabled,
            "investigate_min_hours": as_int("investigate_min_hours", 6, 1, 72),
            "max_runs_per_day": as_int("max_runs_per_day", 4, 1, 12),
            "quiet_hours": str(cfg.get("quiet_hours", "23:00-07:00")),
            "auto_deep_think": cfg.get("auto_deep_think", True) is True,
            "min_confidence": relevance.threshold("min_confidence", relevance.DEFAULT_CONFIDENCE),
            "suggest_facts": cfg.get("suggest_facts", True) is True,
        }

    # -- gates --------------------------------------------------------------------

    def _block_reason(self) -> str | None:
        """Why the engine must not run right now, or None when it may."""
        settings = self._settings()
        if not settings["enabled"]:
            return "disabled"
        now = local_time.now()
        if in_time_window(now, settings["quiet_hours"]):
            return "quiet_hours"
        if self._used_today() >= settings["max_runs_per_day"]:
            return "daily_cap"
        assistant = self._assistant
        if not getattr(assistant, "models_ready", threading.Event()).is_set():
            return "models_warming"
        client = self._serving_client(assistant)
        if client is None:
            return "no_model"
        if self._serving_model_is_remote(client) and not remote_model_allowed():
            return "remote_model"
        if self._is_busy(assistant):
            return "busy"
        return None

    @staticmethod
    def _serving_client(assistant):
        """The client that would serve a run: the cascade's first ready tier."""
        cascade = getattr(assistant, "model_cascade", None)
        if cascade is not None:
            tier = next((t for t in cascade.models if t.ready), None)
            return tier.client if tier is not None else None
        return getattr(assistant, "active_model", None)

    @staticmethod
    def _serving_model_is_remote(client) -> bool:
        """Dormant while the serving endpoint is off-network — or unknown.

        Privacy is structural: a client whose endpoint cannot be classified
        local does not run investigations at all.
        """
        from .url_utils import is_local_endpoint

        base_url = getattr(client, "base_url", "") or ""
        return not base_url or not is_local_endpoint(base_url)

    @staticmethod
    def _is_busy(assistant) -> bool:
        """Never fight a foreground turn, a live satellite, or a Deep Think job."""
        return assistant_is_busy(assistant)

    # -- investigation ---------------------------------------------------------------

    def _run_investigation(self) -> None:
        from tools.capabilities import tool_registry

        shared = shared_household()
        self._maybe_nudge_facts_review(shared)
        available = scoped_tools(discovery=True) & tool_registry.registered_names()
        if not available:
            logger.info("Proactive engine: no investigation tools registered; skipping run")
            return
        client = self._serving_client(self._assistant)
        if client is None or (self._serving_model_is_remote(client) and not remote_model_allowed()):
            return
        with self._schedule:
            self._count_run()
            self._discovery_date = self._run_date
            self._last_run = time.time()
            self._next_run = None
        topics = discovery_topics(available)
        # Every registered direction is checked on every run. Random subset
        # sampling made insights feel arbitrary and left whole data sources
        # unexamined; the run record below keeps the coverage visible.
        directions = sorted(topics)
        with self._schedule:
            self._run_count += 1
            rotation = self._run_count
        hints = []
        for topic in directions:
            sources, entities = topics[topic]
            hint = f"- {prompts.PROACTIVE_DIRECTIONS[topic]} ({', '.join(sources)})"
            if "get_entity_history" in sources and entities:
                hint += ": " + ", ".join(entities[:3])
            hints.append(hint)
        seed = prompts.PROACTIVE_SEED_PROMPTS[rotation % len(prompts.PROACTIVE_SEED_PROMPTS)]
        lookback = prompts.PROACTIVE_LOOKBACKS[rotation % len(prompts.PROACTIVE_LOOKBACKS)]
        started = time.monotonic()
        telemetry_event(
            "proactive_run", phase="start", seed=seed, directions=directions,
            lookback=lookback, tools=sorted(available),
        )
        logger.info("Proactive investigation starting: %r over %s", seed, lookback)
        system = prompts.get_proactive_system_prompt(
            seed=seed,
            lookback=lookback,
            directions="\n".join(hints) or prompts.PROACTIVE_FALLBACK,
            tools=tool_registry.describe_tools(set(available)),
            max_calls=MAX_TOOL_CALLS,
            today=local_time.today().isoformat(),
        )
        record = {
            "at": time.time(), "seed": seed, "topics": directions, "lookback": lookback,
            "tool_calls": 0, "findings": 0, "cards": 0, "dropped": {},
        }
        try:
            observations = []
            charts = []
            deadline = time.monotonic() + RUN_BUDGET_S
            history, tool_calls, budget_exhausted = self._tool_loop(
                client, system, available, deadline, observations, charts,
            )
            record["tool_calls"] = tool_calls
            record["budget_exhausted"] = budget_exhausted
            if self._finished_early(record, started, deadline, shared):
                return
            if not observations:
                # Nothing was gathered, so no finding could be corroborated;
                # requesting findings anyway would only produce unsupported
                # drops. Record the quiet run instead of burning the budget.
                record["outcome"] = "ok"
                self._record_run(record)
                telemetry_event(
                    "proactive_run", outcome="ok",
                    duration_ms=int((time.monotonic() - started) * 1000),
                    tool_calls=tool_calls, findings=0, cards_created=0,
                    budget_exhausted=budget_exhausted,
                )
                logger.info("Proactive run gathered no observations; findings request skipped")
                return
            payload, raw = self._request_findings(client, system, history)
            findings, rejection = _validate_findings(payload)
            if findings is None:
                record["outcome"] = "invalid"
                record["drop_reason"] = rejection
                self._record_run(record)
                telemetry_event(
                    "proactive_run", outcome="invalid", reason=rejection,
                    duration_ms=int((time.monotonic() - started) * 1000),
                    tool_calls=tool_calls,
                )
                logger.warning(
                    "Proactive findings dropped (%s); model reply: %s", rejection, _preview(raw),
                )
                return
            if self._finished_early(record, started, deadline, shared):
                return
            cards, dropped = self._file_findings(findings, observations, self._settings(), charts)
            record["outcome"] = "ok"
            record["findings"] = len(findings)
            record["cards"] = cards
            record["dropped"] = dict(dropped)
            self._record_run(record)
            telemetry_event(
                "proactive_run", outcome="ok",
                duration_ms=int((time.monotonic() - started) * 1000),
                tool_calls=tool_calls, findings=len(findings), cards_created=cards,
                budget_exhausted=budget_exhausted,
            )
        except Exception as exc:
            record["outcome"] = "error"
            self._record_run(record)
            telemetry_event(
                "proactive_run", outcome="error", error=type(exc).__name__,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            logger.warning("Proactive investigation failed: %s", exc, exc_info=True)

    def _maybe_nudge_facts_review(self, shared: bool) -> None:
        """Deterministic memory housekeeping inside each investigation run.

        No model involvement and silent when all is well: at most one quiet
        'fact review' card per week, filed only when the saved facts need
        attention — something expiring within 14 days, or the prompt block
        past 80% of its cap so facts start falling out of the assistant's
        context. Household mode skips it: facts belong to individual
        profiles there. Any failure is logged and swallowed — the nudge must
        never cost an investigation run.
        """
        if shared:
            return
        try:
            from tools.notes import facts_capacity, list_facts

            from . import notifications

            store = notifications.get_store()
            fingerprint = notifications.fingerprint_of("facts-review", "weekly-review")
            since = (local_time.now() - timedelta(days=FACTS_REVIEW_COOLDOWN_DAYS)).isoformat()
            if store.has_fingerprint(fingerprint, since_iso=since):
                return
            horizon = (local_time.today() + timedelta(days=FACTS_REVIEW_EXPIRY_DAYS)).isoformat()
            expiring = []
            for fact in list_facts():
                match = re.search(r"\[until (\d{4}-\d\d-\d\d)\]", fact["text"])
                if match and match[1] <= horizon:
                    text = re.sub(r"\s*\[until \d{4}-\d\d-\d\d\]", "", fact["text"]).strip()
                    expiring.append((match[1], text))
            capacity = facts_capacity()
            if not expiring and not capacity["warn"]:
                return
            parts = []
            if expiring:
                listed = " ".join(
                    f'"{text[:100]}" expires {date}.' for date, text in sorted(expiring)[:4]
                )
                more = f" ({len(expiring) - 4} more)" if len(expiring) > 4 else ""
                parts.append("These end soon and stop being used automatically: " + listed + more)
            if capacity["warn"]:
                parts.append(
                    f"Your facts use {capacity['used']} of {capacity['max']} characters of the "
                    f"block Fulloch keeps in context, so the oldest facts "
                    + ("are already" if capacity["full"] else "will soon")
                    + " fall outside what the assistant remembers."
                )
            parts.append('Review them in the dashboard Facts list, or say "forget the fact about …".')
            card = store.create_card(
                kind="fact_review",
                title="Your facts could use a review",
                body=" ".join(parts),
                actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
                expires=(local_time.today() + timedelta(days=FACTS_REVIEW_EXPIRY_DAYS)).isoformat(),
                fingerprint=fingerprint,
                reject_duplicate=True,
            )
            if card is not None:
                logger.info("Filed a facts review nudge card")
                telemetry_event(
                    "notification_created", card_kind=card["kind"], card_id=card["id"],
                    source="proactive",
                )
        except Exception:
            logger.debug("Facts review nudge skipped", exc_info=True)

    def _record_run(self, record: dict) -> None:
        """Keep the newest run summaries visible in the Insights status."""
        with self._schedule:
            self._recent_runs.appendleft(record)

    def _finished_early(self, record: dict, started: float, deadline: float, shared) -> bool:
        """Record and log a run that ended before findings were filed.

        Returns True when the run must stop. Every early exit is written to
        the run record and the log: a vanishing run cannot be diagnosed.
        """
        outcome = ""
        reason = ""
        if self._cancelled():
            outcome, reason = "cancelled", "Stopped, or Fulloch was busy with another task."
        elif time.monotonic() >= deadline:
            outcome, reason = "timeout", "The investigation ran past its time budget."
        elif shared != shared_household():
            outcome, reason = "interrupted", "Household mode changed mid-run."
        if not outcome:
            return False
        record["outcome"] = outcome
        record["reason"] = reason
        self._record_run(record)
        telemetry_event(
            "proactive_run", outcome=outcome, reason=reason,
            duration_ms=int((time.monotonic() - started) * 1000),
            tool_calls=record.get("tool_calls", 0),
        )
        logger.info("Proactive run ended (%s): %s", outcome, reason)
        return True

    def _cancelled(self):
        return self._stop.is_set() or self._is_busy(self._assistant)

    def _tool_loop(self, client, system: str, available: frozenset, deadline: float, observations=None,
                   artifacts=None) -> tuple[list, int, bool]:
        from tools.capabilities import tool_registry

        history: list[dict] = []
        user_prompt = prompts.PROACTIVE_INVESTIGATION_START
        tool_calls = 0
        budget_exhausted = False
        nudged = False
        for _ in range(MAX_TOOL_CALLS):
            if self._cancelled() or time.monotonic() >= deadline:
                budget_exhausted = True
                break
            schema = _STEP_SCHEMA_FORCED if tool_calls == 0 else _STEP_SCHEMA
            step = self._next_step(client, system, history, user_prompt, schema)
            if step is None:
                raise ValueError("model never produced a valid step")
            logger.debug("Proactive step reply: %s", _preview(json.dumps(step), 200))
            history.append({"role": "assistant", "content": json.dumps(step)})
            if step.get("done") is True or "tool" not in step:
                if tool_calls == 0 and not nudged and not budget_exhausted:
                    # An investigation that gathered nothing cannot support a
                    # finding; give the model one bounded chance to look.
                    nudged = True
                    user_prompt = prompts.PROACTIVE_STEP_NUDGE
                    logger.info(
                        "Proactive model finished without gathering data (said: %s); nudging once",
                        _preview(json.dumps(step), 120),
                    )
                    continue
                return history, tool_calls, budget_exhausted
            name = str(step.get("tool") or "")
            tool_calls += 1  # a rejected call still counts against the budget
            if name not in available:
                observation = prompts.get_proactive_unknown_tool_prompt(name, ", ".join(sorted(available)))
            else:
                observation = self._execute_tool(tool_registry, name, step.get("args"), observations, artifacts)
            history.append({"role": "user", "content": prompts.get_proactive_observation(name, observation)})
            user_prompt = (
                prompts.PROACTIVE_STEP_CONTINUE
                if tool_calls < MAX_TOOL_CALLS
                else prompts.PROACTIVE_STEP_BUDGET_EXHAUSTED
            )
        return history, tool_calls, budget_exhausted or tool_calls >= MAX_TOOL_CALLS

    def _next_step(self, client, system: str, history: list, user_prompt: str, schema: dict) -> dict | None:
        reply = client.generate(
            system_prompt=system,
            user_prompt=user_prompt,
            history=list(history),
            response_schema=schema,
            max_new_tokens=STEP_MAX_TOKENS,
            temperature=0.0,
            cancel_check=self._cancelled,
            output_policy="research",
            generation_timeout=STEP_GENERATION_TIMEOUT_S,
        )
        step = _extract_json(reply)
        if step is None:
            # One bounded retry, then the run is unusable.
            history.append({"role": "assistant", "content": str(reply)[:500]})
            reply = client.generate(
                system_prompt=system,
                user_prompt=prompts.PROACTIVE_STEP_RETRY,
                history=list(history),
                response_schema=schema,
                max_new_tokens=STEP_MAX_TOKENS,
                temperature=0.0,
                cancel_check=self._cancelled,
                output_policy="research",
                generation_timeout=STEP_GENERATION_TIMEOUT_S,
            )
            step = _extract_json(reply)
        return step

    @staticmethod
    def _execute_tool(tool_registry, name: str, args, observations=None, artifacts=None) -> str:
        """Sanitise model-chosen arguments, run one read-only tool, bound the output."""
        kwargs: dict = {}
        if isinstance(args, dict):
            for key, value in list(args.items())[:8]:
                key = _clean_str(key, 40)
                if not key:
                    continue
                if isinstance(value, bool) or isinstance(value, (int, float)):
                    kwargs[key] = value
                elif isinstance(value, str):
                    cleaned = " ".join(value.split())[:300]
                    if cleaned:
                        kwargs[key] = cleaned
        token = relevance.investigating.set(True)
        try:
            result = tool_registry.execute_tool(name, None, kwargs)
        except Exception as exc:
            return prompts.get_proactive_tool_failure_prompt(name, type(exc).__name__)
        finally:
            relevance.investigating.reset(token)
        text = str(result)[:OBSERVATION_CHARS]
        if artifacts is not None and name == "get_entity_history":
            # A temperature/light timeline travels with the run so the
            # finding's card can show the recorded data, not just a quote.
            artifact = getattr(result, "artifact", None)
            if isinstance(artifact, dict) and artifact.get("type") in CHART_ARTIFACT_TYPES:
                artifacts.append(artifact)
        if name == "get_home_overview":
            # The spoken summary contains counts only. Keep actual device names
            # in the investigation transcript so a draft can cite its target.
            groups = (getattr(result, "artifact", None) or {}).get("groups", [])
            for group in groups:
                text += f"\n{group['label']}: {', '.join(group['entities'])}"
            text = text[:OBSERVATION_CHARS]
        if observations is not None and text:
            # Only actual observations can corroborate claims. A query echoed
            # in a search wrapper or a prior assistant reply isn't evidence.
            if name == "search_notes":
                matches = (getattr(result, "artifact", None) or {}).get("matches", [])
                for hit in matches:
                    path = hit.get("path") or ""
                    excerpt = hit.get("excerpt")
                    if (path and path != "fulloch_facts.md" and not path.startswith("fulloch-reports/")
                            and excerpt and excerpt in text):
                        observations.append((name, path, excerpt))
            elif name == "get_conversation_history":
                for when, speech in getattr(result, "user_statements", ()):
                    if speech in text:
                        observations.append((name, when, speech))
            else:
                observations.append((name, name, text))
        return text or "(empty result)"

    def _request_findings(self, client, system: str, history: list) -> tuple[dict, str]:
        """Return the parsed findings payload alongside the raw reply."""
        reply = client.generate(
            system_prompt=system + prompts.get_proactive_findings_prompt(MAX_FINDINGS) + proposals.INSTRUCTIONS,
            user_prompt=prompts.PROACTIVE_FINDINGS_REQUEST,
            history=list(history),
            response_schema=_FINDINGS_SCHEMA,
            max_new_tokens=FINDINGS_MAX_TOKENS,
            temperature=0.0,
            cancel_check=self._cancelled,
            output_policy="research",
            generation_timeout=FINDINGS_GENERATION_TIMEOUT_S,
        )
        payload = _extract_json(reply)
        if payload is None:
            raise ValueError(f"findings reply was not valid JSON: {_preview(reply)}")
        return payload, reply

    # -- filing ------------------------------------------------------------------

    @staticmethod
    def _ground(finding, observations, *, fact):
        """Map each excerpt to an actual tool result, ignoring model-authored history."""
        evidence = []
        sources = set()
        anchors = fact_suggestions.subject(finding["summary"])
        for quote in finding["evidence"]:
            needle = quote.casefold()
            if len(needle) < 12 or not relevance.terms(needle):
                return []
            for name, ref, text in observations:
                if fact and name not in {"search_notes", "get_conversation_history"}:
                    continue
                if needle not in " ".join(text.casefold().split()):
                    continue
                if fact and ((name, ref) in sources or not fact_suggestions.supports(finding["summary"], quote, text)):
                    continue
                if any(needle in e["detail"].casefold() or e["detail"].casefold() in needle for e in evidence):
                    return []
                sources.add((name, ref))
                evidence.append({"source": name, "ref": ref, "detail": quote})
                break
            else:
                return []
        words = relevance.terms(" ".join(finding["evidence"]))
        if (not anchors or len(anchors & words) < min(2, len(anchors))
                or len(anchors & words) / len(anchors) < 0.5 or (fact and len(sources) < 2)):
            return []
        if fact and (until := finding["card"].get("until")) and not any(until in q for q in finding["evidence"]):
            return []
        return evidence

    def _file_findings(
        self, findings: list[dict], observations: list, settings: dict, charts=(),
    ) -> tuple[int, dict[str, int]]:
        """File validated findings as cards; return `(created, dropped_reasons)`.

        `dropped_reasons` explains every finding that did not become a card,
        so the Insights run record can show *why* a run stayed quiet.
        """
        from . import notifications

        store = notifications.get_store()
        now = local_time.now()
        cutoff = (now - timedelta(days=COOLDOWN_DAYS)).isoformat()
        previous, _ = store.list_cards(include_dismissed=True)
        recent = [c for c in previous if c["created"] >= cutoff and c.get("fingerprint", "")
                  and any(e["source"] in INVESTIGATION_TOOLS for e in c["evidence"])]
        today = [c for c in recent if c["created"][:10] == now.date().isoformat()]
        created = 0
        dropped: Counter = Counter()
        for finding in sorted(findings, key=lambda f: f["confidence"] * f["relevance"], reverse=True):
            kind = (finding["card"] or {}).get("kind", "none")
            if shared_household():
                if kind not in {"insight", "automation_suggestion"}:
                    dropped["household_policy"] += 1
                    continue
                finding = {**finding, "deep_think": None}
                if kind == "insight":
                    finding["card"] = {**finding["card"], "proposal": None}
            fact = kind == "fact_suggestion"
            reason = ""
            minimum = max(settings["min_confidence"], relevance.FACT_CONFIDENCE if fact else 0)
            if finding["confidence"] < minimum:
                reason = "low_confidence"
            elif (finding["relevance"] < minimum or len(relevance.terms(finding["why_now"])) < 2
                  or kind == "none"):
                reason = "low_relevance"
            elif created or len(today) >= MAX_CARDS_PER_DAY:
                reason = "card_cap"
            elif fact and (not settings["suggest_facts"] or any(c["kind"] == kind for c in today)):
                reason = "fact_limit"
            elif not (evidence := self._ground(finding, observations, fact=fact)):
                reason = "unsupported"
            elif store.has_fingerprint(
                notifications.fingerprint_of(
                    "proactive", kind, finding["topic"].casefold(),
                ),
                since_iso=cutoff,
            ):
                reason = "cooldown"
            elif any(fact_suggestions.related(finding["summary"], c["body"].split("Why now:")[0])
                     or {e["detail"].casefold() for e in evidence} & {e["detail"].casefold() for e in c["evidence"]}
                     for c in recent):
                reason = "repeat"
            elif fact:
                from tools.notes import list_facts

                try:
                    fact_suggestions.check_saved(finding["summary"], [f["text"] for f in list_facts()])
                except ValueError:
                    reason = "known_or_conflicting"
                if finding["card"].get("until", "9999-12-31") < local_time.today().isoformat():
                    reason = "expired"
            if not reason:
                card = self._build_card(finding, evidence, settings, charts)
                if card is not None:
                    created += 1
                    telemetry_event(
                        "notification_created", card_kind=card["kind"], card_id=card["id"],
                        source="proactive",
                    )
                else:
                    reason = "rejected"
            else:
                dropped[reason] += 1
            telemetry_event(
                "proactive_finding", relevance=finding["relevance"], confidence=finding["confidence"],
                card_kind=kind, filed=not reason, reason=reason,
            )
        return created, dict(dropped)

    def _build_card(self, finding: dict, evidence: list[dict], settings: dict, charts=()) -> dict | None:
        from . import notifications

        store = notifications.get_store()
        spec = finding["card"] or {}
        kind = spec.get("kind", "insight")
        title = spec.get("title") or finding["topic"]
        body = finding["summary"]
        if finding["why_now"]:
            body = f"{body}\n\nWhy now: {finding['why_now']}"
        actions: list[dict] = [{"type": "read_aloud"}]
        expires = None
        if kind == "fact_suggestion":
            # Memory smarts: when every auto-save gate passes (schema,
            # sensitive/third-party filters, conflict check, daily cap) the
            # finding saves itself and the inbox gets a read-only record
            # instead of a question. Anything auto-save rejects falls back
            # to the reviewable card below — the old flow, unchanged.
            saved = fact_suggestions.auto_save(
                finding["summary"],
                source="proactive",
                ref=finding["topic"][:200],
                until=spec.get("until"),
            )
            if saved is not None:
                return store.create_card(
                    kind="learned",
                    title=f'Remembered: "{saved[:100]}"',
                    body=(
                        f"{saved}\n\nSaved automatically from your enabled "
                        f"investigation (confidence {finding['confidence']:.0%})."
                        + (f" Valid through {spec['until']}." if spec.get("until") else "")
                        + "\nSay \"forget the fact about …\" to remove it, or "
                        "manage it in the dashboard Facts list."
                    ),
                    evidence=evidence,
                    actions=[{"type": "read_aloud"}, {"type": "dismiss"}],
                    reject_duplicate=True,
                    fingerprint=notifications.fingerprint_of("learned", saved),
                )
            title = "Remember this fact?"
            until = spec.get("until")
            # Expiry dates are inclusive. Count the creation date as day one.
            expires = (local_time.today() + timedelta(days=COOLDOWN_DAYS - 1)).isoformat()
            if until:
                expires = min(expires, until)
                body += f" Valid through {until}."
            body += f" Confidence: {finding['confidence']:.0%}."
            actions.append({"type": "remember_fact", "fact": finding["summary"], "until": until})
        elif draft := proposals.prepare(spec, evidence):
            actions.append(draft)
            if draft["type"] == "add_calendar_event":
                expires = draft["date"]
        deep_think = finding["deep_think"]
        if deep_think:
            supported = relevance.terms(" ".join(finding["evidence"])) & relevance.terms(finding["summary"])
            if len(supported & relevance.terms(deep_think)) < 2:
                deep_think = None
            elif not settings["auto_deep_think"]:
                actions.append({"type": "run_deep_think", "task": deep_think})
        actions.append({"type": "dismiss"})
        chart = _chart_for(finding, evidence, charts)
        card = store.create_card(
            kind=kind,
            title=title,
            body=body,
            evidence=evidence,
            actions=actions,
            expires=expires,
            artifact=chart,
            reject_duplicate=True,
            fingerprint=notifications.fingerprint_of(
                "proactive", kind, finding["topic"].casefold(),
            ),
        )
        if card and deep_think and settings["auto_deep_think"] and not self._cancelled():
            job_id = self._queue_deep_think(deep_think)
            if job_id:
                store.record_research(card["id"], job_id, deep_think)
        return card

    def _queue_deep_think(self, question: str) -> str | None:
        try:
            job = self._assistant.run_thinking_task(question, origin_source="proactive")
            return str(job.get("id")) if isinstance(job, dict) and job.get("id") else None
        except Exception as exc:
            logger.info("Could not queue Deep Think from a finding: %s", exc)
            return None
