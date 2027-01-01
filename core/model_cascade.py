"""Ordered, warm failover. Only inference calls, never tools, are retried."""

import logging
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

from .foreground_context import requests_research
from .slm import RemoteUnreachable

logger = logging.getLogger(__name__)

# An operation can issue multiple SDK calls (context recovery, JSON repair).
# Scope the budget to this caller, never change a shared client's timeouts.
failover_deadline = ContextVar("failover_deadline", default=None)


@dataclass
class Tier:
    id: str
    kind: str
    name: str
    client: object = None
    enabled: bool = True
    ok: bool | None = None
    revision: int = 0
    generation: int = 0
    last_request: float = 0
    interval: float = 30
    in_flight: int = 0
    # Declared prompt-scaling label for this tier ("compact" default,
    # "capable" for larger models). Mirrored onto the client as
    # `_fulloch_capability` so generation call sites can read it without
    # cascade context. Never inferred from model names.
    capability: str = "compact"
    wake: threading.Event = field(default_factory=threading.Event)
    # Per-tier usage accounting. Backends that report usage (the OpenAI-
    # compatible client) fill token counters; local ones that expose none
    # stay at zero rather than guessing. `calls` counts attempts, including
    # ones that failed over, so failover pressure is visible per tier.
    calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def label(self):
        if self.kind == "api" and self.client:
            return f"{self.name} · {self.client.model}"
        return self.name

    @property
    def ready(self):
        if not self.enabled or self.client is None:
            return False
        if self.kind == "local":
            # The process and memory watchers own restarts. A new, ready
            # process supersedes a failed probe on its predecessor.
            return (
                getattr(self.client, "_fulloch_backend_state", "READY") == "READY"
                and not getattr(self.client, "_fulloch_memory_cooldown", False)
                and (self.ok is not False or self.generation != self.process_generation)
            )
        return self.kind == "laya" or self.ok is True

    @property
    def process_generation(self):
        return getattr(self.client, "_fulloch_process_generation", 0)


class ModelCascade:
    def __init__(self, tiers):
        self.tiers = tiers
        self.models = [t for t in tiers if t.enabled and t.kind != "laya"]
        self.local = next((t.client for t in self.models if t.kind == "local"), None)
        self.remote = next((t.client for t in self.models if t.kind == "api"), None)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._workers = []

    def start(self):
        if self._workers:
            return
        for tier in self.models:
            if tier.client is None:
                continue
            worker = threading.Thread(target=self._monitor, args=(tier,), name=f"health-{tier.id}", daemon=True)
            self._workers.append(worker)
            worker.start()

    def stop(self):
        self._stop.set()
        for tier in self.models:
            tier.wake.set()
        # Don't block shutdown on a slow host. In-flight probes have bounded
        # timeouts and discard their result after shutdown.
        deadline = time.monotonic() + 0.5
        for worker in self._workers:
            worker.join(max(0, deadline - time.monotonic()))

    def _monitor(self, tier):
        while not self._stop.is_set():
            if tier.ok is not True or time.monotonic() - tier.last_request >= tier.interval:
                self.probe(tier)
            tier.wake.wait(tier.interval)
            tier.wake.clear()

    def recheck(self, client):
        """Invalidate an old model/key and wake only its existing worker."""
        with self._lock:
            for tier in self.models:
                if tier.client is client:
                    tier.revision += 1
                    tier.ok = None
                    tier.wake.set()
                    return

    def probe(self, tier):
        with self._lock:
            if self._stop.is_set() or tier.in_flight:
                return
            revision, generation = tier.revision, tier.process_generation
            lightweight = tier.kind == "local" or tier.ok is True
        try:
            if lightweight:
                ok, error = tier.client.health_check()
            else:
                ok, error = tier.client.ping()
        except Exception as exc:
            ok, error = False, type(exc).__name__
        with self._lock:
            if (self._stop.is_set() or revision != tier.revision or generation != tier.process_generation
                    or tier.in_flight):
                return
            changed = tier.ok != ok
            tier.ok, tier.generation = ok, generation
        if changed:
            logger.info("Model %s: %s", tier.id, "ready" if ok else f"unavailable: {error}")

    @property
    def active(self):
        return next((t.client for t in self.models if t.ready), None)

    @property
    def capable_active(self):
        """Client of the first ready capable tier, or None when there is none.

        Background research paths (Deep Think reporters, report follow-ups)
        use this to prefer a declared capable model without reordering the
        foreground cascade; a single-tier install gets None and is unchanged.
        """
        return next((t.client for t in self.models if t.ready and t.capability == "capable"), None)

    @property
    def active_endpoint(self):
        tier = next((t for t in self.models if t.ready), None)
        return tier.client if tier and tier.kind == "api" and tier.ok else None

    def status(self):
        rows = []
        selected = False
        for tier in self.tiers:
            if not tier.enabled:
                state = "disabled"
            elif tier.client is not None and tier.kind == "api" and tier.ok is None:
                state = "checking"
            elif getattr(tier.client, "_fulloch_backend_state", None) == "RECOVERING":
                state = "loading"
            elif not tier.ready:
                state = "offline"
            else:
                state = "standby" if selected else "active"
            selected |= state == "active"
            rows.append({"id": tier.id, "model": tier.label, "state": state, "kind": tier.kind,
                         **({"calls": tier.calls, "failed_calls": tier.failed_calls,
                             "prompt_tokens": tier.prompt_tokens,
                             "completion_tokens": tier.completion_tokens} if tier.calls else {})})
        if not selected:
            rows.append({"model": "Fast Commands", "state": "active"})
        return rows

    def generate(self, operation, *, stats=None, cancel_check=None, allow_retry=True, image=False,
                 prefer=None):
        """Read cached health only. A real failure wins over any older probe."""
        def eligible(tier):
            return tier.ready and (not image or getattr(tier.client, "image_input", False))

        available = sum(eligible(t) for t in self.models)
        deadline = time.monotonic() + 30 if available > 1 and allow_retry else None
        # Research-shaped callers may prefer a declared capable tier: try
        # capable-and-ready tiers first, then any ready tier. Availability
        # failover is untouched, and a single-tier install never reorders.
        tiers = self.models
        if prefer == "capable":
            tiers = ([t for t in tiers if t.capability == "capable"]
                     + [t for t in tiers if t.capability != "capable"])
        for tier in tiers:
            if cancel_check and cancel_check():
                return ""
            if not eligible(tier):
                if stats is not None:
                    stats.model_route.append(f"{tier.label} (skipped)")
                continue
            if deadline is not None and time.monotonic() >= deadline:
                break
            with self._lock:
                generation = tier.process_generation
                tier.in_flight += 1
                tier.revision += 1
                tier.calls += 1
                revision = tier.revision
            # Attribute whatever usage the operation records to this tier.
            # Clients update `stats` synchronously inside generate(), so the
            # delta is exact for this attempt (including any context-recovery
            # retries the operation performs).
            prompt_before = stats.llm_prompt_tokens if stats is not None else 0
            output_before = stats.llm_output_tokens if stats is not None else 0
            # Share the wait for a first response, reserving time for standbys.
            token = failover_deadline.set((deadline, max(1, available)) if deadline else None)
            available -= 1
            try:
                answer = operation(tier.client)
            except RemoteUnreachable as exc:
                if cancel_check and cancel_check():
                    return ""
                logger.warning("Cascade: %s unavailable: %s", tier.id, exc)
                with self._lock:
                    tier.failed_calls += 1
                    if tier.revision == revision:
                        tier.ok, tier.generation = False, generation
                if stats is not None:
                    stats.model_route.append(f"{tier.label} (unavailable)")
                if not allow_retry:
                    raise
                continue
            else:
                with self._lock:
                    if stats is not None:
                        tier.prompt_tokens += max(0, stats.llm_prompt_tokens - prompt_before)
                        tier.completion_tokens += max(0, stats.llm_output_tokens - output_before)
                    if tier.revision == revision:
                        tier.ok, tier.last_request = True, time.monotonic()
            finally:
                failover_deadline.reset(token)
                with self._lock:
                    tier.in_flight -= 1
                    if not tier.in_flight and tier.ok is None:
                        tier.wake.set()
            if stats is not None:
                stats.llm_model = tier.label
                stats.model_route.append(tier.label)
            return answer
        raise RemoteUnreachable("No generative model available")


def research_prefer(user_prompt: str | None, *, plan_active: bool = False, profile: str = "full") -> str | None:
    """Whether a turn should prefer a declared capable tier.

    Research-shaped work benefits from a larger model: explicit research
    requests, continuations of an active plan (the plan may already span web
    lookups), and the research prompt profile. Quick single-domain turns stay
    on the first-ready compact tier. Conservative: a turn with no signal is
    never upgraded, and with one configured tier the preference changes
    nothing.
    """
    if plan_active or profile == "research":
        return "capable"
    if user_prompt and requests_research(user_prompt):
        return "capable"
    return None
