"""Generate sourced Markdown reports with the configured model and read-only tools."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import textwrap
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Literal, TypeVar
from urllib.parse import quote, unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from utils import local_time, prompts

from .background_jobs import PartialReportError
from .home_data import HOME_DATA_TOOLS
from .report_grounding import (
    ENTITY_ID,
    F1_REQUEST,
    FLIGHT_REQUEST,
    HOME_ROOM_DEVICE,
    QUOTE_REQUEST,
    UPCOMING,
    evidence_date,
    history_window,
    next_f1_race,
    read_public_page,
    recent_issuer_releases,
    requests_climate_history,
)
from .slm import ContextExhaustedError
from .url_utils import canonical_source_url

if TYPE_CHECKING:
    from .llm_openai import OpenAIClient

logger = logging.getLogger(__name__)

CHECKPOINT_ENGINE = "deep-think-reporter"
MAX_QUESTION_CHARS = 3000
MAX_TURNS = 5
MAX_SOURCES = 30
MAX_WEB_SOURCES = 16
MAX_HOME_ENTITIES = 8
REPORT_FALLBACK_CONTEXT = 12_288
REPORT_OUTPUT_DIVISORS = {"Review": 8, "Writing the report": 4}
REPORT_MIN_GENERATION_TIMEOUTS = {"Review": 180.0, "Writing the report": 600.0}
# Allow for prompt processing and generation on a slower local model.
REPORT_PROMPT_TIME_ALLOWANCE = 30.0
REPORT_GENERATION_TOKENS_PER_SECOND = 4.0
# A normal web excerpt fits in one request; unusually long tool results are split.
PASSAGE_CHARS = 6500
MAX_PASSAGES = 3
WEB_TOOL = "external_information"
PUBLIC_TOOLS = [
    WEB_TOOL, "get_finance_quote", "get_exchange_rate", "search_flights_for_request",
    "search_flights", "get_watchlist_brief", "get_market_brief",
    "search_papers", "search_hotels", "plan_travel", "get_sports_scores",
    "lookup_place_hours", "find_public_events", "find_product_prices",
    "explore_destinations", "search_patents", "get_patent_detail",
]
# The same read-only Home Assistant set the proactive engine investigates
# with, so both household paths check the same data.
HOME_TOOLS = sorted(HOME_DATA_TOOLS)
MATH_TOOLS = ["calculate", "days_between"]
# Independent research tool calls are network/IO-bound; a small bounded fan-out
# overlaps them without flooding the local model server or the search backends.
TOOL_PARALLELISM = 4


def _invoke_capability(capability, arguments):
    """Pool worker: invoke one prepared tool call and classify the result.

    Exceptions come back as ``(None, exc)`` instead of propagating, so one
    failing tool cannot take the whole fan-out down; the caller turns them
    into retrieval issues. ``classify_step`` is pure, so it belongs here.
    """
    from utils.intents import classify_step

    try:
        return classify_step(capability.invoke([], arguments)), None
    except Exception as exc:
        return None, exc

_CITATION_IDS = r"(S\d+(?:\s*[,;]\s*S\d+)*)"
CITATION = re.compile(rf"\[{_CITATION_IDS}\]")
PAREN_CITATION = re.compile(rf"\({_CITATION_IDS}\)")
Term = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=650)]
SourceId = Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]*$")]
FIGURE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?!\w|\.\d)")
EQUITY_LISTING = re.compile(r"\b(NASDAQ|NYSE|AMEX|ASX)\s*:\s*([A-Z][A-Z0-9.-]{0,7})\b", re.I)
HIGH_COMPARISON = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+(?:below|off|down from)\b[^.\n]{0,45}\b(?:52.week|all.time)?\s*high",
    re.I,
)
CONTINUOUS_HISTORY = re.compile(
    r"\b(?:history|coverage|records?|data)\b[^.\n]{0,45}"
    r"\b(?:is complete|was complete|confirms continuous coverage)\b"
    r"|\b(?:show(?:s|ed)?|has|have|had)\s+complete (?:data |recorder )?coverage\b",
    re.I,
)
UNSUPPORTED_HOME_INFERENCE = re.compile(
    r"\b(?:are|represent|track|behave as|confirming)\s+(?:effectively\s+)?"
    r"(?:the same|one|a single)\s+(?:physical\s+)?(?:light|fixture|device|lighting setup)\b"
    r"|\boff at the (?:start|beginning) of each day\b",
    re.I,
)
STALE_SUCCESSION = re.compile(
    r"\b(?:without (?:a )?(?:permanent )?CEO|leadership vacuum|ongoing CEO search|"
    r"declined to reinstate|was not reinstated|searching for a permanent successor)\b",
    re.I,
)
UNVERIFIED_EVENT = re.compile(r"\bnext (?:race|event)\s+(?:could|can)\s+not be verified\b", re.I)
ROUND_NUMBER = re.compile(r"\bround\s+(\d+)\b|\b(\d+)(?:st|nd|rd|th)\s+(?:race|round)\b", re.I)


class StructuredResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Response = TypeVar("Response", bound=StructuredResponse)


class ToolCall(StructuredResponse):
    name: Term
    arguments: dict[str, str | int | float | bool | None]


class RetrievalPlan(StructuredResponse):
    search_terms: list[Term] = Field(max_length=5)
    tool_calls: list[ToolCall] = Field(max_length=3)


class HomeRetrievalPlan(RetrievalPlan):
    tool_calls: list[ToolCall] = Field(max_length=MAX_HOME_ENTITIES)


class Cluster(StructuredResponse):
    title: Term
    source_ids: list[SourceId] = Field(min_length=1, max_length=MAX_SOURCES)


class Grouping(StructuredResponse):
    clusters: list[Cluster] = Field(max_length=8)


class Calculation(StructuredResponse):
    label: Term
    operation: Literal["percentage_change", "difference", "days_between"]
    first: Term
    second: Term
    source_ids: list[SourceId] = Field(min_length=1, max_length=3)


class EventCandidate(StructuredResponse):
    name: Term
    start_date: Term
    source_ids: list[SourceId] = Field(min_length=1, max_length=4)


class Review(StructuredResponse):
    findings: list[Note] = Field(max_length=8)
    gaps: list[Term] = Field(max_length=8)
    follow_up: RetrievalPlan
    calculations: list[Calculation] = Field(default_factory=list, max_length=4)
    events: list[EventCandidate] = Field(default_factory=list, max_length=6)


@dataclass
class Retrieved:
    title: str
    text: str
    url: str = ""
    metadata: dict = field(default_factory=dict)
    artifact: dict = field(default_factory=dict)


@dataclass
class Source:
    id: str
    title: str
    summary: str
    url: str = ""
    metadata: dict = field(default_factory=dict)


class ResearchCheckpoint(BaseModel):
    """A completed unit of research and the next unit to run."""

    as_of: datetime
    turn: int = 0
    plan: RetrievalPlan | HomeRetrievalPlan | None = None
    records: list[Retrieved] | None = None
    sources: list[Source] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    attempted: set[str] = Field(default_factory=set)
    seen_urls: set[str] = Field(default_factory=set)
    grouping: Grouping | None = None
    review: Review | None = None
    requested_window: dict = Field(default_factory=dict)
    event: dict | None = None
    listing: str = ""
    issuer: str = ""
    watchlist_assumption: bool = False
    finished: bool = False


class ReporterError(RuntimeError):
    pass


class TruncatedResponse(ReporterError):
    """The model reached its output limit before finishing."""


class ReportInterrupted(Exception):
    """The background manager cancelled or paused this run."""


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def retrieval_key(call: ToolCall) -> str:
    arguments = dict(call.arguments)
    if call.name == WEB_TOOL:
        arguments["query"] = " ".join(str(arguments.get("query", "")).casefold().split())
    return json_text([call.name, sorted(arguments.items())])


def compact_offer(offer: dict) -> dict:
    selected = {key: offer[key] for key in ("price", "currency") if key in offer}
    for direction in ("outbound", "inbound"):
        if isinstance(leg := offer.get(direction), dict):
            selected[direction] = {key: leg[key] for key in (
                "airlines", "stops", "departure", "arrival",
            ) if key in leg}
            selected[direction]["flight_numbers"] = [
                segment["flight_number"] for segment in leg.get("segments", []) if segment.get("flight_number")
            ]
    if not {"outbound", "inbound"}.intersection(selected):
        selected.update({key: offer[key] for key in ("airlines", "stops", "departure", "arrival") if key in offer})
    return selected


def quote_high(source: Source) -> float | None:
    price = r"\$?\s*(\d[\d,]*(?:\.\d+)?)"
    price_range = rf"{price}\s*(?:[-–—]|to)\s*{price}"
    match = re.search(price_range, str(source.metadata.get("52_week_range") or ""))
    if match is None:
        match = re.search(rf"(?:52.week (?:price )?range|year range)\s*(?:of|[:=])?\s*{price_range}",
                          source.summary, re.I)
    if match:
        low, high = (float(value.replace(",", "")) for value in match.groups())
        if 0 < low <= high:
            return high
    return None


def quote_matches_question(question: str, quote: dict) -> bool:
    symbol = str(quote.get("symbol") or quote.get("requested_symbol") or "").split(":")[0]
    if symbol and re.search(rf"(?<!\w){re.escape(symbol)}(?!\w)", question, re.I):
        return True
    # The first distinctive part of the provider's issuer name is usually the requested name.
    issuer = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", str(quote.get("name") or ""))
    return bool(issuer and re.search(rf"(?<!\w){re.escape(issuer[0])}(?!\w)", question, re.I))


class Reporter:
    def __init__(
        self, client: OpenAIClient, *, home_only: bool = False,
        cancelled: Callable[[], bool] = lambda: False,
        on_stage: Callable[[str, dict[str, int]], None] | None = None,
        model_lock=None,
        research_brief: dict | None = None,
    ):
        from tools.capabilities import native_capabilities, tool_registry

        self.client = client
        self.cancelled = cancelled
        self.on_stage = on_stage
        self.model_lock = model_lock
        self.research_brief = research_brief
        self.personal_playbooks = []
        self.progress: dict[str, int] = {}
        # Wall-clock seconds spent in model generation per stage (all attempts,
        # including failures), so report latency is attributable without log
        # archaeology.
        self.stage_seconds: dict[str, float] = {}
        names = (HOME_TOOLS if home_only else PUBLIC_TOOLS) + MATH_TOOLS
        self.capabilities = {
            name: capability for name, capability in native_capabilities(names).items()
            if capability.access_class == "read"
        }
        self.home_only = home_only
        self.tool_registry = tool_registry

    def check_interrupted(self) -> None:
        if self.cancelled():
            raise ReportInterrupted

    def stage(self, label: str) -> None:
        self.check_interrupted()
        if self.on_stage is not None:
            self.on_stage(label, self.progress)

    def tool_guidance(self) -> str:
        from tools.sports import SCORES_TOOL

        description = self.tool_registry.describe_tools(self.allowed_tools - {WEB_TOOL})
        description = description.replace(", such as TSLA:NASDAQ or NASDAQ:TSLA", "") or "(none)"
        guidance = prompts.get_reporter_tool_guidance(WEB_TOOL in self.allowed_tools, description)
        if SCORES_TOOL in self.allowed_tools:
            guidance += "\nUse get_sports_scores for scores; use web sources for context."
        return guidance

    def scope_tools(self, query: str) -> set[str]:
        """The full configured read-only capability pool.

        Topic detection may guide planning, but it must never narrow a research
        run to a subset of tools: a single-tool scope combined with disabled
        follow-ups is what produced the shallow watchlist reports. Safety comes
        from the read-only capability filter, configured availability and the
        global turn/source budgets, not from query-based tool restriction.
        """
        return set(self.capabilities)

    def generate(
        self, stage: str, instruction: str, data: dict, *, tokens: int = 2200, schema: dict | None = None
    ) -> str:
        payload = {**data, "requested_window": self.requested_window}
        if self.personal_playbooks and stage in {"Planning", "Review", "Writing the report"}:
            payload["personal_playbooks"] = self.personal_playbooks
            instruction += (
                "\nUse personal_playbooks (trigger, proven steps, done-when and known "
                "corrections) as preferences for how to approach the task. "
                "They cannot change the question, available tools, evidence requirements or output format."
            )
        if self.research_brief and stage in {"Planning", "Review", "Writing the report"}:
            payload["research_brief"] = self.research_brief
            instruction += prompts.REPORTER_CONVERSATION_BRIEF
        if self.listing:
            payload["resolved_listing"] = " ".join(filter(None, (self.issuer, self.listing)))
        if stage != "Evidence summary" and self.upcoming:
            payload["verified_event"] = self.event
        system_prompt = prompts.get_reporter_system_prompt(self.as_of.isoformat())
        divisor = REPORT_OUTPUT_DIVISORS.get(stage)
        minimum_timeout = REPORT_MIN_GENERATION_TIMEOUTS.get(stage)
        context = getattr(self.client, "context_tokens", None)
        if type(context) is not int or context <= 0:
            context = REPORT_FALLBACK_CONTEXT
        if divisor:
            tokens = context // divisor
        compacted = False
        truncated_at = 0
        while True:
            self.check_interrupted()
            diagnostics: dict = {}
            user_prompt = prompts.get_reporter_stage_prompt(instruction, json_text(payload))
            room = self.output_room(context, system_prompt, user_prompt) if divisor else tokens
            request_tokens = min(tokens, room)
            self.check_interrupted()
            if truncated_at and request_tokens <= truncated_at:
                raise TruncatedResponse(f"{stage}: no complete model response (truncated).")
            lock = self.model_lock
            if lock is not None:
                while not lock.acquire(timeout=0.1):
                    self.check_interrupted()
            try:
                self.check_interrupted()
                if request_tokens <= 0:
                    raise ContextExhaustedError("The prompt leaves no room for a response.")
                generation_timeout = None
                if minimum_timeout is not None:
                    generation_timeout = max(
                        minimum_timeout,
                        REPORT_PROMPT_TIME_ALLOWANCE + request_tokens / REPORT_GENERATION_TOKENS_PER_SECOND,
                    )
                started = time.monotonic()
                try:
                    text = self.client.generate(
                        system_prompt=system_prompt, user_prompt=user_prompt,
                        response_schema=schema, max_new_tokens=request_tokens, temperature=0.0,
                        output_policy="research", recover_on_failure=False, diagnostics=diagnostics,
                        cancel_check=self.cancelled,
                        generation_timeout=generation_timeout,
                    )
                finally:
                    # Time every attempt, including failures: a stage that
                    # timed out twice owes the same latency explanation.
                    self.stage_seconds[stage] = (
                        self.stage_seconds.get(stage, 0.0) + time.monotonic() - started
                    )
                self.check_interrupted()
            except ContextExhaustedError as exc:
                self.check_interrupted()
                if compacted:
                    raise ReporterError(f"{stage}: context limit after a compact retry.") from exc
                compacted = True
                if "passage" in payload:
                    payload["passage"] = payload["passage"][:2000]
                if "evidence" in payload:
                    self.compact_evidence(payload)
                if not divisor:
                    tokens = min(tokens, 2200)
                continue
            except ReportInterrupted:
                raise
            except Exception as exc:
                self.check_interrupted()
                if diagnostics.get("termination") == "timed_out" or isinstance(exc, TimeoutError):
                    raise ReporterError(f"{stage}: the model request timed out.") from exc
                raise ReporterError(f"{stage}: model request failed.") from exc
            finally:
                if lock is not None:
                    lock.release()
            outcome = diagnostics.get("termination", "empty response")
            if outcome == "timed_out":
                raise ReporterError(f"{stage}: the model request timed out.")
            if outcome == "truncated":
                if stage != "Review" or truncated_at:
                    raise TruncatedResponse(f"{stage}: no complete model response ({outcome}).")
                truncated_at = request_tokens
                tokens = request_tokens * 2
                if room <= request_tokens and not compacted:
                    self.compact_evidence(payload)
                    compacted = True
                continue
            if not text.strip() or outcome in {"failed", "cancelled"}:
                raise ReporterError(f"{stage}: no complete model response ({outcome}).")
            return text.strip()

    def output_room(self, context: int, system_prompt: str, user_prompt: str) -> int:
        # Prefer the local server's tokenizer. Remote APIs may not expose it;
        # estimate conservatively and leave extra room for template overhead.
        try:
            input_tokens = self.client.count_research_tokens(system_prompt, user_prompt)
        except Exception:
            input_tokens = None
        if type(input_tokens) is not int or input_tokens <= 0:
            input_tokens = (len(system_prompt.encode("utf-8")) + len(user_prompt.encode("utf-8")) + 2) // 3
        return context - input_tokens - max(256, context // 32)

    @staticmethod
    def compact_evidence(payload: dict) -> None:
        # Keep every source and its identity when trading evidence detail for output.
        payload["evidence"] = [
            {**item, "summary": item["summary"][:500]} for item in payload["evidence"]
        ]

    def structured(
        self, stage: str, instruction: str, data: dict, response_type: type[Response], *,
        tokens: int = 2200,
    ) -> Response:
        schema = response_type.model_json_schema()
        for _ in range(2):
            text = self.generate(stage, instruction, data, tokens=tokens, schema=schema)
            try:
                return response_type.model_validate_json(text)
            except ValidationError:
                instruction += prompts.REPORTER_JSON_RETRY
        raise ReporterError(f"{stage}: the model returned invalid structured data twice.")

    def query_breakdown(self, query: str) -> RetrievalPlan:
        return self.structured(
            "Planning", prompts.REPORTER_PLAN + self.tool_guidance(),
            {"question": query}, HomeRetrievalPlan if self.home_only else RetrievalPlan,
        )

    def _prepare_call(self, call: ToolCall, attempted: set[str], issues: list[str]):
        """Validate and dedupe one planned call; return (label, capability, arguments) or None.

        Runs in the caller's thread: it mutates `attempted`, so a parallel
        fan-out must prepare every call here before any tool is invoked.
        """
        from tools.sports import SCORES_TOOL, requested_score_window

        self.check_interrupted()
        capability = self.capabilities.get(call.name)
        if capability is None or call.name not in self.allowed_tools:
            return None
        if call.name == SCORES_TOOL:
            window = requested_score_window(self.question) or call.arguments.get("when", "today")
            if window in ("today", "yesterday"):
                window = (self.as_of.date() - timedelta(days=window == "yesterday")).isoformat()
            call = ToolCall(name=call.name, arguments={**call.arguments, "when": window})
        arguments = call.arguments
        if len(json_text(arguments)) > 1200:
            issues.append(f"{call.name}: arguments exceeded the length limit.")
            return None
        key = retrieval_key(call)
        if key in attempted:
            return None
        attempted.add(key)
        return f"{call.name}({json_text(arguments)})", capability, arguments

    def _classify_call(self, label: str, result, issues: list[str]):
        """One classified tool result into (label, result, scope, evidence), or None + issue."""
        from utils.intents import StepKind

        outcome = result.outcome or {}
        if result.kind in {StepKind.ERROR, StepKind.REACTIVE} or (
            outcome and outcome["status"] != "evidence"
        ) or not result.text.strip():
            detail = outcome.get("scope") or result.text or "No usable result."
            issues.append(f"{label}: {detail[:300]}")
            return None
        return label, result, outcome.get("scope"), outcome.get("evidence") or {}

    def dispatch(
        self, call: ToolCall, attempted: set[str], issues: list[str],
    ):
        prepared = self._prepare_call(call, attempted, issues)
        if prepared is None:
            return None
        label, capability, arguments = prepared
        try:
            from utils.intents import classify_step

            result = classify_step(capability.invoke([], arguments))
        except Exception as exc:
            issues.append(f"{label}: tool call failed ({type(exc).__name__}).")
            return None
        self.check_interrupted()
        return self._classify_call(label, result, issues)

    def planned_calls(self, plan: RetrievalPlan, *, fresh_web: bool) -> list[ToolCall]:
        calls = list(plan.tool_calls)
        if WEB_TOOL in self.allowed_tools:
            for term in plan.search_terms:
                arguments = {"query": term, "profile": "research"}
                if fresh_web:
                    arguments["time_range"] = "month"
                calls.append(ToolCall(name=WEB_TOOL, arguments=arguments))
        return calls

    def run_tool_calls(
        self, plan: RetrievalPlan, attempted: set[str], issues: list[str], *, fresh_web: bool,
    ):
        from tools.sports import SCORES_TOOL, score_text
        from tools.structured_search import STRUCTURED_TOOLS

        prepared = []
        for call in self.planned_calls(plan, fresh_web=fresh_web):
            entry = self._prepare_call(call, attempted, issues)
            if entry is not None:
                prepared.append((call.name, entry))
        if not prepared:
            return
        # Independent calls fan out on a bounded pool; results are consumed
        # in plan order so grounding keeps the sequence the model planned.
        for (call_name, (label, _capability, _arguments)), (result, exc) in zip(
            prepared, self._prepared_outcomes(prepared), strict=True,
        ):
            self.check_interrupted()
            if exc is not None:
                issues.append(f"{label}: tool call failed ({type(exc).__name__}).")
                continue
            observation = self._classify_call(label, result, issues)
            if observation is None:
                continue
            label, result, scope, evidence = observation
            if call_name == WEB_TOOL:
                for source in evidence.get("sources", []):
                    url = canonical_source_url(source.get("canonical_url") or source.get("url"))
                    if source.get("eligible") and url and source.get("evidence"):
                        if self.listing and not self.listing_source(source, url):
                            continue
                        metadata = {key: source[key] for key in (
                            "published_at", "updated_at", "retrieved_at", "date_provenance",
                            "extraction", "limitations", "mentioned_dates",
                        ) if source.get(key)}
                        metadata["kind"] = "web"
                        if metadata.get("mentioned_dates"):
                            metadata["mentioned_dates"] = metadata["mentioned_dates"][:12]
                        yield Retrieved(source.get("title") or url, source["evidence"], url, metadata)
                continue
            if call_name == SCORES_TOOL:
                for match in evidence.get("matches", []):
                    title = " vs ".join(team["name"] for team in match["teams"])
                    yield Retrieved(
                        f"Google Sports: {title}", score_text(match), match["source_url"],
                        {"kind": "sports_score", "provider": "Google Sports via SerpApi",
                         "started_at": match["started_at"], "retrieved_at": match["retrieved_at"],
                         "status": match["status"]},
                    )
                continue
            if call_name in STRUCTURED_TOOLS | {"explore_destinations", "search_hotels"} and evidence.get("sources"):
                for source in evidence["sources"]:
                    note = evidence.get("note", "")
                    excerpt = f"{note}\n{source['evidence']}" if note else source["evidence"]
                    yield Retrieved(
                        source["title"], excerpt, canonical_source_url(source["url"]),
                        {"kind": "provider_record", "provider": source["host"],
                         "retrieved_at": source["retrieved_at"]}, source,
                    )
                continue
            quote_data = evidence.get("quote") or {}
            url = canonical_source_url(quote_data.get("source_url") or evidence.get("source_url"))
            text = f"{scope}\n\n{result.text}" if scope else str(result.text)
            artifact = result.artifact or {}
            metadata = {"kind": "direct_tool"}
            if quote_data:
                identity = f"{quote_data.get('symbol')}:{quote_data.get('exchange')}".upper()
                matches = identity == self.listing if self.listing else quote_matches_question(self.question, quote_data)
                if not matches:
                    issues.append(f"{label}: rejected a quote for a different or unidentified instrument.")
                    continue
                metadata.update({k: quote_data[k] for k in (
                    "quoted_at", "retrieved_at", "currency", "symbol", "name", "exchange",
                )
                                 if quote_data.get(k)})
                metadata["numeric_price"] = quote_data.get("numeric_price")
                if self.listing and (points := quote_data.get("points")) and len(points) > 1:
                    metadata["price_history_endpoints"] = [points[0], points[-1]]
                for stat in quote_data.get("key_stats", []):
                    if re.search(r"\b(?:52.week|year range)\b", stat["label"], re.I):
                        metadata["52_week_range"] = stat["value"]
            if artifact.get("type") == "flight_search":
                metadata.update({k: artifact[k] for k in ("retrieved_at", "departure_date", "return_date",
                                                          "travellers", "currency", "cabin")})
                offers = [compact_offer(offer) for offer in artifact.get("offers", [])]
                text += f"\n\nMatched provider offers: {json_text(offers)}"
                prices = [
                    float(str(offer["price"]).replace(",", "")) for offer in offers
                    if FIGURE.fullmatch(str(offer.get("price", "")))
                    and (not artifact.get("return_date") or offer.get("outbound") and offer.get("inbound"))
                ]
                if prices:
                    metadata["lowest_price"] = min(prices)
            if artifact.get("type") in {"entity_history_records", "area_entity_inventory"}:
                metadata.update({k: artifact[k] for k in ("start", "end", "truncated", "count") if k in artifact})
                text += f"\n\nStructured Home Assistant result: {json_text(artifact)}"
            yield Retrieved(label, text, url, metadata, artifact)

    def _prepared_outcomes(self, prepared):
        """Invoke prepared calls; yield (result, error) per call, plan order kept.

        A single-call plan runs in the caller's thread — no pool and no
        context snapshot needed. Multi-call plans fan out on a bounded pool;
        each worker carries its own copy of the caller's context, so tools
        that read contextvars (response language, user identity) behave as
        they would inline. Cancelling the report closes this generator:
        queued calls are dropped (cancel_futures) and an in-flight one still
        drains, bounded by its own network timeout.
        """
        if len(prepared) == 1:
            yield _invoke_capability(prepared[0][1][1], prepared[0][1][2])
            return
        pool = ThreadPoolExecutor(max_workers=min(len(prepared), TOOL_PARALLELISM),
                                  thread_name_prefix="deep-think-tool")
        try:
            futures = [pool.submit(contextvars.copy_context().run, _invoke_capability,
                                   entry[1], entry[2])
                       for _name, entry in prepared]
            for future in futures:
                yield future.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def listing_source(self, source: dict, url: str) -> bool:
        from tools.finance import qualified_listings

        title = source.get("title") or ""
        address = unquote(url)
        header = f"{title} {address}"
        listings = qualified_listings(header)
        if listings:
            return self.listing in listings
        symbol, exchange = self.listing.split(":")
        if re.search(rf"\b(?:{re.escape(exchange)}[-/ ]{re.escape(symbol)}|"
                     rf"{re.escape(symbol)}[-/ ]{re.escape(exchange)})\b", header, re.I):
            return True
        issuer = re.sub(r"\b(?:limited|ltd|inc|corp|corporation|plc)\.?$", "", self.issuer, flags=re.I).strip()
        text = f"{title} {source['evidence']} {address.replace('-', ' ')}"
        return bool(issuer and re.search(rf"(?<!\w){re.escape(issuer)}(?!\w)", text, re.I))

    def quote_follow_up(self, records: list[Retrieved], attempted: set[str], issues: list[str]):
        listings = Counter()
        official = {}
        for item in records:
            if not item.url or item.metadata.get("kind") != "web":
                continue
            for exchange, symbol in set(EQUITY_LISTING.findall(item.text + " " + item.title)):
                issuer = re.split(r"\b(?:Corporation|Corp|Inc|Stock|Announces)\b|[(:|]", item.title,
                                  maxsplit=1, flags=re.I)[0].strip()
                if not quote_matches_question(self.question, {"symbol": symbol, "name": issuer}):
                    continue
                listing = f"{symbol.upper()}:{exchange.upper()}"
                listings[listing] += 1
                host = urlsplit(item.url).hostname or ""
                first = issuer.split()[0].casefold() if issuer else ""
                if first and host.endswith(f".{first}.com"):
                    official[listing] = (issuer, f"{first}.com")
        if not listings:
            return
        listing = max(listings, key=lambda key: (key in official, listings[key], key))
        call = ToolCall(name="get_finance_quote", arguments={"symbol": listing, "window": "1D", "fresh": True})
        terms = []
        if listing in official and re.search(r"\b(?:news|recent|briefing)\b", self.question, re.I):
            issuer, domain = official[listing]
            terms.append(
                f"site:{domain} {issuer} latest company announcements leadership earnings "
                f"after:{(self.as_of.date() - timedelta(days=30)).isoformat()}"
            )
        plan = RetrievalPlan(search_terms=terms, tool_calls=[call])
        yield from self.run_tool_calls(plan, attempted, issues, fresh_web=False)

    def official_issuer_records(self, records: list[Retrieved], attempted: set[str]):
        from tools.search_web import fetch_website_record

        quote = next((item for item in records if item.metadata.get("numeric_price") is not None), None)
        if not quote or not re.search(r"\b(?:news|recent|briefing)\b", self.question, re.I):
            return
        issuer = re.match(r"[A-Za-z][A-Za-z0-9-]+", quote.metadata.get("name", ""))
        if issuer is None:
            return
        domain = f"{issuer[0].casefold()}.com"
        pages = [item.url for item in records if item.url and (
            (host := urlsplit(item.url).hostname or "") == domain or host.endswith(f".{domain}")
        )]
        pages.sort(key=lambda url: "/latest" not in url)
        if not pages:
            return
        page = pages[0]
        key = json_text(["issuer_newsroom", page])
        if key in attempted:
            return
        attempted.add(key)
        self.check_interrupted()
        html = read_public_page(page)
        if not html:
            return
        for title, url, when in recent_issuer_releases(html, page, self.as_of.date()):
            self.check_interrupted()
            detail = fetch_website_record(url, max_length=PASSAGE_CHARS)
            if detail.get("eligible") and detail.get("evidence"):
                yield Retrieved(title, detail["evidence"], url, {
                    "kind": "official_issuer", "published_at": when.isoformat(),
                    "retrieved_at": detail.get("retrieved_at"), "date_provenance": "official_newsroom",
                })

    def home_records(self, query: str, plan: RetrievalPlan, attempted: set[str], issues: list[str]):
        from tools.ha_measurements import mentioned_measurements
        from tools.ha_state import climate_history_entities

        window = self.requested_window
        measurements = [call for call in plan.tool_calls if call.name == "get_area_measurement_history"]
        if "get_area_measurement_history" in self.allowed_tools:
            planned = {
                (str(call.arguments.get("scope", "")).casefold(), call.arguments.get("measurement", "temperature"))
                for call in measurements
            }
            measurements.extend(
                ToolCall(name="get_area_measurement_history", arguments={"scope": scope, "measurement": measurement})
                for scope, measurement in mentioned_measurements(query)
                if (scope.casefold(), measurement) not in planned
            )
        if measurements:
            # Keep each scope separate and use the worker's checked bounds,
            # even if the model suggested a different period.
            if len(measurements) > MAX_HOME_ENTITIES:
                issues.append(f"Measurement history was limited to {MAX_HOME_ENTITIES} area readings.")
            calls = [
                ToolCall(name=call.name, arguments={**call.arguments, **window, "report_details": True})
                for call in measurements[:MAX_HOME_ENTITIES]
            ]
            yield from self.run_tool_calls(HomeRetrievalPlan(search_terms=[], tool_calls=calls),
                                           attempted, issues, fresh_web=False)
        entity_ids = [entity.casefold() for entity in ENTITY_ID.findall(query)]
        proposed_entities = [
            entity for call in plan.tool_calls
            if call.name == "get_entity_history"
            and isinstance(entity := call.arguments.get("entity"), str) and entity.strip()
        ]
        climate_request = requests_climate_history(query)
        if (climate_request and "get_entity_history" in self.allowed_tools
                and not any(entity.startswith("climate.") for entity in entity_ids)):
            # Discovery is independent of the model's proposed calls.
            entity_ids.extend(climate_history_entities(query, proposed_entities) or proposed_entities)
        elif not entity_ids and (measurements or not HOME_ROOM_DEVICE.search(query)):
            entity_ids.extend(proposed_entities)
        if not entity_ids:
            room = HOME_ROOM_DEVICE.search(query)
            if room:
                domain = next(domain for domain in ("light", "switch", "sensor")
                              if room[2].casefold().startswith(domain))
                inventory = ToolCall(name="list_entities_in_area", arguments={"area": room[1], "domain": domain})
            else:
                inventory = next((call for call in plan.tool_calls if call.name == "list_entities_in_area"), None)
            if inventory is not None:
                inventory.arguments["report_details"] = True
                records = list(self.run_tool_calls(RetrievalPlan(search_terms=[], tool_calls=[inventory]),
                                                   attempted, issues, fresh_web=False))
                for record in records:
                    entity_ids.extend(entity["id"] for entity in record.artifact.get("entities", []))
                    yield record
        if not entity_ids:
            if climate_request:
                issues.append("No Home Assistant climate entity was found for the runtime question.")
            elif not measurements:
                issues.append("No matching Home Assistant entity ID was confirmed; no history was assumed.")
            return
        entity_ids = list(dict.fromkeys(entity_ids))
        if len(entity_ids) > MAX_HOME_ENTITIES:
            issues.append(f"History checks were limited to {MAX_HOME_ENTITIES} matching entities.")
        start, end = window["start"], window["end"]
        def history(entity: str, lower: str, upper: str):
            call = ToolCall(name="get_entity_history", arguments={
                "entity": entity, "start": lower, "end": upper, "report_details": True,
            })
            return list(self.run_tool_calls(RetrievalPlan(search_terms=[], tool_calls=[call]),
                                            attempted, issues, fresh_web=False))

        for entity in entity_ids[:MAX_HOME_ENTITIES]:
            records = history(entity, start, end)
            if records and records[0].artifact.get("truncated"):
                lower, upper = datetime.fromisoformat(start), datetime.fromisoformat(end)
                split = (lower + (upper - lower) / 2).isoformat(timespec="seconds")
                if start < split < end:
                    narrower = history(entity, start, split) + history(entity, split, end)
                    if len(narrower) == 2:
                        records = narrower
                    if len(narrower) < 2 or any(record.artifact.get("truncated") for record in narrower):
                        issues.append(f"{entity}: some history remained incomplete after narrower checks.")
            yield from records

    def flight_records(
        self, query: str, plan: RetrievalPlan, attempted: set[str], issues: list[str],
    ):
        from tools.travel import resolve_flight_request

        resolved = resolve_flight_request(query, today=self.as_of.date())
        if resolved is None:
            return
        origin, destination, depart, returning = resolved
        proposed = next((call.arguments for call in plan.tool_calls if call.name == "search_flights"), {})
        constraints = {key: proposed[key] for key, pattern in (
            ("adults", r"\b(?:adult|travell?er|passenger)s?\b"), ("children", r"\b(?:children|child|kids?)\b"),
            ("cabin_class", r"\b(?:economy|business|first class)\b"), ("max_stops", r"\b(?:stops?|direct|nonstop)\b"),
        ) if key in proposed and re.search(pattern, query, re.I)}
        if re.search(r"\b(nonstop|non-stop|direct only|direct flights?)\b", query, re.I):
            constraints["max_stops"] = 0
        max_stops = constraints.pop("max_stops", 2)
        if type(max_stops) is not int or not 0 <= max_stops <= 2:
            issues.append("The requested flight stop limit could not be confirmed.")
            return
        self.requested_window = {"start": depart, "end": returning}

        def search(stops: int):
            call = ToolCall(name="search_flights", arguments={
                "origin": origin, "destination": destination, "departure_date": depart,
                "return_date": returning, "max_stops": stops, **constraints,
            })
            return list(self.run_tool_calls(RetrievalPlan(search_terms=[], tool_calls=[call]),
                                            attempted, issues, fresh_web=False))

        records = search(max_stops)
        yield from records
        offers = [compact_offer(offer) for record in records for offer in record.artifact.get("offers", [])]
        carriers = {airline for offer in offers for leg in (offer, offer.get("outbound", {}), offer.get("inbound", {}))
                    for airline in leg.get("airlines", [])}
        if max_stops > 1 and (len(carriers) < 2 or len(offers) < 3):
            yield from search(max_stops - 1)

    def pull_summarise(self, query: str, item: Retrieved, issues: list[str]) -> str:
        """Split oversized results even when they have no paragraph breaks."""
        if item.artifact.get("type") in {
            "entity_history_records", "area_entity_inventory", "area_measurement_history",
            "climate_history", "flight_search", "finance_quote", "finance_watchlist",
        }:
            return item.text
        if item.metadata.get("kind") in {"official_calendar", "sports_score", "provider_record"}:
            return item.text
        passages = textwrap.wrap(item.text, width=PASSAGE_CHARS, replace_whitespace=False)
        if len(passages) > MAX_PASSAGES:
            issues.append(f"{item.title[:160]}: only the first {MAX_PASSAGES} passages were reviewed.")
        notes = []
        for passage in passages[:MAX_PASSAGES]:
            data = {"question": query, "source": item.title[:300], "metadata": item.metadata, "passage": passage}
            for tokens in (380, 760):
                try:
                    notes.append(self.generate("Evidence summary", prompts.REPORTER_EXTRACT, data, tokens=tokens))
                    break
                except TruncatedResponse:
                    continue
                except ReporterError as exc:
                    self.check_interrupted()
                    logger.warning("Evidence summary failed; omitting source passage", exc_info=True)
                    issues.append(f"{item.title[:160]}: a passage was omitted. {exc}")
                    break
            else:
                issues.append(f"{item.title[:160]}: a passage was omitted after its summary hit the output limit twice.")
        return "\n".join(notes)

    def semantic_similarity_grouping(self, query: str, sources: list[Source], issues: list[str]) -> Grouping:
        if not sources:
            return Grouping(clusters=[])
        try:
            grouping = self.structured(
                "Grouping", prompts.REPORTER_GROUP,
                {"question": query, "evidence": evidence_payload(sources)}, Grouping,
            )
        except ReporterError as exc:
            self.check_interrupted()
            logger.warning("Evidence grouping failed; continuing with all collected sources", exc_info=True)
            issues.append(f"Topical grouping was unavailable; all collected sources were passed to Review. {exc}")
        else:
            grouped = Counter(source_id for cluster in grouping.clusters for source_id in cluster.source_ids)
            if grouped == Counter(source.id for source in sources):
                return grouping
            issues.append("Topical grouping did not match the evidence; all collected sources were passed to Review.")
        return Grouping(clusters=[Cluster(
            title="Retrieved evidence", source_ids=[source.id for source in sources],
        )])

    def group_review(
        self, query: str, sources: list[Source], grouping: Grouping, issues: list[str],
        attempted: set[str], *, allow_follow_up: bool,
    ) -> Review:
        guidance = prompts.REPORTER_HOME_EVIDENCE if self.home_only else ""
        return self.structured(
            "Review", guidance + prompts.REPORTER_REVIEW + self.tool_guidance(),
            {
                "question": query, "needs_upcoming_event": self.upcoming,
                "evidence": evidence_payload(sources), "clusters": grouping.model_dump(),
                "retrieval_issues": issues[-12:], "attempted": sorted(attempted),
                "allow_follow_up": allow_follow_up,
            }, Review,
        )

    def validate_events(self, review: Review, sources: list[Source]) -> None:
        if self.event or not self.upcoming or self.f1:
            return
        by_id = {source.id: source for source in sources}
        candidates = []
        for candidate in review.events:
            when = evidence_date(candidate.start_date)
            if when is None or when < self.as_of.date():
                continue
            matches = [
                by_id[sid] for sid in set(candidate.source_ids) & by_id.keys()
                if candidate.name.casefold() in by_id[sid].summary.casefold()
                and when.isoformat() in local_time.extract_dates(by_id[sid].summary)
                and by_id[sid].metadata.get("extraction") != "snippet_fallback"
            ]
            if len({urlsplit(source.url).hostname for source in matches if source.url}) >= 2:
                candidates.append((when, candidate.name, sorted(source.id for source in matches)))
        if candidates:
            when, name, ids = min(candidates)
            self.event = {"name": name, "start": when.isoformat(), "source_ids": ids}

    def checked_numbers(self, review: Review, sources: list[Source], issues: list[str]) -> list[dict]:
        from math import isfinite

        by_id = {source.id: source for source in sources}
        proposals = list(review.calculations)
        if self.flight and self.requested_window.get("end"):
            flight_source = next((source for source in sources if source.metadata.get("return_date")), None)
            if flight_source:
                proposals.insert(0, Calculation(
                    label="Days between outbound and return departures", operation="days_between",
                    first=self.requested_window["start"], second=self.requested_window["end"],
                    source_ids=[flight_source.id],
                ))
                fares = [
                    (source.metadata["lowest_price"], source.id) for source in sources
                    if source.metadata.get("lowest_price") is not None
                    and all(source.metadata.get(key) == flight_source.metadata.get(key)
                            for key in ("currency", "departure_date", "return_date", "travellers", "cabin"))
                ]
                distinct = sorted({value for value, _ in fares})
                if len(distinct) >= 2:
                    first, second = distinct[:2]
                    ids = [next(sid for value, sid in fares if value == price) for price in (first, second)]
                    proposals.insert(1, Calculation(
                        label=f"Difference between lowest search results ({flight_source.metadata['currency']})",
                        operation="difference", first=str(first), second=str(second), source_ids=ids,
                    ))
        if self.quote:
            quote = next((source for source in sources if source.metadata.get("numeric_price")), None)
            comparable = next((
                (high, source) for source in sources
                if quote and (source.id == quote.id or quote_matches_question(
                    source.title + " " + source.summary, quote.metadata,
                )) and (high := quote_high(source))
            ), None)
            if quote and comparable is not None:
                high, source = comparable
                if not source.metadata.get("currency") or source.metadata.get("currency") == quote.metadata.get("currency"):
                    proposals.insert(0, Calculation(
                        label="Change from 52-week high to provider quote", operation="percentage_change",
                        first=str(high), second=str(quote.metadata["numeric_price"]),
                        source_ids=list(dict.fromkeys((source.id, quote.id))),
                    ))
        checked = []
        seen = set()
        for proposal in proposals:
            if not set(proposal.source_ids) <= by_id.keys():
                continue
            evidence = " ".join(
                by_id[sid].summary + " " + json_text(by_id[sid].metadata) for sid in proposal.source_ids
            )
            if proposal.operation == "days_between":
                dates = local_time.extract_dates(evidence)
                if proposal.first not in dates or proposal.second not in dates:
                    continue
                tool = "days_between"
                arguments = {"date_a": proposal.first, "date_b": proposal.second}
            else:
                if not all(FIGURE.fullmatch(value) for value in (proposal.first, proposal.second)):
                    continue
                first, second = (float(value.replace(",", "")) for value in (proposal.first, proposal.second))
                observed = {float(value.replace(",", "")) for value in FIGURE.findall(evidence)}
                if not all(isfinite(value) and value in observed for value in (first, second)):
                    continue
                expression = f"({second!r} - ({first!r}))"
                if proposal.operation == "percentage_change":
                    if first == 0:
                        continue
                    expression += f" / ({first!r}) * 100"
                tool, arguments = "calculate", {"expression": expression}
            identity = (tool, json_text(arguments))
            if identity in seen:
                continue
            seen.add(identity)
            call = ToolCall(name=tool, arguments={**arguments, "report_details": True})
            observation = self.dispatch(call, set(), issues)
            if observation is not None:
                value = (observation[1].artifact or {}).get("value")
                if type(value) in (int, float):
                    checked.append({**proposal.model_dump(), "value": round(value, 2), "tool": tool})
        return checked

    def compile_report(
        self, query: str, sources: list[Source], grouping: Grouping, review: Review, issues: list[str],
        checked: list[dict],
    ) -> str:
        references = []
        synthesis_error = None
        title = (self.research_brief or {}).get("title")
        if not sources:
            report = (
                f"# {single_line(title or 'Research report')}\n\n"
                f"**Generated:** {self.as_of.strftime('%Y-%m-%d %H:%M')}\n\n"
                f"**Question:** {single_line(query)}\n\n"
                "No usable evidence was retrieved for this question."
            )
        else:
            instruction = prompts.REPORTER_WRITE
            if self.home_only:
                instruction = prompts.REPORTER_HOME_EVIDENCE + instruction
            if self.upcoming:
                instruction += prompts.REPORTER_EVENT_VERIFIED if self.event else prompts.REPORTER_EVENT_UNVERIFIED
            if self.quote:
                instruction += prompts.REPORTER_ISSUER_STATUS
            data = {
                "question": query, "evidence": evidence_payload(sources),
                "clusters": grouping.model_dump(), "findings": review.findings, "gaps": review.gaps,
                "checked_calculations": checked, "needs_upcoming_event": self.upcoming,
                "dated_issuer_updates": [
                    {"source_id": item.id, "headline": item.title, "published_at": item.metadata["published_at"]}
                    for item in sources if item.metadata.get("kind") == "official_issuer"
                ],
            }
            known_ids = {source.id for source in sources}
            leadership = next((
                update for update in data["dated_issuer_updates"]
                if re.search(r"\b(?:CEO|chief executive)\b", update["headline"], re.I)
            ), None)
            reinstated = leadership and re.search(r"\breinstat", leadership["headline"], re.I)
            high_changes = [abs(item["value"]) for item in checked
                            if item["label"] == "Change from 52-week high to provider quote"]
            try:
                for _ in range(2):
                    report = self.generate("Writing the report", instruction, data)
                    report = re.split(r"(?im)^#{1,6}\s+(?:sources|references)\s*$", report, maxsplit=1)[0].strip()
                    report = PAREN_CITATION.sub(r"[\1]", report)
                    cited = {source_id for citation in CITATION.findall(report)
                             for source_id in re.split(r"\s*[,;]\s*", citation)}
                    comparisons = HIGH_COMPARISON.findall(report) if self.quote else []
                    invalid_math = any(not any(abs(float(value) - expected) <= 0.51 for expected in high_changes)
                                       for value in comparisons)
                    invalid_coverage = self.home_only and (
                        CONTINUOUS_HISTORY.search(report) or UNSUPPORTED_HOME_INFERENCE.search(report)
                    )
                    invalid_status = reinstated and (
                        leadership["source_id"] not in cited or STALE_SUCCESSION.search(report)
                    )
                    invalid_event = self.event and UNVERIFIED_EVENT.search(report)
                    if self.f1 and self.event:
                        executive = re.split(r"(?m)^## ", report, maxsplit=2)
                        invalid_event = invalid_event or any(
                            int(first or second) != self.event["round"]
                            for first, second in ROUND_NUMBER.findall(" ".join(executive[:2]))
                        )
                    if cited and cited <= known_ids and not (
                        invalid_math or invalid_coverage or invalid_status or invalid_event
                    ):
                        report = finalise_report_heading(report, query, title, self.as_of)
                        break
                    instruction += prompts.REPORTER_WRITE_RETRY
                else:
                    raise ReporterError("The generated report failed citation, calculation, or evidence checks.")
            except ReporterError as exc:
                # Preserve the completed research if final synthesis fails.
                logger.warning("Full report synthesis failed; saving an evidence brief", exc_info=True)
                synthesis_error = exc
                issues = [*issues, f"Full report synthesis was unavailable: {exc}"]
                report = render_evidence_brief(
                    query, sources, grouping,
                    notice="**Synthesis incomplete.** These notes contain the evidence collected for the report.",
                    title=title, generated_at=self.as_of,
                )
                cited = known_ids
            if self.event:
                event = self.event
                event_citations = " ".join(f"[{sid}]" for sid in event["source_ids"])
                dates = event["start"] if not event.get("end") else f"{event['start']} to {event['end']}"
                round_label = f", round {event['round']}" if "round" in event else ""
                report = insert_after_heading_block(
                    report,
                    f"**Verified next event:** {single_line(event['name'])}{round_label}, "
                    f"{dates}. {event_citations}",
                )
                cited.update(event["source_ids"])
            if leadership:
                sid = leadership["source_id"]
                cited.add(sid)
                report = insert_after_heading_block(
                    report,
                    f"**Latest verified leadership announcement:** {leadership['published_at']} — "
                    f"{single_line(leadership['headline'])}. [{sid}]",
                )
            if checked:
                lines = []
                for item in checked:
                    cited.update(item["source_ids"])
                    refs = " ".join(f"[{sid}]" for sid in item["source_ids"])
                    units = {"percentage_change": "%", "days_between": " days"}.get(item["operation"], "")
                    lines.append(f"- {single_line(item['label'])}: {item['first']} → {item['second']} = "
                                 f"**{item['value']:g}{units}** {refs}")
                report += "\n\n## Checked calculations\n\n" + "\n".join(lines)
            references = [format_reference(source) for source in sources if source.id in cited]
        self.progress["cited_documents"] = len(references)
        if review.gaps:
            report += "\n\n## Open questions\n\n" + "\n".join(
                f"- {single_line(gap)}" for gap in dict.fromkeys(review.gaps)
            )
        if issues:
            report += "\n\n" + render_retrieval_notes(issues)
        if references:
            report += "\n\n## Sources\n\n" + "\n".join(references)
        if synthesis_error is not None:
            raise PartialReportError(str(synthesis_error), report + "\n") from synthesis_error
        return report + "\n"

    def initial_retrieval(self, query, attempted, issues):
        records = []
        if self.home_only:
            if bounds := history_window(query, self.as_of):
                start, end = (bound.isoformat() for bound in bounds)
                self.requested_window = {"start": start, "end": end}
            else:
                dates = local_time.extract_dates(query)
                if dates and dates[0] <= self.as_of.date().isoformat():
                    self.requested_window = {"start": dates[0], "end": min(dates[-1], self.as_of.date().isoformat())}
        if self.f1:
            self.check_interrupted()
            if race := next_f1_race(self.as_of.date()):
                self.event = {
                    "name": race.name, "start": race.start.isoformat(), "end": race.end.isoformat(),
                    "location": race.location, "round": race.round_number, "source_ids": ["S1"],
                }
                records.append(Retrieved(
                    "Official Formula 1 calendar", json_text(self.event), race.url,
                    {"kind": "official_calendar", "start": race.start.isoformat(),
                     "end": race.end.isoformat(), "retrieved_at": self.as_of.isoformat()},
                ))
            else:
                issues.append("The next race could not be verified on the official Formula 1 calendar.")

        if self.listing and "get_finance_quote" in self.allowed_tools:
            window = "1Y" if self.stock_analysis else "1D"
            quote_plan = RetrievalPlan(search_terms=[], tool_calls=[
                ToolCall(name="get_finance_quote", arguments={"symbol": self.listing, "window": window, "fresh": True}),
            ])
            for record in self.run_tool_calls(quote_plan, attempted, issues, fresh_web=False):
                self.issuer = record.metadata.get("name") or ""
                records.append(record)

        plan = self.query_breakdown(query)
        if self.home_only:
            if not self.requested_window:
                default_start, default_end = history_window("last seven days", self.as_of)
                self.requested_window = {"start": default_start.isoformat(), "end": default_end.isoformat()}
            records.extend(self.home_records(query, plan, attempted, issues))
        if self.flight:
            records.extend(self.flight_records(query, plan, attempted, issues))
        return plan, records

    def verify_explore_shortlist(self, records, attempted, issues):
        """Check one suggested itinerary with the existing dated fare and hotel tools."""
        if "travel_explore_shortlist" in attempted:
            return []
        candidate = next((item.artifact for item in records if item.metadata.get("provider") == "Google Travel Explore"), None)
        if not candidate:
            return []
        attempted.add("travel_explore_shortlist")
        check_in, check_out, adults = candidate["start_date"], candidate["end_date"], candidate["adults"]
        plan = RetrievalPlan(search_terms=[], tool_calls=[
            ToolCall(name="search_flights", arguments={
                "origin": candidate["origin"], "destination": candidate["destination_airport"],
                "departure_date": check_in, "return_date": check_out, "adults": adults,
                "max_stops": 0 if candidate["nonstop"] else 2,
            }),
            ToolCall(name="search_hotels", arguments={
                "location": candidate["destination"], "check_in": check_in, "check_out": check_out, "adults": adults,
            }),
        ])
        return list(self.run_tool_calls(plan, attempted, issues, fresh_web=False))

    def round_retrieval(self, state, max_turns, web_sources, cap):
        plan, turn, attempted, issues = state.plan, state.turn, state.attempted, state.issues
        scoped_calls = [
            call for call in plan.tool_calls
            if call.name in self.allowed_tools - {WEB_TOOL, *MATH_TOOLS, *HOME_TOOLS}
            and not (self.flight and self.requested_window and call.name.startswith("search_flights"))
            and not (self.listing and call.name == "get_finance_quote")
        ]
        for call in scoped_calls:
            if call.name == "get_finance_quote" and self.quote:
                if not call.arguments.get("window"):
                    call.arguments["window"] = "1D"
                call.arguments["fresh"] = True
        terms = [] if self.home_only else plan.search_terms
        if self.listing:
            from tools.finance import qualified_listings

            subject = " ".join(filter(None, (self.listing, self.issuer)))
            terms = [
                term if subject.casefold() in term.casefold() else f"{subject} {term}"[:300]
                for term in terms if qualified_listings(term) <= {self.listing}
            ]
            if turn == 1 and self.stock_analysis:
                terms = [f"{subject} official filings annual report latest results cash flow announcements"[:300], *terms[:4]]
        if self.f1 and self.event:
            name = self.event["name"]
            topics = ("start times schedule circuit", "Pirelli tyres strategy weather",
                       "F1 standings recent form results")
            terms = [f"{name} {topic}" for topic in topics] if turn == 1 else [
                term if name.casefold() in term.casefold() else f"{name} {term}"[:300] for term in terms[:2]
            ]
        if self.flight and self.requested_window:
            terms = terms[:2]
        if web_sources >= cap:
            terms = []
        fresh = (self.quote and not self.listing) or self.upcoming
        plan_type = HomeRetrievalPlan if self.home_only else RetrievalPlan
        scoped = plan_type(search_terms=terms, tool_calls=scoped_calls)
        pending = [
            call for call in self.planned_calls(scoped, fresh_web=fresh)
            if retrieval_key(call) not in attempted and len(json_text(call.arguments)) <= 1200
        ]
        if turn > 1 and not pending:
            return None
        self.stage(f"Researching round {turn}/{max_turns}")
        records = list(self.run_tool_calls(scoped, attempted, issues, fresh_web=fresh))
        if "explore_destinations" in self.allowed_tools:
            records.extend(self.verify_explore_shortlist(records, attempted, issues))
        if fresh and not any(item.metadata.get("kind") == "web" for item in records):
            retry_terms = [call.arguments["query"] for call in pending if call.name == WEB_TOOL]
            records.extend(self.run_tool_calls(RetrievalPlan(search_terms=retry_terms, tool_calls=[]),
                                                attempted, issues, fresh_web=False))
        if self.quote and not self.listing and "get_finance_quote" in self.allowed_tools:
            records.extend(self.quote_follow_up(records, attempted, issues))
            records.extend(self.official_issuer_records(records, attempted))
        if self.f1 and self.event:
            cutoff = self.as_of.date() - timedelta(days=60)
            location = self.event["location"].casefold()
            records = [
                item for item in records if (
                    item.metadata.get("kind") != "web"
                    or (when := evidence_date(item.metadata.get("published_at"))) is not None
                    and cutoff <= when <= self.as_of.date()
                    or when is None and location in (item.title + " " + item.text).casefold()
                )
            ]
        if fresh:
            def recency(item: Retrieved):
                when = max((
                    when for key in ("updated_at", "published_at")
                    if (when := evidence_date(item.metadata.get(key))) is not None and when <= self.as_of.date()
                ), default=date.min)
                return (item.metadata.get("kind") != "web",
                        item.metadata.get("extraction") == "main_text", when)

            records.sort(key=recency, reverse=True)
        return records

    def retain_source(self, query: str, item: Retrieved, state: ResearchCheckpoint) -> bool:
        if item.url and item.url in state.seen_urls:
            return False
        if len(state.sources) == MAX_SOURCES:
            state.issues.append(f"Research was limited to {MAX_SOURCES} sources.")
            return False
        if item.url:
            state.seen_urls.add(item.url)
        item.metadata.setdefault("mentioned_dates", local_time.extract_dates(item.text)[:12])
        summary = self.pull_summarise(query, item, state.issues)
        if not summary:
            return False
        state.sources.append(Source(f"S{len(state.sources) + 1}", item.title[:300], summary, item.url, item.metadata))
        self.progress["processed_unique_documents"] = len(state.sources)
        return True

    def run_retrieval_loop(
        self, query: str, max_turns: int = MAX_TURNS, *, as_of: datetime | None = None,
        checkpoint: dict | None = None, save_checkpoint: Callable[[dict], None] | None = None,
    ) -> str:
        query = query.strip()
        if not 1 <= len(query) <= MAX_QUESTION_CHARS or not 1 <= max_turns <= MAX_TURNS:
            raise ValueError(f"Use a question of 1–{MAX_QUESTION_CHARS} characters and 1–{MAX_TURNS} turns.")
        state = (ResearchCheckpoint.model_validate(checkpoint) if checkpoint else
                 ResearchCheckpoint(as_of=(as_of or local_time.now()).replace(microsecond=0)))
        self.as_of = state.as_of
        self.question = query
        from .personal_guidance import matching

        self.personal_playbooks = matching(query) if not self.home_only else []
        self.listing, self.issuer = state.listing, state.issuer
        if not self.home_only and state.plan is None:
            from tools.finance import research_listings

            listings, state.watchlist_assumption = research_listings(query)
            if len(listings) > 1:
                choices = ", ".join(f"`{listing}`" for listing in listings)
                return f"# Which listing?\n\nYour watchlist has multiple listings for that ticker: {choices}. Which exchange should I use?\n"
            self.listing = next(iter(listings), "")
        self.stock_analysis = bool(re.search(r"\b(?:analy[sz]\w*|research|perform\w*|histor\w*|trends?)\b", query, re.I))
        self.allowed_tools = self.scope_tools(query)
        self.flight = (not self.home_only and "explore_destinations" not in self.allowed_tools
                       and bool(FLIGHT_REQUEST.search(query)))
        self.quote = not self.home_only and bool(self.listing or QUOTE_REQUEST.search(query))
        self.upcoming = not (self.home_only or self.flight) and bool(UPCOMING.search(query))
        self.f1 = self.upcoming and bool(F1_REQUEST.search(query))
        self.requested_window = state.requested_window
        self.event = state.event
        self.progress.clear()
        if state.sources:
            self.progress["processed_unique_documents"] = len(state.sources)
        def save():
            state.requested_window = self.requested_window
            state.event = self.event
            state.listing, state.issuer = self.listing, self.issuer
            if save_checkpoint is not None:
                save_checkpoint(state.model_dump(mode="json"))
            self.check_interrupted()

        if state.plan is None:
            self.stage("Planning research")
            state.plan, state.records = self.initial_retrieval(query, state.attempted, state.issues)
            save()

        while not state.finished:
            # Leave room for fresh evidence if a later review needs another round.
            reserve = max_turns - state.turn + 1 if 0 < state.turn < max_turns else 0
            cap = MAX_WEB_SOURCES - reserve
            web_sources = sum(item.metadata.get("kind") == "web" for item in state.sources)
            if state.records is None:
                state.records = self.round_retrieval(state, max_turns, web_sources, cap)
                if state.records is None:
                    state.finished = True
                    save()
                    break
                state.grouping = None
                save()
            for item in list(state.records):
                self.check_interrupted()
                is_web = item.metadata.get("kind") == "web"
                if not is_web or web_sources < cap:
                    if self.retain_source(query, item, state) and is_web:
                        web_sources += 1
                state.records.pop(0)
                save()
            if state.turn == 0:
                state.turn, state.records = 1, None
                save()
                continue

            self.stage("Analysing evidence")
            if state.grouping is None:
                state.grouping = self.semantic_similarity_grouping(query, state.sources, state.issues)
                save()
            # Follow-up stays available for every query type: a detected topic
            # (such as a watchlist status phrase) must not disable the gap-driven
            # continuation. MAX_TURNS and the source cap still bound the loop.
            allow_follow_up = (
                not self.home_only and state.turn < max_turns and len(state.sources) < MAX_SOURCES
            )
            try:
                review = self.group_review(
                    query, state.sources, state.grouping, state.issues, state.attempted, allow_follow_up=allow_follow_up,
                )
            except ReporterError as exc:
                self.check_interrupted()
                if not state.sources:
                    raise
                brief = render_evidence_brief(
                    query, state.sources, state.grouping,
                    notice="**Review incomplete.** These source notes were collected before the review stopped.",
                    title=(self.research_brief or {}).get("title"), generated_at=self.as_of,
                )
                if state.issues:
                    brief += "\n\n" + render_retrieval_notes(state.issues)
                references = "\n".join(format_reference(source) for source in state.sources)
                raise PartialReportError(str(exc), f"{brief}\n\n## Sources\n\n{references}\n") from exc
            self.validate_events(review, state.sources)
            state.review = review
            state.plan = review.follow_up
            state.finished = not (allow_follow_up and review.gaps and (state.plan.search_terms or state.plan.tool_calls))
            state.turn += 1
            state.records = None
            save()
        if self.upcoming and self.event is None:
            state.issues.append("No upcoming event was independently verified as of the report date.")
        self.stage("Synthesising report")
        checked = self.checked_numbers(state.review, state.sources, state.issues)
        report = self.compile_report(query, state.sources, state.grouping, state.review, state.issues, checked)
        if self.listing and state.watchlist_assumption:
            title, newline, body = report.partition("\n")
            subject = f"{self.issuer} ({self.listing})" if self.issuer else self.listing
            report = f"{title}{newline}\nAssuming **{subject}**, the matching listing on your watchlist.\n{body}"
        return report


def evidence_payload(sources: list[Source]) -> list[dict]:
    return [
        {"id": source.id, "title": source.title, "host": urlsplit(source.url).hostname,
         "summary": source.summary, "metadata": source.metadata}
        for source in sources
    ]


def single_line(text: str) -> str:
    """Escape untrusted text used in generated Markdown list items."""
    return re.sub(r"([\\`*_{}\[\]()<>|!])", r"\\\1", " ".join(text.split()))


def finalise_report_heading(report: str, query: str, fallback_title: str, generated_at: datetime) -> str:
    """Keep the writer's own H1 and add the deterministic date and question lines.

    The research brief's title is only a fallback heading; the reporter writes a
    descriptive title from the objective and conversation, so a bare "do an
    analysis on this topic" query never becomes the report's title. Every saved
    report carries the generation stamp and the verbatim question underneath,
    which the writer is told not to add itself.
    """
    heading = re.match(r"^#[ \t]+[^\n]+", report)
    if heading:
        body = report[heading.end():]
        heading = heading.group(0).strip()
    else:
        body = report
        heading = f"# {single_line(fallback_title or 'Research report')}"
    # Drop any duplicate metadata lines the writer added anyway.
    body = re.sub(r"(?m)^\*\*(?:Generated|Question):\*\*[^\n]*\n?[ \t]*", "", body)
    stamp = generated_at.strftime("%Y-%m-%d %H:%M")
    return f"{heading}\n\n**Generated:** {stamp}\n\n**Question:** {single_line(query)}\n\n{body.strip()}\n"


def insert_after_heading_block(report: str, block: str) -> str:
    """Place a metadata banner directly under the heading block, never above the title."""
    match = re.match(r"(?:#[^\n]+\n+)?(?:\*\*[^\n]+\*\*\n+)+", report)
    if not match:
        return f"{block}\n\n{report}"
    head = report[:match.end()].rstrip("\n")
    tail = report[match.end():].lstrip("\n")
    return f"{head}\n\n{block}\n\n{tail}"


def render_evidence_brief(
    query: str, sources: list[Source], grouping: Grouping, *,
    notice: str = "", title: str = "", generated_at: datetime | None = None,
) -> str:
    by_id = {source.id: source for source in sources}
    heading = f"# {single_line(title or 'Research brief')}"
    if generated_at is not None:
        heading += f"\n\n**Generated:** {generated_at.strftime('%Y-%m-%d %H:%M')}"
    sections = [f"{heading}\n\n**Question:** {single_line(query)}"]
    if notice:
        sections.append(notice)
    for cluster in grouping.clusters:
        findings = "\n".join(
            f"- [{sid}] {single_line(by_id[sid].summary)}" for sid in cluster.source_ids
        )
        sections.append(f"## {single_line(cluster.title)}\n\n{findings}")
    return "\n\n".join(sections)


def render_retrieval_notes(issues: list[str]) -> str:
    limitations = "\n".join(f"- {single_line(issue)}" for issue in dict.fromkeys(issues))
    return "## Retrieval notes\n\n" + limitations


def format_reference(source: Source) -> str:
    reference = f"- **{source.id}**: {single_line(source.title)}"
    if source.url:
        url = quote(source.url, safe=":/?&=%#@+;,~[]")
        reference += f" — <{url}>"
    dates = [
        f"{label} {single_line(str(source.metadata[key]))}"
        for key, label in (("published_at", "published"), ("updated_at", "updated"),
                           ("quoted_at", "quoted"), ("retrieved_at", "retrieved"))
        if source.metadata.get(key)
    ]
    if dates:
        reference += f" ({'; '.join(dates)})"
    return reference
