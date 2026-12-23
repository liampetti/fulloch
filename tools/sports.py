"""Match scores from Google Sports via SerpApi."""

import re
from datetime import date, datetime, timedelta
from itertools import islice
from urllib.parse import parse_qs, urlencode, urlsplit

from requests import RequestException

from utils import local_time
from utils.locale import household_locale
from utils.response_language import response

from ._serpapi import available, search
from .tool_registry import ThinkingResult, tool

SCORES_TOOL = "get_sports_scores"
_MAX_MATCH_LOOKUPS = 3
_SPORT_CODES = frozenset({"ft", "bs", "bb", "cr", "af", "ih", "rg"})
_IN_PROGRESS = frozenset({"live", "break", "paused"})
_GAME_ID = re.compile(r"/(?:g|m)/[a-z0-9_]+", re.I)
_SCORE = re.compile(r"\d{1,4}(?:\s*[-/–]\s*\d{1,4})?(?:\s*\(\d{1,4}(?:\.\d)?\))?")
_SCORE_REQUEST = re.compile(
    r"\b(?:scores?|scoreboard|results?|who won|who(?: is|['’]s) winning|"
    r"résultats?|spielst(?:and|ände)|ergebnisse?|marcador(?:es)?)\b|"
    r"\bhow(?: is|['’]s) .+ going(?: right now| today)?[?.!,\s]*$", re.I,
)
_SPORT_CONTEXT = re.compile(
    r"\b(?:sports?|games?|match(?:es)?|matchups?|league|football|soccer|basketball|baseball|"
    r"hockey|cricket|rugby|nba|wnba|nfl|afl|nrl|mlb|nhl|ipl|premier league|champions league|"
    r"la liga|bundesliga|ligue 1|serie a|fußball|fútbol|partidos?|spiel)\b|\bvs\.?(?=\s)", re.I,
)
_SCORE_FOLLOW_UP = re.compile(
    r"\s*(?:and\s+)?(?:what(?:['’]s| is) the score(?: now| today)?|who(?:['’]s| is) winning(?: now)?|who won|"
    r"(?:what|how) about (?:right now|now|today)|check again)[?.!,\s]*", re.I,
)
_DAY_REQUESTS = {
    "yesterday": re.compile(r"\b(?:yesterday|last night|gestern|hier|ayer)\b", re.I),
    "today": re.compile(r"\b(?:today|tonight|heute|aujourd['’]hui|ce soir|hoy|esta noche)\b", re.I),
    "live": re.compile(r"\b(?:live|in progress|is winning|who['’]s winning|en direct|en vivo)\b", re.I),
    "current": re.compile(r"\b(?:now|current(?:ly)?|jetzt|maintenant|ahora)\b", re.I),
    "latest": re.compile(r"\b(?:latest|last (?:game|match|result))\b", re.I),
}


def is_sports_score_request(text: str, *, follow_up: bool = False) -> bool:
    return bool(
        _SPORT_CONTEXT.search(text) and _SCORE_REQUEST.search(text)
        or follow_up and _SCORE_FOLLOW_UP.fullmatch(text)
    )


def requested_score_windows(text: str) -> list[str]:
    """Keep distinct requested windows separate from an unspecified window."""
    dates = local_time.extract_dates(text)
    if dates:
        return dates
    matches = [window for window, pattern in _DAY_REQUESTS.items() if pattern.search(text)]
    if ("yesterday" in matches and "today" in matches
            or "live" in matches and "latest" in matches and re.search(r"\b(?:and|both|compare)\b", text, re.I)):
        return matches
    return ["today" if matches[0] == "current" else matches[0]] if matches else []


def requested_score_window(text: str) -> str | None:
    """Return a single explicit date or freshness constraint, if present."""
    windows = requested_score_windows(text)
    return windows[0] if len(windows) == 1 else None


def _game_refs(sports_results: dict):
    games = sports_results.get("games")
    refs = set()
    for game in [sports_results.get("game_spotlight"), *(games if isinstance(games, list) else [])]:
        if not isinstance(game, dict):
            continue
        link = game.get("google_sports_serpapi_link")
        if not isinstance(link, str) or len(link) > 1200 or not link.startswith((
            "https://serpapi.com/search?", "https://serpapi.com/search.json?",
        )):
            continue
        params = parse_qs(urlsplit(link).query)
        kgmid = params.get("kgmid", [""])[0]
        sport = params.get("sp", [""])[0]
        if (params.get("engine") != ["google_sports"] or params.get("type") != ["game"]
                or sport not in _SPORT_CODES or not _GAME_ID.fullmatch(kgmid)):
            continue
        if kgmid not in refs:
            refs.add(kgmid)
            yield kgmid, sport


def _team_matches(team: dict, requested: str) -> bool:
    requested_words = set(re.findall(r"\w+", requested.casefold()))
    for key in ("name", "short_name", "short_code"):
        words = set(re.findall(r"\w+", str(team.get(key) or "").casefold()))
        if words and requested_words and (words <= requested_words or requested_words <= words):
            return True
    return False


def _team_score(team: dict) -> str:
    """One score, or the joined innings scores for multi-innings sports like cricket."""
    score = team.get("score")
    if score is None:
        score = team.get("score_original")
    if score is not None:
        score = str(score)
        return score if _SCORE.fullmatch(score) else ""
    innings = team.get("score_per_innings")
    if isinstance(innings, list):
        parts = [
            str(entry.get("score_original")) for entry in innings
            if isinstance(entry, dict) and entry.get("score_original") is not None
        ]
        if parts and all(_SCORE.fullmatch(part) for part in parts):
            return " & ".join(parts)
    return ""


def _score_record(info: dict, kgmid: str, checked: datetime, matchup: list[str]) -> dict | None:
    status = info.get("status")
    if info.get("kgmid") != kgmid or not isinstance(status, str) or status not in {*_IN_PROGRESS, "finished"}:
        return None
    try:
        start = datetime.fromisoformat(info["start_time"])
        if start.tzinfo is None or start > checked:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    if status in _IN_PROGRESS and checked - start > timedelta(days=7):
        return None

    teams = info.get("teams")
    if not isinstance(teams, list) or len(teams) != 2 or not all(isinstance(team, dict) for team in teams):
        return None
    if len(matchup) == 2:
        first, second = matchup
        home, away = teams
        if not (_team_matches(home, first) and _team_matches(away, second)
                or _team_matches(away, first) and _team_matches(home, second)):
            return None
    scores = []
    for team in teams:
        name = str(team.get("short_name") or team.get("name") or "").strip()
        score = _team_score(team)
        if not name or not score:
            return None
        entry = {"name": name[:100], "score": score}
        if type(team.get("penalty_score")) is int and team["penalty_score"] >= 0:
            entry["penalties"] = team["penalty_score"]
        scores.append(entry)

    ends_at = ""
    try:
        end = datetime.fromisoformat(str(info["end_time"]))
        if end.tzinfo is not None and end > start:
            ends_at = end.astimezone(checked.tzinfo).isoformat(timespec="minutes")
    except (KeyError, TypeError, ValueError):
        pass
    extensions = info.get("extensions")
    stage = next((str(item) for item in extensions if isinstance(item, str) and item.strip()), "") \
        if isinstance(extensions, list) else ""
    league = info.get("league")
    return {
        "id": kgmid,
        "teams": scores,
        "league": str(league.get("name") or "")[:100] if isinstance(league, dict) else "",
        "status": status,
        "started_at": start.astimezone(checked.tzinfo).isoformat(timespec="minutes"),
        "ends_at": ends_at,
        "stage": " ".join(stage.split())[:80] or " ".join(str(info.get("status_original") or "").split())[:80],
        "summary": " ".join(str(info.get("summary_text") or "").split())[:120],
        "retrieved_at": checked.isoformat(timespec="seconds"),
        "source_url": "https://www.google.com/search?" + urlencode({"kgmid": kgmid}),
    }


def score_text(match: dict) -> str:
    first, second = match["teams"]
    text = f"{first['name']} {first['score']}, {second['name']} {second['score']}"
    if "penalties" in first and "penalties" in second:
        text += f" (penalties: {first['penalties']}–{second['penalties']})"
    text += f". Status: {match['status']}."
    notes = " · ".join(filter(None, (match.get("stage", ""), match.get("summary", ""))))
    if notes:
        text += f" {notes}."
    if match["status"] in _IN_PROGRESS:
        text += f" Checked at {match['retrieved_at']}."
    return text


@tool(
    name=SCORES_TOOL,
    description=(
        "Google Sports scores. Send only the team, league or matchup to SerpApi. "
        "Choose one window per requested score: live for a match in progress, today, yesterday, "
        "latest (last available result), or YYYY-MM-DD. Wait for the result before trying another window."
    ),
    available=available,
    thinking_outcome=True,
)
def get_sports_scores(query: str, when: str = "today") -> ThinkingResult:
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 160:
        return ThinkingResult(response("agent_live_lookup_unavailable"), status="needs_input",
                              scope="Pass a concise team, league or matchup name.")
    if not available():
        return ThinkingResult(response("agent_live_lookup_unavailable"), status="unavailable",
                              scope="A SerpApi key is required for structured sports scores.")
    checked = local_time.now()
    match_date = None
    if when in ("today", "yesterday"):
        match_date = checked.date() - timedelta(days=when == "yesterday")
    elif when not in ("live", "latest"):
        try:
            match_date = date.fromisoformat(when)
            if match_date.isoformat() != when:
                raise ValueError("Expected YYYY-MM-DD")
        except (TypeError, ValueError):
            return ThinkingResult(response("agent_live_lookup_unavailable"), status="needs_input",
                                  scope="Pass today, yesterday, live, latest or a YYYY-MM-DD match date.")

    region = (household_locale().territory or "US").lower()
    target_date = match_date.isoformat() if match_date else ""
    search_query = f"{query.strip()} scores {when}"
    # Google's sports one-box is not always part of the search response, so
    # allow one extra discovery attempt before giving up.
    games = None
    for _attempt in range(2):
        try:
            games = search("google", {"q": search_query, "gl": region, "hl": "en"}, fresh=True).get("sports_results")
        except (RequestException, ValueError):
            games = None
        if isinstance(games, dict):
            break
    if not isinstance(games, dict):
        return ThinkingResult(response("agent_live_lookup_unavailable"), status="unavailable",
                              scope="The sports provider did not return usable search results.")

    matchup = re.split(r"\s+(?:vs\.?|versus)\s+", query.strip(), maxsplit=1, flags=re.I)
    matches = []
    detail_failed = False
    for kgmid, sport in islice(_game_refs(games), _MAX_MATCH_LOOKUPS):
        try:
            details = search("google_sports", {"type": "game", "kgmid": kgmid,
                                               "sp": sport, "gl": region, "hl": "en"}, fresh=True)
        except (RequestException, ValueError):
            detail_failed = True
            continue
        game = details.get("game_results")
        info = game.get("info") if isinstance(game, dict) else None
        if isinstance(info, dict) and (match := _score_record(info, kgmid, local_time.now(), matchup)):
            if target_date:
                # Multi-day events (Test cricket) count as in-window when the
                # requested date falls inside their scheduled span.
                span_end = (match.get("ends_at") or match["started_at"])[:10]
                if not match["started_at"][:10] <= target_date <= span_end:
                    continue
            if when == "live" and match["status"] not in _IN_PROGRESS:
                continue
            matches.append(match)

    if not matches:
        return ThinkingResult(response("agent_live_lookup_unavailable"),
                              status="unavailable" if detail_failed else "rejected",
                              scope=f"No verified Google Sports score for the requested window ({target_date or when}).")

    matches.sort(key=lambda match: datetime.fromisoformat(match["started_at"]), reverse=True)
    if when == "latest":
        matches = matches[:1]
    sources = [
        {"url": match["source_url"], "host": "Google Sports", "evidence": score_text(match)}
        for match in matches
    ]
    return ThinkingResult(
        "\n".join(source["evidence"] for source in sources),
        scope=f"Verified Google Sports scores for the requested window ({target_date or when}).",
        evidence={"matches": matches, "window": when},
        artifact={"type": "sports_scores", "query": search_query, "matches": matches, "window": when,
                  "retrieved_at": checked.isoformat(timespec="seconds")},
    )
