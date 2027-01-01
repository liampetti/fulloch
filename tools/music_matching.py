"""Provider-independent ranking for Music Assistant search and library items."""

import difflib
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

MATCH_CONFIDENCE_FLOOR = 0.65
FALLBACK_MATCH_FLOOR = 0.45  # lower bar for the dominance pass — nothing confident? a best
                             # clearly ahead of the runner-up is still what the user meant
DOMINANT_MARGIN = 0.15       # how far the best must lead the runner-up to dominate
POPULARITY_TIE_MARGIN = (
    0.1  # candidates within this score band of the best are close enough that popularity decides
)
PLAYLIST_DOMINANT_SIMILARITY = 0.8  # auto-pick bar when several playlists satisfy a loose name

_FEAT_SUFFIX_RE = re.compile(r"\s*\b(?:feat\.?|featuring|ft\.?)\s+.*$", re.IGNORECASE)
_PAREN_SUFFIX_RE = re.compile(r"\s*[\(\[][^)\]]*[\)\]]\s*$")
_DASH_SUFFIX_RE = re.compile(
    r"\s*-\s*(?:\d{4}\s*)?(?:remaster(?:ed)?|live|mono|stereo|single|album)\b.*$",
    re.IGNORECASE,
)


def _normalize_title(text: Optional[str]) -> str:
    """Strip re-release/feature-credit noise before comparing titles.

    "Yesterday (2009 Remaster)" and a spoken "yesterday" should compare as
    identical — the user never said the remaster tag.
    """
    if not text:
        return ""
    cleaned = _FEAT_SUFFIX_RE.sub("", text)
    cleaned = _PAREN_SUFFIX_RE.sub("", cleaned)
    cleaned = _DASH_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _title_similarity(query: Optional[str], candidate: Optional[str]) -> float:
    """0..1 similarity between a spoken query and a candidate title/name."""
    q, c = _normalize_title(query), _normalize_title(candidate)
    if not q or not c:
        return 0.0
    if q == c:
        return 1.0
    if f" {q} " in f" {c} " or f" {c} " in f" {q} ":
        # A short spoken title fully contained in a longer candidate (or
        # vice versa) is a stronger signal than difflib's ratio gives it.
        return max(0.92, difflib.SequenceMatcher(None, q, c).ratio())
    return difflib.SequenceMatcher(None, q, c).ratio()


def _artist_similarity(query: Optional[str], artists: list) -> float:
    """Best similarity across all contributing artists, not just the first.

    Featured artists (track["artists"][1:]) are otherwise invisible to a
    request naming them instead of the primary artist.
    """
    if not query or not artists:
        return 0.0
    return max((_title_similarity(query, a.get("name", "")) for a in artists), default=0.0)


def _score_track(track: dict, artist_query: Optional[str], song: Optional[str]) -> float:
    """Require both fields to match when the caller supplied both."""
    if song and artist_query:
        title = _title_similarity(song, track.get("name", ""))
        artist = _artist_similarity(artist_query, track.get("artists", []))
        if min(title, artist) < MATCH_CONFIDENCE_FLOOR:
            return 0.0
        return (title + artist) / 2
    elif song:
        text_score = _title_similarity(song, track.get("name", ""))
    elif artist_query:
        # `artist_query` alone is overloaded — an artist name, or a raw
        # search phrase — so score both interpretations and keep the better.
        text_score = max(
            _artist_similarity(artist_query, track.get("artists", [])),
            _title_similarity(artist_query, track.get("name", "")),
        )
    else:
        return 0.0
    return text_score


def _rank(scored, affinity=None):
    """Prefer favorites and library items within the close-match band."""
    scored = [(s, t) for s, t in scored if s >= MATCH_CONFIDENCE_FLOOR]
    if not scored:
        return None
    best = max(s for s, _ in scored)
    close = [pair for pair in scored if pair[0] >= best - POPULARITY_TIE_MARGIN]
    tracks, artists = affinity() if affinity and len(close) > 1 else (set(), set())

    def rank(pair):
        score, item = pair
        return (bool(item.get("favorite")), item.get("uri") in tracks,
                any(a.get("uri") in artists for a in item.get("artists") or []),
                item.get("uri", "").startswith("library://"),
                item.get("popularity", 0), score)

    return max(close, key=rank)[1]


def _rank_with_confidence(scored, affinity=None):
    """Pick a winner, reporting whether it only cleared the lower dominance bar.

    When nothing reaches MATCH_CONFIDENCE_FLOOR a best that leads every other
    candidate by DOMINANT_MARGIN (and sits at least FALLBACK_MATCH_FLOOR high)
    is still the thing the user meant — it wins, flagged so the caller confirms
    playback as a closest match rather than an exact hit. Candidates tied at
    the top keep failing closed into the no-match path.
    """
    scored = list(scored)
    confident = [(s, t) for s, t in scored if s >= MATCH_CONFIDENCE_FLOOR]
    if confident:
        return _rank(confident, affinity), False
    fallback = [(s, t) for s, t in scored if s >= FALLBACK_MATCH_FLOOR]
    if not fallback:
        return None, False
    best_score, best = max(fallback, key=lambda pair: pair[0])
    runner_up = max((s for s, t in fallback if t is not best), default=None)
    if runner_up is not None and best_score - runner_up < DOMINANT_MARGIN:
        return None, False
    return best, True


def _best_track(tracks: list, artist_query: Optional[str], song: Optional[str], *, affinity=None) -> Optional[dict]:
    return _best_track_with_confidence(tracks, artist_query, song, affinity=affinity)[0]


def _best_track_with_confidence(tracks: list, artist_query: Optional[str], song: Optional[str], *,
                                affinity=None) -> tuple[Optional[dict], bool]:
    """Best track plus whether it only cleared the lower dominance bar."""
    return _rank_with_confidence(((_score_track(t, artist_query, song), t) for t in tracks if t), affinity)


def _best_artist(artists: list, query: Optional[str]) -> Optional[dict]:
    return _best_artist_with_confidence(artists, query)[0]


def _best_artist_with_confidence(artists: list, query: Optional[str]) -> tuple[Optional[dict], bool]:
    """Best artist plus whether it only cleared the lower dominance bar."""
    return _rank_with_confidence((_title_similarity(query, a["name"]), a) for a in artists if a)


def _words(text):
    # Keep years and parenthetical qualifiers that identify distinct playlists.
    return re.findall(r"[^\W_]+", text.casefold())


def _playlist_label(words):
    return bool(words and (words[0] == "playlist" or words[-1] == "playlist"))


def _match_playlist(query, playlists):
    """Return a unique title match and whether the request is playlist-specific."""
    matches, specific = _playlist_candidates(query, playlists)
    return (matches[0] if len(matches) == 1 else None), specific


def _playlist_candidates(query, playlists):
    words = _words(query)
    explicit = _playlist_label(words)
    titles = [(_words(pl["name"]), pl) for pl in playlists]
    variants = [words]
    if explicit:
        name = words[:-1] if words[-1] == "playlist" else words[1:]
        variants.append(name)
    name = variants[-1]
    if name and name[0] in ("the", "my"):
        variants.append(name[1:])

    # Try the literal title first: "playlist" can be part of its actual name.
    for variant in variants:
        exact = [pl for title, pl in titles if variant and title == variant]
        if exact:
            favorites = [pl for pl in exact if pl.get("favorite")]
            if len(favorites) == 1:
                return favorites, True
            return exact, True

    wanted = set(variants[-1])
    matches = [pl for title, pl in titles if wanted and wanted.issubset(title)]
    return matches, explicit or bool(matches)


def _dominant_playlist(query, matches):
    """Auto-pick one playlist when a single candidate clearly dominates.

    Several saved playlists can satisfy a loose name request; guessing between
    near-equal titles is what the list-and-pick card is for. A unique favorite
    is the user's own pick among equals, and a title that clearly outscores the
    rest — word order included — is safe to play. Returns None when the
    candidates are too close to choose between.
    """
    if len(matches) < 2:
        return None
    favorites = [pl for pl in matches if pl.get("favorite")]
    if len(favorites) == 1:
        return favorites[0]
    scored = [(_title_similarity(query, pl.get("name", "")), pl) for pl in matches]
    best_score, best = max(scored, key=lambda pair: pair[0])
    if best_score < PLAYLIST_DOMINANT_SIMILARITY:
        return None
    runner_up = max((s for s, pl in scored if pl is not best), default=None)
    if runner_up is not None and best_score - runner_up < DOMINANT_MARGIN:
        return None
    return best


# Cosine-similarity floor for open-ended mood/genre requests.
SEMANTIC_PLAYLIST_THRESHOLD = 0.45


def _best_semantic_playlist(query: Optional[str], playlists: list) -> Optional[dict]:
    """Semantic fallback for mood/genre playlist requests with no lexical
    overlap to any playlist name — "something for cooking" matching a
    playlist named "Kitchen Bangers". Reuses the shared
    BGE model the `notes` tool already loads for semantic note search (see
    core/embeddings.py) instead of a second resident copy.

    Returns None (not an exception) if the embedding model can't be
    loaded/used for any reason — this is a nice-to-have fallback, never a
    hard dependency of `play_song`.
    """
    if not query or not playlists:
        return None
    try:
        from core.embeddings import embed

        texts = [f"{pl.get('name', '')}. {pl.get('description') or ''}".strip() for pl in playlists]
        query_emb = embed([query], query=True)[0]
        candidate_embs = embed(texts)
    except Exception:
        logger.info("Semantic playlist match unavailable; skipping")
        return None

    scores = candidate_embs @ query_emb
    best_idx = int(scores.argmax())
    if scores[best_idx] < SEMANTIC_PLAYLIST_THRESHOLD or (scores == scores[best_idx]).sum() != 1:
        return None
    return playlists[best_idx]
