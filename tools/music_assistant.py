"""Music Assistant through the authenticated Home Assistant integration."""

import re
import time
from urllib.parse import urlencode

from utils.response_language import response

from . import ha_client as ha
from . import music_choices
from . import music_matching as match
from . import music_targets as targets
from .tool_registry import ArtifactText, OutcomeText

DOMAIN = "music_assistant"
TYPES = ("track", "artist", "album", "playlist", "radio", "podcast", "audiobook")


def _available():
    # The first invocation may itself trigger discovery. Prompt building must
    # never make a network request.
    return bool(ha.HA_TOKEN and (not ha._loaded or (ha.MUSIC_PLAYERS and ha.MUSIC_ACTIONS)))


def _failure(key="music_unavailable", *, artifact=None, **values):
    return OutcomeText("Reactive question: " + response(key, **values), success=False, code=key, artifact=artifact)


def _entry(entity):
    entries = {entry for entry, _ in ha.MUSIC_PLAYERS.values()}
    if not entity and len(entries) == 1:
        return entries.pop()
    player = targets.candidate(entity)
    if player and targets.checked_state(player):
        return ha.MUSIC_PLAYERS[player][0]
    return None


def _read(action, **data):
    if action not in ha.MUSIC_ACTIONS:
        return None
    result = ha._call_service_with_response(DOMAIN, action, data)
    return result if isinstance(result, dict) else None


def _items(rows, kind):
    return [item for item in rows if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]
            and isinstance(item.get("uri"), str) and "://" in item["uri"]
            and item.get("media_type") == kind]


def _search(entry, name, kinds, artist=None, library_only=False):
    result = _read("search", config_entry_id=entry, name=name, media_type=list(kinds),
                   limit=10, library_only=library_only, **({"artist": artist} if artist else {}))
    if result is None:
        return None
    return {kind: _items(result.get("radio" if kind == "radio" else kind + "s") or [], kind)
            for kind in kinds}


def _library(entry, kind, query=None, *, all_pages=False, favorites=False, read=None):
    """Finish the scan before resolving a partial playlist name."""
    items = {}
    offset = 0
    while True:
        page = (read or _read)("get_library", config_entry_id=entry, media_type=kind, offset=offset,
                     limit=100 if all_pages else 10, **({"search": query} if query else {}),
                     **({"favorite": True} if favorites else {}))
        if not page or not isinstance(page.get("items"), list):
            return None
        rows = page["items"]
        before = len(items)
        items.update((item["uri"], item) for item in _items(rows, kind))
        if not all_pages or len(rows) < 100:
            return list(items.values())
        if len(items) == before:  # an integration ignoring offset
            return None
        offset += len(rows)


def _label(item):
    artists = ", ".join(a["name"] for a in item.get("artists") or [] if a.get("name"))
    return f"{item['name']} — {artists}" if artists else item["name"]


@ha.tool(available=_available, description="Search Music Assistant without playing. Optional media_type and library_only.")
def search_music(query: str, media_type: str = "", library_only: bool = False, entity: str = "") -> str:
    entry = _entry(entity)
    if not entry or not query.strip() or (media_type and media_type not in TYPES):
        return _failure()
    found = _search(entry, query, [media_type] if media_type else TYPES, library_only=library_only)
    if found is None:
        return _failure()
    text = "; ".join(f"{kind}: {', '.join(map(_label, items[:4]))}" for kind, items in found.items() if items)
    if not text:
        return _failure("music_no_match", query=query)
    rows = [item for items in found.values() for item in items[:4]]
    return ArtifactText(text, music_choices.card(rows, entry=entry, player=targets.candidate(entity, states={})))


@ha.tool(available=_available, description="List saved music. Use singular media_type, e.g. playlist, artist, album, track.")
def music_library(media_type: str = "playlist", query: str = "", favorites: bool = False, entity: str = "") -> str:
    entry = _entry(entity)
    if not entry or media_type not in TYPES:
        return _failure()
    items = _library(entry, media_type, query, favorites=favorites)
    if items is None:
        return _failure()
    if not items:
        return _failure("music_no_match", query=query or media_type)
    return ArtifactText("; ".join(map(_label, items)),
                        music_choices.card(items, entry=entry, player=targets.candidate(entity, states={})))


def _track(entry, tracks, artist, title):
    """Use MA listening history only to break close matches, never as a search result."""
    def affinity():
        if "order_by" not in ha.MUSIC_ACTIONS.get("get_library", ()):
            return set(), set()
        favorites = []
        for kind in ("track", "artist"):
            page = _read("get_library", config_entry_id=entry, media_type=kind, order_by="play_count_desc", limit=25)
            favorites.append({i["uri"] for i in _items((page or {}).get("items") or [], kind)})
        return favorites

    return match._best_track_with_confidence(tracks, artist, title, affinity=affinity)


def _resolve(entry, query, song, kind):
    """Only pass URIs returned by this player's MA instance to play_media.

    Success returns (item, closest): closest marks a match the user must be
    told about — a below-floor dominance pick or an auto-selected playlist —
    so confirmation speaks as "closest match", never as an exact hit.
    """
    if not kind and not song:
        if prefix := re.fullmatch(r"(?:the )?(album|artist|track|radio|podcast|audiobook) (.+)", query, re.I):
            kind, query = prefix[1].lower(), prefix[2]
    artist = None
    if not song and kind in ("", "track", "album") and not match._playlist_label(match._words(query)):
        if by := re.fullmatch(r"(.+?) by (.+)", query, re.I):
            if kind == "album":
                query, artist = by.groups()
            else:
                song, query = by.groups()
    playlists = []
    if not song and kind in ("", "playlist"):
        playlists = _library(entry, "playlist", all_pages=True)
        if playlists is None:
            return _failure()
        matches, specific = match._playlist_candidates(query, playlists)
        if matches:
            if len(matches) == 1:
                return matches[0], False
            dominant = match._dominant_playlist(query, matches)
            if dominant is not None:
                return dominant, True
            return matches, False
        if specific or kind == "playlist":
            return _failure("music_no_match", query=query)

    query = re.sub(r"^some\s+", "", query, flags=re.I)
    kinds = ["track"] if song else [kind] if kind else ["artist", "track", "playlist"]
    found = _search(entry, song or query, kinds, artist=query if song else artist)
    if found is None:
        return _failure()
    best, closest = None, False
    if song or kind == "track":
        best, closest = _track(entry, found["track"], query if song else None, song or query)
        if not best and song:
            broader = _search(entry, f"{query} {song}", ["track"])
            if broader is None:
                return _failure()
            best, closest = _track(entry, broader["track"], query, song)
    elif kind == "album" and artist:
        best, closest = match._best_track_with_confidence(found["album"], artist, query)
    elif kind:
        best, closest = match._best_artist_with_confidence(found[kind], query)
    else:
        artist_best, artist_low = match._best_artist_with_confidence(found["artist"], query)
        if artist_best and match._normalize_title(artist_best["name"]) == match._normalize_title(query):
            return artist_best, False
        track_best, track_low = _track(entry, found["track"], query, None)
        if track_best and match._normalize_title(track_best["name"]) == match._normalize_title(query):
            return track_best, False
        semantic = match._best_semantic_playlist(query, playlists)
        if semantic is not None:
            return semantic, False
        best, closest = artist_best, artist_low
        if not best:
            best, closest = track_best, track_low
        if not best:
            best, closest = match._best_artist_with_confidence(found["playlist"], query)
    if best is None:
        return _failure("music_no_match", query=f"{song} by {query}" if song else query)
    return best, closest


def _description(attrs):
    title = attrs.get("media_title")
    if title and attrs.get("media_artist"):
        return response("music_playing_track", name=title, artist=attrs["media_artist"])
    return response("music_playing_artist", name=title) if title else ""


def _playing_card(player, state):
    from .ha_state import _media_artifact

    return {**_media_artifact(player, state), "music_player": player,
            "album": state.get("attributes", {}).get("media_album_name")}


def _queue(player, attrs):
    queue = (_read("get_queue", entity_id=player) or {}).get(player)
    if isinstance(queue, dict) and queue.get("queue_id") == attrs.get("active_queue"):
        return queue
    return {}


def _verify(player, before, item, shuffle):
    """Wait briefly for HA updates; never speak stale metadata or retry playback."""
    for delay in (0, 0.25, 0.5, 0.75):
        if delay:
            time.sleep(delay)
        state = targets.checked_state(player)
        if not state:
            break
        attrs = state.get("attributes", {})
        if state["state"] != "playing":
            continue
        content = attrs.get("media_content_id")
        text = _description(attrs)
        if item and content != item["uri"]:
            if not attrs.get("active_queue"):
                continue
            queue = _queue(player, attrs)
            if "get_queue" in ha.MUSIC_ACTIONS and not queue.get("active"):
                continue
            current = (queue.get("current_item") or {}).get("media_item") or {}
            if current.get("uri") == item["uri"] and queue.get("active"):
                text = _description({"media_title": current.get("name"),
                                     "media_artist": ", ".join(a["name"] for a in current.get("artists") or [])})
            elif (item["media_type"] == "track" or not content or content == before.get("media_content_id")
                  or (current and current.get("uri") != content)):
                continue
        if shuffle and not attrs.get("shuffle"):
            if not attrs.get("active_queue"):
                continue
            result = ha._call_service("media_player", "shuffle_set", player, {"shuffle": True})
            if not result.operation_outcome.success:
                return OutcomeText(response("music_shuffle_failed"), success=False, code="shuffle_failed")
            shuffle = False
        if text:
            return OutcomeText(text, success=True, code="music_playing", artifact=_playing_card(player, state))
    return OutcomeText(response("music_shuffle_failed" if shuffle else "music_sent"),
                       success=False, code="music_unconfirmed")


def _literal_title(entry, query, kind):
    """An 'in' or 'on' inside a title must match the entire phrase, never a fuzzy substitute."""
    kinds = [kind] if kind else ["track", "artist", "album"]
    found = _search(entry, query, kinds)
    if not found:
        return None
    for items in found.values():
        for item in items:
            if match._words(item["name"]) == match._words(query):
                return item
    return None


def _request(query, song, entity, shuffle, kind, radio, enqueue=None):
    if query and targets.EXCLUDED_DESTINATION.search(query):
        return _failure("music_target")
    if (kind and kind not in TYPES) or (song and (shuffle or kind not in ("", "track"))):
        return _failure("music_missing_query")
    original = query
    implicit = not entity
    if query and not song and implicit:
        query, entity = targets.split_destination(query)
    player = targets.candidate(entity, followup=bool(enqueue))
    if not ha.MUSIC_PLAYERS or "play_media" not in ha.MUSIC_ACTIONS:
        return _failure()
    fields = ha.MUSIC_ACTIONS["play_media"]
    if (radio and "radio_mode" not in fields) or (enqueue and "enqueue" not in fields):
        return _failure()
    literal = None
    if (not player and implicit and entity and not shuffle and kind != "playlist" and targets._key(entity) not in targets.EVERYWHERE
            and not targets._named(entity, set(ha.MUSIC_PLAYERS)) and not ha._resolve_area(entity)
            and not re.search(r"\b(?:music|speaker|room|playlist|by|tv)\b", original, re.I)):
        default = targets.candidate(followup=bool(enqueue))
        if default and targets.checked_state(default):
            literal = _literal_title(ha.MUSIC_PLAYERS[default][0], original, kind)
            if literal:
                player = default
    if not player or not targets.checked_state(player):
        request = {"query": query, "song": song, "kind": kind}
        title = f"{song} by {query}" if song else query or "Music"
        return _failure("music_target", artifact=music_choices.card(
            [{"name": title}], request=request, shuffle=shuffle, radio=radio, enqueue=enqueue))
    entry = ha.MUSIC_PLAYERS[player][0]
    generic = not song and not kind and (query is None or re.fullmatch(r"(?:(?:some|the) )?music", query, re.I))
    closest = False
    if literal:
        item = literal
    elif generic and not (shuffle or enqueue or radio):
        item = None
    elif not query or not query.strip() or generic:
        return _failure("music_missing_query")
    else:
        resolved = _resolve(entry, query.strip(), song, kind or ("playlist" if shuffle else ""))
        if isinstance(resolved, OutcomeText):
            return resolved
        item, closest = resolved
        if isinstance(item, list):  # ambiguous playlist candidates — offer the list
            return _failure("music_no_match", query=query, artifact=music_choices.card(
                item[:30], entry=entry, player=player, shuffle=shuffle, radio=radio, enqueue=enqueue))
    return _play_item(player, entry, item, shuffle, radio, enqueue, closest=closest)


def _play_item(player, entry, item, shuffle, radio, enqueue, *, closest=False):
    """Revalidate the instance, capabilities and live speaker before a voice or UI write."""
    fields = ha.MUSIC_ACTIONS.get("play_media")
    if fields is None or (radio and "radio_mode" not in fields) or (enqueue and "enqueue" not in fields):
        return _failure()
    state = targets.checked_state(player)
    if not state or entry != ha.MUSIC_PLAYERS[player][0]:
        return _failure("music_target")
    attrs = state.get("attributes", {})
    if item is None:
        result = ha._call_service("media_player", "media_play", player)
    else:
        if enqueue and not attrs.get("active_queue"):
            return _failure("music_no_queue")
        data = {"media_id": item["uri"], "media_type": item["media_type"]}
        if "enqueue" in fields:
            data["enqueue"] = enqueue or "replace"
        if radio:
            data["radio_mode"] = True
        if shuffle and "shuffle" in fields:
            data["shuffle"] = True
            shuffle = False
        result = ha._call_service(DOMAIN, "play_media", player, data)
    if not result.operation_outcome.success:
        return result
    targets.remember(player)
    if enqueue:
        return OutcomeText(f"{response('stage_queued')}: {_label(item)}", success=True, code="music_queued")
    confirmed = _verify(player, attrs, item, shuffle)
    if closest and confirmed.operation_outcome.success:
        # The match only cleared the lower dominance bar or was auto-picked
        # from several candidates — confirm it as a closest match, not a hit.
        confirmed = OutcomeText(response("music_playing_closest", name=_label(item)),
                                success=True, code="music_playing", artifact=confirmed.artifact)
    return confirmed


@ha.tool(available=_available, aliases=["play", "play_music", "start_music"],
         description="Play a query or artist and song on an optional room/speaker/group. Use shuffle for playlists, "
                     "media_type for album/artist/track/playlist/radio/podcast/audiobook, radio_mode for similar music.")
def play_song(artist_query: str | None = None, song: str | None = None, entity: str | None = None,
              shuffle: bool = False, media_type: str = "", radio_mode: bool = False) -> str:
    return _request(artist_query, song, entity, shuffle, media_type, radio_mode)


@ha.tool(available=_available, description="Add music to an active queue without replacing playback. Set play_next to insert next.")
def queue_music(query: str, entity: str | None = None, play_next: bool = False, media_type: str = "") -> str:
    return _request(query, None, entity, False, media_type, False, "next" if play_next else "add")


@ha.tool(available=_available, description="Check what is currently playing on a Music Assistant player.")
def now_playing(entity: str | None = None) -> str:
    player = targets.candidate(entity, followup=True)
    state = targets.checked_state(player)
    if not state:
        return _failure("music_target")
    if state["state"] != "playing":
        return response("music_idle")
    text = _description(state.get("attributes", {}))
    return ArtifactText(text, _playing_card(player, state)) if text else _failure()


@ha.tool(available=_available, description="Inspect a Music Assistant queue: size, current and next track.")
def music_queue(entity: str | None = None) -> str:
    player = targets.candidate(entity, followup=True)
    state = targets.checked_state(player)
    if not state:
        return _failure("music_target")
    if not state.get("attributes", {}).get("active_queue"):
        return response("music_no_queue")
    queue = _queue(player, state["attributes"])
    if "items" not in queue:
        return _failure()
    return response("music_queue", count=queue["items"], current=(queue.get("current_item") or {}).get("name", "—"),
                    following=(queue.get("next_item") or {}).get("name", "—"))


@ha.tool(available=_available, description="Move the current Music Assistant queue to a named destination, optionally from a named source.")
def transfer_music(destination: str, source: str | None = None) -> str:
    origin = targets.candidate(source, followup=True)
    player = targets.candidate(destination) if destination.strip() else None
    state = targets.checked_state(origin)
    if (not state or not targets.checked_state(player) or origin == player
            or ha.MUSIC_PLAYERS[origin][0] != ha.MUSIC_PLAYERS[player][0]):
        return _failure("music_target")
    if not state.get("attributes", {}).get("active_queue"):
        return _failure("music_no_queue")
    if "transfer_queue" not in ha.MUSIC_ACTIONS:
        return _failure()
    result = ha._call_service(DOMAIN, "transfer_queue", player, {"source_player": origin},
                              success_message=response("music_transfer", target=ha._friendly_for(player)))
    if result.operation_outcome.success:
        targets.remember(player)
    return result


@ha.tool(available=_available, description="Announce text on an explicitly requested music speaker via Home Assistant TTS.")
def announce_music(entity: str, message: str) -> str:
    player = targets.candidate(entity) if entity.strip() else None
    if not player or not targets.checked_state(player):
        return _failure("music_target")
    engines = ha._ENTITY_CAPABILITIES.get("domain:tts", set()) - ha.get_denylist()
    if len(engines) != 1 or not message.strip() or "play_announcement" not in ha.MUSIC_ACTIONS:
        return _failure()
    # HA's media_player resolves TTS media sources before calling MA's announcement handler.
    url = f"media-source://tts/{next(iter(engines))}?{urlencode({'message': message})}"
    return ha._call_service("media_player", "play_media", player, {
        "media_content_type": "music", "media_content_id": url, "announce": True,
        "extra": {"use_pre_announce": False},
    }, success_message=response("satellite_announcement_queued", target=ha._friendly_for(player)))
