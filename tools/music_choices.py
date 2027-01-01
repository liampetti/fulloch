"""Short-lived, profile-bound chat choices. Clients never supply a media URI."""

import re
import secrets
import threading
import time
from dataclasses import dataclass

from core.satellite_context import current_user_identity

from . import ha_client as ha
from . import music_targets as targets

_records = {}
_lock = threading.Lock()
_ARTWORK = re.compile(
    r"https://(?:i\.scdn\.co|image-cdn-[a-z0-9-]+\.spotifycdn\.com|is\d+-ssl\.mzstatic\.com|"
    r"cdn-images\.dzcdn\.net|resources\.tidal\.com|static\.qobuz\.com|i\.ytimg\.com)/[^\s?#\\]+"
)


@dataclass(frozen=True)
class _Choice:
    expires: float
    owner: str | None
    speakers: dict
    items: list
    request: dict | None
    shuffle: bool
    radio: bool
    enqueue: str | None


def _owner():
    identity = current_user_identity.get()
    return identity.user_id if identity else None


def clear():
    with _lock:
        _records.clear()


def _artwork(item):
    image = item.get("image")
    return image if isinstance(image, str) and _ARTWORK.fullmatch(image) else None


def _lookup(token, index):
    with _lock:
        record = _records.get(token)
    if record and record.expires > time.monotonic() and record.owner == _owner() and 0 <= index < len(record.items):
        return record
    return None


def artwork(token, index):
    record = _lookup(token, index)
    return _artwork(record.items[index]) if record else None


def card(items, *, entry=None, player=None, request=None, shuffle=False, radio=False, enqueue=None):
    denied = ha.get_denylist()
    denied.update(p for native, p in ha.MUSIC_ORIGINALS.items() if native in denied)
    allowed = {p: instance for p, (instance, _) in ha.MUSIC_PLAYERS.items()
               if p not in denied and (not entry or entry == instance)}
    if not allowed:
        return None
    restricted = targets.explicit_only()
    if not player and not request:
        player = targets.candidate(states={})
    speakers = [{"id": p, "name": ha._ENTITY_METADATA.get(p, {}).get("friendly_name") or ha._friendly_for(p),
                 "room": ha._AREA_MAP.get(ha.MUSIC_PLAYERS[p][1]), "restricted": p in restricted}
                for p in allowed]
    token = secrets.token_urlsafe(24)
    rows = []
    for item in items:
        album = item.get("album") or {}
        rows.append({"title": item["name"], "kind": item.get("media_type"),
                     "artist": ", ".join(a["name"] for a in item.get("artists") or [] if a.get("name")),
                     "album": album.get("name") if isinstance(album, dict) else str(album),
                     "image": bool(_artwork(item)), "favorite": bool(item.get("favorite"))})
    with _lock:
        now = time.monotonic()
        while _records and (len(_records) >= 128 or next(iter(_records.values())).expires <= now):
            _records.pop(next(iter(_records)))
        _records[token] = _Choice(now + 1800, _owner(), allowed, items, request, shuffle, radio, enqueue)
    return {"type": "music_choices", "token": token, "items": rows, "speakers": speakers,
            "selected": player if player in allowed and player not in restricted else "",
            "shuffle": shuffle, "enqueue": enqueue, "choose_speaker": bool(request)}


def select(token, index, player, action):
    from . import music_assistant as music

    record = _lookup(token, index)
    if not record or player not in record.speakers:
        return None
    entry = record.speakers[player]
    if ha.MUSIC_PLAYERS.get(player, (None,))[0] != entry:
        return None
    if record.enqueue and action != "queue":
        return None
    if (record.shuffle or record.request) and not record.enqueue and action != "play":
        return None
    mode = (record.enqueue or "add") if action == "queue" else None
    if request := record.request:
        return music._request(request["query"], request["song"], player, record.shuffle, request["kind"], record.radio, mode)
    return music._play_item(player, entry, record.items[index], record.shuffle, record.radio, mode)
