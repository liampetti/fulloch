"""Read-only setup discovery, routing previews and authenticated player controls."""

import json
import re
from typing import Literal
from urllib.parse import urlsplit

import requests
from fastapi import HTTPException, Response
from pydantic import BaseModel, Field, StrictBool, StrictInt

from core.ha_tls import ha_ca_cert
from core.url_utils import normalize_url

from .routes_setup import HaTestRequest

ROUTING = ("music_entity", "music_everywhere", "music_explicit_only")


class RoutingTest(BaseModel):
    music_entity: str = ""
    music_everywhere: str = ""
    music_explicit_only: str = ""
    destination: str = ""


class Control(BaseModel):
    player: str
    action: Literal["pause", "resume", "skip", "previous", "shuffle", "volume", "transfer"]
    destination: str = ""
    volume: StrictInt | None = Field(default=None, ge=0, le=100)
    shuffle: StrictBool | None = None


class MusicSelection(BaseModel):
    token: str
    index: StrictInt = Field(ge=0)
    player: str
    action: Literal["play", "queue"]


def _playlists(entries, read=None):
    from tools.music_assistant import _library

    count = 0
    for entry in entries:
        items = _library(entry, "playlist", all_pages=True, read=read)
        if items is None:
            return None
        count += len(items)
    return count if entries else None


def _valid_url(url):
    try:
        parsed = urlsplit(url)
        return (parsed.scheme in ("http", "https") and parsed.hostname and not parsed.username
                and not parsed.password and not parsed.query and not parsed.fragment and "\\" not in url)
    except ValueError:
        return False


def _preview(req, settings):
    """Use unsaved credentials only for these reads; never rebind the live HA client."""
    from tools import ha_client as ha

    from .credentials_store import get_credential

    url = normalize_url(req.url)
    if not _valid_url(url):
        raise HTTPException(422, "Enter a Home Assistant URL.")
    token = req.token
    if not token and url == normalize_url(settings.get("url")):
        token = get_credential("ha_token")
    if not token:
        raise HTTPException(422, "Enter an access token for this Home Assistant server.")

    def post(path, data):
        res = requests.post(url + path, headers={"Authorization": f"Bearer {token}"}, json=data,
                            verify=ha_ca_cert(settings) or True, timeout=6, allow_redirects=False)
        if res.status_code != 200:
            raise ValueError
        return res.json()

    def library(action, **kwargs):
        return post("/api/services/music_assistant/get_library?return_response=true", kwargs).get("service_response")

    try:
        rows = post("/api/template", {"template": (
            "{% set ns = namespace(rows=[]) %}"
            "{% set ma = integration_entities('music_assistant') %}"
            "{% for s in states.media_player if ma %}{% set e = s.entity_id %}"
            "{% set ns.rows = ns.rows + [[e, config_entry_id(e) if e in ma else none, area_name(e), "
            "device_attr(e,'manufacturer'), device_attr(e,'model'), device_attr(e,'name'), "
            "dict(device_class=s.attributes.get('device_class'), name=s.name, state=s.state, "
            "members=s.attributes.get('group_members') or [], group=s.attributes.get('mass_player_type') == 'group')]] %}"
            "{% endfor %}{{ ns.rows | to_json }}"
        )})
        meta = {row[0]: row[6] for row in rows}
        players, originals = ha._music_players((row[:6] for row in rows), meta)
        restricted = {p.strip() for p in (settings.get("music_explicit_only") or "").split(",")}
        blocked = ha.get_denylist()
        for native, player in originals.items():
            if native in restricted:
                restricted.add(player)
            if native in blocked:
                blocked.add(player)
        speakers = []
        for eid, (entry, room) in players.items():
            info = meta[eid]
            members = {eid, *info["members"]}
            available = (info["state"] not in ("unknown", "unavailable") and not members & blocked
                         and (not info["group"] or bool(info["members"]))
                         and all(players.get(p, (None,))[0] == entry for p in members))
            speakers.append({"id": eid, "name": info["name"] or eid, "room": room,
                             "available": available, "restricted": bool(members & restricted)})
    except (OSError, ValueError, TypeError, AttributeError, IndexError, KeyError):
        raise HTTPException(502, "Could not connect. Check the URL, certificate and access token.") from None
    try:
        count = _playlists({entry for entry, _ in players.values()}, library)
    except (OSError, ValueError, TypeError, AttributeError):
        count = None
    return {"speakers": speakers, "playlists": count}


def _link(ha):
    if not _valid_url(ha.HA_URL):
        return None
    # HA OS exposes the installed app slug through its update device.
    raw = ha._render_template(
        "{{ states.update | map(attribute='entity_id') | select('search','music_assistant') "
        "| map('device_attr','identifiers') | map('list') | list | to_json }}"
    )
    try:
        for identifiers in json.loads(raw or "[]"):
            for domain, slug in identifiers:
                if domain == "hassio" and re.fullmatch(r"\w+_music_assistant(?:_\w+)?", slug):
                    return f"{ha.HA_URL}/hassio/ingress/{slug}"
    except (TypeError, ValueError):
        pass
    return f"{ha.HA_URL}/config/integrations/integration/music_assistant"


def _routes(settings, states, destination=None):
    from tools import music_targets as targets

    def resolve(name):
        player = targets.candidate(name, settings=settings, states=states)
        if targets.checked_state(player, settings=settings, states=states):
            return player
        return None

    result = {"default": resolve(None), "everywhere": resolve("everywhere")}
    if destination:
        result["destination"] = resolve(destination)
    return result


def _settings(refresh):
    from tools import ha_client as ha
    from tools import music_targets as targets

    if ha.HA_TOKEN:
        if refresh:
            ha.refresh_entities()
        else:
            ha._ensure_loaded()
    players = ha.MUSIC_PLAYERS.copy() if ha.HA_TOKEN else {}
    states = {p: ha._get_state(p) for p in players}
    routes = _routes(ha.HA_CONFIG, states)
    restricted = targets.explicit_only()
    speakers = []
    warnings = []
    if ha.MUSIC_REFRESH_FAILED:
        warnings.append("Discovery failed. Saved speaker information may be out of date.")
    for eid, (_, area) in players.items():
        state = states[eid] or {}
        available = bool(targets.checked_state(eid, states=states))
        speakers.append({
            "id": eid, "name": ha._ENTITY_METADATA.get(eid, {}).get("friendly_name") or ha._friendly_for(eid),
            "room": ha._AREA_MAP.get(area), "restricted": eid in restricted, "available": available,
            "members": state.get("attributes", {}).get("group_members") or [],
            "state": state.get("state", "unavailable"),
        })
    if players and not routes["default"]:
        warnings.append("No unambiguous, available default speaker.")
    if ha.HA_CONFIG.get("music_everywhere") and not routes["everywhere"]:
        warnings.append("The Everywhere speaker is unavailable or restricted.")
    if players and "play_media" not in ha.MUSIC_ACTIONS:
        warnings.append("Playback is unavailable. Check the Music Assistant integration.")
    if any(not p["available"] for p in speakers):
        warnings.append("Unavailable speakers include blocked players and groups with restricted members.")
    entries = {entry for entry, _ in players.values()}
    count = _playlists(entries) if "get_library" in ha.MUSIC_ACTIONS else None
    if players and count is None:
        warnings.append("Could not read the playlist library.")
    # Normalize existing names/native ids for the selectors without rewriting them.
    configured = {}
    for key in ROUTING[:2]:
        value = ha.HA_CONFIG.get(key)
        configured[key] = targets._unique(targets._named(value, set(players))) if value else None
    return {"configured": configured, "aliases": ha.MUSIC_ORIGINALS, "speakers": speakers,
            "playlists": count, "routes": routes, "actions": sorted(ha.MUSIC_ACTIONS),
            "connected": bool(players and ha.MUSIC_ACTIONS and not ha.MUSIC_REFRESH_FAILED),
            "refreshed": ha.MUSIC_REFRESHED, "warnings": warnings,
            "url": _link(ha) if players else None}


def _now():
    """One read for all speakers, even when the home has many rooms."""
    from tools import ha_client as ha
    from tools import music_targets as targets
    from tools.ha_state import _media_artifact

    if not ha.HA_TOKEN:
        return []
    ha._ensure_loaded()
    players = ha.MUSIC_PLAYERS.copy()
    if not players:
        return []
    raw = ha._render_template(
        "{% set ns = namespace(rows=[]) %}"
        "{% set ma = integration_entities('music_assistant') %}"
        "{% for s in states.media_player if s.entity_id in ma %}"
        "{% set a = s.attributes %}"
        "{% set fields = dict(friendly_name=a.get('friendly_name'), group_members=a.get('group_members'), "
        "media_title=a.get('media_title'), media_artist=a.get('media_artist'), media_album_name=a.get('media_album_name'), "
        "media_duration=a.get('media_duration'), media_position=a.get('media_position'), "
        "media_position_updated_at=(a.get('media_position_updated_at') or '') | string, "
        "volume_level=a.get('volume_level'), shuffle=a.get('shuffle'), active_queue=a.get('active_queue')) %}"
        "{% set ns.rows = ns.rows + [dict(entity_id=s.entity_id, state=s.state, attributes=fields)] %}"
        "{% endfor %}{{ ns.rows | to_json }}"
    )
    try:
        states = {s["entity_id"]: s for s in json.loads(raw or "[]")}
    except (ValueError, TypeError, KeyError):
        return []
    allowed = {p: s for p in players if (s := targets.checked_state(p, states=states))}
    cards = []
    for eid, state in allowed.items():
        if state["state"] not in ("playing", "paused"):
            continue
        entry, area = players[eid]
        attrs = state.get("attributes", {})
        queue = bool(attrs.get("active_queue"))
        destinations = []
        if queue and "transfer_queue" in ha.MUSIC_ACTIONS:
            for other, info in allowed.items():
                if other == eid or players[other][0] != entry or other in (attrs.get("group_members") or []):
                    continue
                destinations.append({"id": other, "name": info["attributes"].get("friendly_name") or ha._friendly_for(other),
                                     "room": ha._AREA_MAP.get(players[other][1])})
        cards.append({
            **_media_artifact(eid, state), "id": eid, "room": ha._AREA_MAP.get(area),
            "album": attrs.get("media_album_name"), "duration": attrs.get("media_duration"),
            "position": attrs.get("media_position"), "updated": attrs.get("media_position_updated_at"),
            "shuffle": attrs.get("shuffle") if queue else None,
            "queue": queue and "get_queue" in ha.MUSIC_ACTIONS, "destinations": destinations,
        })
    return cards


def _result(result):
    outcome = getattr(result, "operation_outcome", None)
    if not outcome or not outcome.success:
        raise HTTPException(409, str(result).removeprefix("Reactive question: "))
    return {"message": str(result)}


def _control(req):
    from tools import ha_client as ha
    from tools import music_assistant as music
    from tools import music_targets as targets

    state = targets.checked_state(req.player)
    if not state or state["state"] not in ("playing", "paused"):
        raise HTTPException(409, "This speaker is no longer active.")
    attrs = state.get("attributes", {})
    if req.action == "transfer":
        if req.destination not in ha.MUSIC_PLAYERS or req.destination in (attrs.get("group_members") or []):
            raise HTTPException(422, "Choose another speaker.")
        return _result(music.transfer_music(req.destination, req.player))
    data = None
    if req.action == "shuffle":
        if req.shuffle is None or not attrs.get("active_queue") or attrs.get("shuffle") is None:
            raise HTTPException(409, "Shuffle needs an active queue.")
        service, data = "shuffle_set", {"shuffle": req.shuffle}
    elif req.action == "volume":
        if req.volume is None or attrs.get("volume_level") is None:
            raise HTTPException(422, "Choose a volume between 0 and 100.")
        service, data = "volume_set", {"volume_level": req.volume / 100}
    else:
        service = {"pause": "media_pause", "resume": "media_play", "skip": "media_next_track",
                   "previous": "media_previous_track"}[req.action]
    return _result(ha._call_service("media_player", service, req.player, data))


def register_music_routes(app, context, *, require_ready):
    @app.post("/setup/music/discover")
    def discover(req: HaTestRequest):
        from .config_store import read_config

        return _preview(req, read_config(context.config_path).get("home_assistant") or {})

    @app.get("/setup/music")
    def settings():
        require_ready()
        return _settings(False)

    @app.post("/setup/music/refresh")
    def refresh():
        require_ready()
        return _settings(True)

    @app.post("/setup/music/test")
    def test_routing(req: RoutingTest):
        require_ready()
        from tools import ha_client as ha

        settings = {**ha.HA_CONFIG, **{k: getattr(req, k) for k in ROUTING}}
        return _routes(settings, {p: ha._get_state(p) for p in ha.MUSIC_PLAYERS}, req.destination.strip())

    @app.get("/ha/music/now")
    def now():
        require_ready()
        return {"players": _now()}

    @app.get("/ha/music/queue")
    def queue(player: str):
        require_ready()
        from tools import music_assistant as music
        from tools import music_targets as targets

        state = targets.checked_state(player)
        if state and state.get("attributes", {}).get("active_queue"):
            info = music._queue(player, state["attributes"])
            if "items" in info:
                return {"count": info["items"], "current": (info.get("current_item") or {}).get("name"),
                        "next": (info.get("next_item") or {}).get("name")}
        raise HTTPException(409, "No active queue on this speaker.")

    @app.post("/ha/music/control")
    def control(req: Control):
        require_ready()
        return _control(req)

    @app.post("/ha/music/select")
    def select(req: MusicSelection):
        require_ready()
        from tools import music_choices

        result = music_choices.select(req.token, req.index, req.player, req.action)
        if result is None:
            raise HTTPException(409, "This selection expired. Ask for the music again.")
        if getattr(result, "artifact", None) and result.artifact.get("type") == "music_choices":
            return {"choices": result.artifact}
        return _result(result)

    @app.get("/ha/music/artwork/{token}/{index}")
    def artwork(token: str, index: int):
        require_ready()
        from tools import music_choices

        url = music_choices.artwork(token, index)
        if url:
            try:
                with requests.get(url, timeout=5, stream=True, allow_redirects=False) as res:
                    mime = res.headers.get("Content-Type", "").split(";")[0].lower()
                    if res.status_code == 200 and mime in {"image/jpeg", "image/png", "image/webp", "image/avif"}:
                        image = bytearray()
                        for chunk in res.iter_content(65536):
                            image.extend(chunk)
                            if len(image) > 5_000_000:
                                break
                        else:
                            return Response(bytes(image), media_type=mime, headers={"Cache-Control": "private, max-age=300"})
            except requests.RequestException:
                pass
        raise HTTPException(404, "Artwork unavailable.")
