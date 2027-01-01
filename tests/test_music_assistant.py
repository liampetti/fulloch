"""Music Assistant contracts. All effects terminate at a mocked HA HTTP boundary."""

import json
import time
from unittest.mock import Mock, call

import pytest
from fastapi.testclient import TestClient

from core.action_requests import unrequested_action
from core.satellite_context import current_satellite_ha_area, current_satellite_id
from server import routes_music
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from tests.ha_fixtures import loaded_ha  # noqa: F401
from tools import ha_client as ha
from tools import ha_devices, music_choices
from tools import ha_media as media
from tools import music_assistant as music
from tools import music_targets as targets
from tools.tool_registry import tool_registry
from utils.completeness import should_commit_provisional
from utils.hassil_fastpath import HassilFastPath
from utils.intent_catch import catchAll
from utils.voice_fastpath import VoiceFastPath, contextual_followup

SONOS = "media_player.sonos"
VSX = "media_player.vsx_924"
NATIVE = "media_player.living_room_sonos"
GROUP = "media_player.everywhere"
TV = "media_player.tv"
PLAY = "/api/services/music_assistant/play_media"
TRACK = {"media_type": "track", "name": "Blue", "uri": "provider://track/1",
         "artists": [{"name": "Singer"}, {"name": "Guest"}]}
LIST = {"media_type": "playlist", "name": "Calm Evening", "uri": "library://playlist/1"}


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(music_choices, "_records", {})
    monkeypatch.setattr(ha, "HA_TOKEN", "test")
    monkeypatch.setattr(ha, "_start_refresh_thread", lambda: None)
    monkeypatch.setattr(ha, "HA_CONFIG", {"music_entity": SONOS, "music_everywhere": SONOS, "music_explicit_only": VSX})
    monkeypatch.setattr(ha, "MUSIC_PLAYERS", {SONOS: ("entry", "living_room"), VSX: ("entry", "office")})
    monkeypatch.setattr(ha, "MUSIC_ORIGINALS", {NATIVE: SONOS})
    monkeypatch.setattr(ha, "MUSIC_ACTIONS", {k: frozenset() for k in (
        "search", "get_library", "play_media", "get_queue", "transfer_queue", "play_announcement")})
    ha.MUSIC_ACTIONS["play_media"] = {"media_id", "media_type", "enqueue", "radio_mode"}
    monkeypatch.setattr(ha, "_AREA_MAP", {"living_room": "Living Room", "office": "Office"})
    aliases = {"sonos": SONOS, "vsx-924": VSX, "living room sonos": NATIVE, "tv": TV, "everywhere": GROUP}
    monkeypatch.setattr(ha, "_ENTITY_ALIASES", aliases)
    monkeypatch.setattr(ha, "_ENTITY_METADATA", {eid: {"friendly_name": label} for label, eid in aliases.items()})
    monkeypatch.setattr(ha, "_ENTITY_CAPABILITIES", {"domain:tts": {"tts.local"}})
    monkeypatch.setattr(ha, "_PREFERRED_ENTITIES", frozenset())
    monkeypatch.setattr(targets, "_recent", {})
    monkeypatch.setattr(music, "time", Mock())
    state = {"state": "playing", "attributes": {"active_queue": "q", "media_content_id": TRACK["uri"],
                                              "media_title": "Blue", "media_artist": "Singer"}}
    monkeypatch.setattr(ha, "_get_state", Mock(return_value=state))
    monkeypatch.setattr(ha, "_post", Mock())
    results = {"get_library": {"items": [LIST]}, "search": {"tracks": [TRACK]},
               "get_queue": {SONOS: {"queue_id": "q", "active": True, "items": 2, "current_item": {"name": "Blue"},
                                     "next_item": {"name": "Green"}}}}
    monkeypatch.setattr(ha, "_call_service_with_response", Mock(side_effect=lambda d, s, p: results[s]))
    return results


@pytest.fixture
def dashboard(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(ha, "MUSIC_REFRESH_FAILED", False)
    monkeypatch.setattr(ha, "MUSIC_REFRESHED", 100)
    monkeypatch.setattr(ha, "HA_URL", "https://ha.local")
    monkeypatch.setattr(ha, "_render_template", Mock(return_value='[[["hassio","abc_music_assistant"]]]'))
    path = tmp_path / "config.yml"
    path.write_text(f"""home_assistant:
  url: https://ha.local
  music_entity: {SONOS}
  music_everywhere: {SONOS}
  music_explicit_only: {VSX}
""")
    assistant = Mock()
    assistant.apply_hot_config.return_value = set()
    ctx = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(path))
    with TestClient(create_app(context=ctx)) as client:
        yield client


def test_wizard_isolated_discovery_and_token_scope(dashboard, monkeypatch):
    monkeypatch.setattr("server.credentials_store.get_credential", lambda _: "saved-secret")
    post = Mock()
    monkeypatch.setattr(routes_music.requests, "post", post)
    url = "/setup/music/discover"
    assert dashboard.post(url, json={"url": "https://other.local"}).status_code == 422
    post.assert_not_called()
    template, library = Mock(status_code=200), Mock(status_code=200)
    speaker = {"name": "Sonos", "state": "idle", "members": [], "group": False}
    template.json.return_value = [[SONOS, "entry", None, "Sonos", "Era", "Speaker", speaker],
                                  [NATIVE, None, "Living Room", "Sonos", "Era", "Speaker", speaker],
                                  [VSX, "entry", None, None, None, None, dict(speaker, name="VSX")]]
    library.json.return_value = {"service_response": {"items": [LIST]}}
    post.side_effect = [template, library]
    response = dashboard.post(url, json={"url": "https://ha.local/"})
    assert "saved-secret" not in response.text
    assert response.json()["playlists"] == 1
    assert response.json()["speakers"][0]["room"] == "Living Room"
    assert [p["restricted"] for p in response.json()["speakers"]] == [False, True]
    assert [c.args[0] for c in post.call_args_list] == [
        "https://ha.local/api/template", "https://ha.local/api/services/music_assistant/get_library?return_response=true"]
    assert all(c.kwargs["allow_redirects"] is False for c in post.call_args_list)
    assert ha.HA_TOKEN == "test"
    ha._post.assert_not_called()


def test_music_settings_refresh_and_routing_preview_never_mutate(dashboard, monkeypatch):
    refresh = Mock()
    monkeypatch.setattr(ha, "refresh_entities", refresh)
    data = dashboard.get("/setup/music").json()
    assert data["connected"] and data["refreshed"] == 100 and data["playlists"] == 1
    assert data["url"] == "https://ha.local/hassio/ingress/abc_music_assistant"
    assert [p["id"] for p in data["speakers"]] == [SONOS, VSX]
    assert data["speakers"][0]["room"] == "Living Room"
    assert data["speakers"][1]["restricted"]
    assert data["routes"] == {"default": SONOS, "everywhere": SONOS}
    assert "play_media" in data["actions"]
    draft = {"music_entity": VSX, "music_everywhere": SONOS, "music_explicit_only": "", "destination": "office"}
    assert dashboard.post("/setup/music/test", json=draft).json() == {
        "default": VSX, "everywhere": SONOS, "destination": VSX}
    assert targets.candidate() == SONOS
    refresh.assert_not_called()
    ha._get_state.return_value = {"state": "unavailable"}
    data = dashboard.post("/setup/music/refresh").json()
    refresh.assert_called_once()
    assert not data["routes"]["default"] and data["warnings"]
    ha._post.assert_not_called()


def test_music_settings_validate_merged_config_and_apply_without_restart(dashboard):
    def update(**values):
        return dashboard.put("/config", json={"updates": {f"home_assistant.{k}": v for k, v in values.items()}})

    assert update(music_entity=VSX).status_code == 422
    assert update(music_everywhere="VSX").status_code == 422
    assert update(music_explicit_only=NATIVE).status_code == 422
    assert update(music_explicit_only="VSX").status_code == 422
    assert targets.candidate() == SONOS
    targets._recent["old"] = (0, SONOS)
    old = music.music_library().artifact
    result = update(music_explicit_only="", music_entity=VSX).json()
    assert not result["restart_required"] and all(c["hot_applied"] for c in result["applied"])
    assert not targets._recent
    assert music_choices.select(old["token"], 0, SONOS, "play") is None
    assert targets.candidate() == ha.MUSIC_ENTITY == VSX
    assert targets.candidate("everywhere") == SONOS
    ha._post.assert_not_called()


def test_now_playing_only_shows_valid_active_players(dashboard):
    states = [dict(ha._get_state.return_value, entity_id=SONOS), {"entity_id": VSX, "state": "idle", "attributes": {}}]
    attrs = states[0]["attributes"]
    attrs.update(media_album_name="Record", volume_level=0.25, media_duration=200, media_position=7, shuffle=False)
    ha._render_template.return_value = json.dumps(states)
    card, = dashboard.get("/ha/music/now").json()["players"]
    assert card["title"] == "Blue" and card["album"] == "Record" and card["volume"] == 25
    assert card["position"] == 7 and card["duration"] == 200 and card["shuffle"] is False
    assert card["artwork_url"] == f"/media-artwork/{SONOS}" and card["destinations"][0]["id"] == VSX
    assert dashboard.get("/ha/music/queue", params={"player": SONOS}).json() == {
        "count": 2, "current": "Blue", "next": "Green"}
    attrs["group_members"] = [SONOS, VSX]
    ha._render_template.return_value = json.dumps(states)
    assert dashboard.get("/ha/music/now").json()["players"] == []
    assert dashboard.post("/ha/music/control", json={"action": "resume", "player": SONOS}).status_code == 409
    ha._post.assert_not_called()


@pytest.mark.parametrize(("action", "args", "service", "expected"), [
    ("pause", {}, "media_pause", {}), ("resume", {}, "media_play", {}),
    ("previous", {}, "media_previous_track", {}), ("skip", {}, "media_next_track", {}),
    ("volume", {"volume": 26}, "volume_set", {"volume_level": 0.26}),
    ("shuffle", {"shuffle": True}, "shuffle_set", {"shuffle": True}),
])
def test_now_playing_control_uses_only_selected_player(dashboard, action, args, service, expected):
    ha._get_state.return_value["attributes"].update(volume_level=0.25, shuffle=False)
    response = dashboard.post("/ha/music/control", json={"player": SONOS, "action": action, **args})
    assert response.is_success
    ha._post.assert_called_once_with(f"/api/services/media_player/{service}", json={"entity_id": SONOS, **expected})


def test_no_implicit_move_and_no_unknown_controls(dashboard):
    url = "/ha/music/control"
    for data in ({"action": "volume", "volume": 101}, {"action": "turn_on"},
                 {"action": "transfer"}, {"action": "transfer", "destination": "everywhere"},
                 {"action": "pause", "player": TV}):
        assert not dashboard.post(url, json={"player": SONOS, **data}).is_success
    ha._post.assert_not_called()
    assert dashboard.post(url, json={"action": "transfer", "destination": VSX, "player": SONOS}).is_success
    ha._post.assert_called_once_with("/api/services/music_assistant/transfer_queue",
                                     json={"entity_id": VSX, "source_player": SONOS})


def test_chat_choices_are_exact_and_revalidated(dashboard, setup, monkeypatch):
    second = dict(LIST, name="calm evening", uri="library://playlist/2")
    setup["get_library"]["items"].append(second)
    choices = music.play_song("Calm Evening playlist").artifact
    assert choices["selected"] == SONOS and len(choices["items"]) == 2
    assert "library://" not in json.dumps(choices)
    url = "/ha/music/select"
    req = {"token": choices["token"], "index": 1, "action": "queue", "player": SONOS}
    for invalid in ({"index": -1}, {"index": 2}, {"token": "unknown"}, {"player": TV}, {"action": "transfer"}):
        assert not dashboard.post(url, json={**req, **invalid}).is_success
    monkeypatch.setattr(ha, "_DENIED_ENTITIES", {NATIVE})
    assert not dashboard.post(url, json=req).is_success
    ha._post.assert_not_called()
    monkeypatch.setattr(ha, "_DENIED_ENTITIES", set())
    assert dashboard.post(url, json=req).is_success
    ha._post.assert_called_once_with(PLAY, json={"entity_id": SONOS, "media_id": second["uri"],
                                                "media_type": "playlist", "enqueue": "add"})
    music_choices.clear()
    assert dashboard.post(url, json=req).status_code == 409


def test_chat_choices_expire_and_queue_requests_cannot_replace_playback(dashboard, setup, monkeypatch):
    setup["get_library"]["items"].append(dict(LIST, uri="library://playlist/2"))
    choices = music.queue_music("Calm Evening playlist").artifact
    payload = {"player": SONOS, "token": choices["token"], "index": 0, "action": "play"}
    assert dashboard.post("/ha/music/select", json=payload).status_code == 409
    monkeypatch.setattr(music_choices, "time", Mock())
    music_choices.time.monotonic.return_value = time.monotonic() + 1801
    assert dashboard.post("/ha/music/select", json={**payload, "action": "queue"}).status_code == 409
    ha._post.assert_not_called()


def test_chat_speaker_clarification_and_artwork(dashboard, monkeypatch, setup):
    pending = music.play_song("Blue by Guest", entity="unknown").artifact
    assert pending["choose_speaker"] and not pending["selected"]
    ha._post.assert_not_called()
    payload = {"token": pending["token"], "index": 0, "action": "play", "player": SONOS}
    assert dashboard.post("/ha/music/select", json=payload).is_success
    assert ha._post.call_args.kwargs["json"]["media_id"] == TRACK["uri"]
    assert music.now_playing().artifact["music_player"] == SONOS
    assert music.music_library().artifact["items"][0]["kind"] == "playlist"
    setup["search"]["tracks"] = [dict(TRACK, image="https://i.scdn.co/image/abc"),
                                 dict(TRACK, image="https://ha.local/api/secret")]
    choices = music.search_music("Blue").artifact
    assert [row["image"] for row in choices["items"]] == [True, False]
    get = Mock()
    monkeypatch.setattr(routes_music.requests, "get", get)
    path = f"/ha/music/artwork/{choices['token']}"
    assert dashboard.get(f"{path}/1").status_code == 404
    get.assert_not_called()
    response = Mock(status_code=200, headers={"Content-Type": "image/png"})
    response.iter_content.return_value = [b"png"]
    get.return_value.__enter__ = Mock(return_value=response)
    get.return_value.__exit__ = Mock(return_value=False)
    assert dashboard.get(f"{path}/0").content == b"png"
    get.assert_called_once_with("https://i.scdn.co/image/abc", timeout=5, stream=True, allow_redirects=False)


def test_discovery_pairs_single_native_device_excludes_tv_and_detects_schema(setup, monkeypatch):
    ha._ENTITY_METADATA[TV]["device_class"] = "tv"
    rows = [[NATIVE, None, "living_room", "Sonos", "Era", "Speaker"],
            [SONOS, "entry", None, "SONOS", "Era", "Speaker"],
            [TV, "entry", "living_room", None, None, None]]
    monkeypatch.setattr(ha, "_render_template", lambda _: json.dumps(rows))
    request = Mock()
    request.return_value.json.return_value = [
        {"domain": "music_assistant", "services": {"play_media": {"fields": {"shuffle": {}}}}}]
    monkeypatch.setattr(ha, "_get", request)
    assert ha._fetch_music_assistant() == (
        {SONOS: ("entry", "living_room")}, {"play_media": {"shuffle"}}, {NATIVE: SONOS})
    rows.append([VSX, "entry", None, "Sonos", "Era", "Speaker"])
    assert ha._fetch_music_assistant()[2] == {}
    rows.clear()
    assert ha._fetch_music_assistant() == ({}, {}, {})
    assert request.call_args_list == [call("/api/services")] * 2


@pytest.mark.parametrize("entity", [None, "everywhere", "all speakers", "Sonos", "Living Room", NATIVE])
def test_only_sonos_by_default_even_when_vsx_is_active_or_local(setup, entity):
    token = current_satellite_ha_area.set("office")
    try:
        targets.remember(VSX)
        assert targets.candidate(entity, followup=True) == SONOS
        music.play_song("Blue by Guest", entity=entity)
        media.resume(entity)
        media.volume_set(entity, 23)
        assert [c.kwargs["json"]["entity_id"] for c in ha._post.call_args_list] == [SONOS] * 3
        assert ha._post.call_args.kwargs["json"]["volume_level"] == 0.23
    finally:
        current_satellite_ha_area.reset(token)


@pytest.mark.parametrize("target", ["VSX", "VSX-924", "the VSX receiver", VSX])
def test_named_vsx(setup, target):
    music.play_song(f"Blue by Guest on {target}")
    ha._post.assert_called_once_with(PLAY, json={"entity_id": VSX, "media_id": TRACK["uri"],
                                               "media_type": "track", "enqueue": "replace"})


def test_restricted_receiver_requires_explicit_destination(setup, monkeypatch):
    action = {"intent": "play_song", "args": ["Blue", None, "VSX"]}
    for text in ("Play Blue by VSX", "Play VSX on Sonos", "Play Blue but not on VSX"):
        assert unrequested_action([action], text, [], tool_registry) == "play_song"
    assert unrequested_action([action], "Play Blue on VSX", [], tool_registry) is None
    assert not music.play_song("Blue but not on VSX").operation_outcome.success
    monkeypatch.setattr(ha, "_resolve_entity", lambda *a, **kw: VSX)
    for tool in (ha_devices.turn_on, ha_devices.turn_off, ha_devices.toggle):
        assert not tool("receiver").operation_outcome.success
    ha._post.assert_not_called()
    ha_devices.turn_on("VSX")
    ha._post.assert_called_once_with("/api/services/media_player/turn_on", json={"entity_id": VSX})


def test_receiver_is_not_inherited_by_contextual_commands(setup, monkeypatch):
    monkeypatch.setattr(tool_registry, "is_available", lambda name: True)
    context = {"intent": "turn_off", "scope": "entity", "target": VSX, "time": time.monotonic()}
    assert contextual_followup("turn it on", context) is None
    assert VoiceFastPath(["en"], "./data/intents").followup("turn it on", context, None) is None
    assert contextual_followup("resume it", {"intent": "pause", "target": "VSX"}) is None
    for text in ("pause", "resume", "skip", "previous on VSX"):
        assert not should_commit_provisional(text, catchAll(text))


def test_media_class_and_shuffle_cannot_fall_through_to_track(setup):
    action = HassilFastPath._local_action("HassMediaSearchAndPlay", {
        "media_class": "playlist", "search_query": "Blue", "name": SONOS,
    })
    assert action["args"] == {"artist_query": "Blue", "media_type": "playlist", "entity": SONOS}
    assert not music.play_song(**action["args"]).operation_outcome.success
    assert not music.play_song("Blue", shuffle=True).operation_outcome.success
    ha._post.assert_not_called()


@pytest.mark.parametrize("query", ["Blue by Guest in Atlantis", "music in Office", "music on TV",
                                  "Calm Evening playlist in the garage", "music in the missing room"])
def test_unknown_off_limits_and_empty_rooms_never_redirect(setup, query):
    assert not music.play_song(query).operation_outcome.success
    ha._post.assert_not_called()
    ha._call_service_with_response.assert_not_called()


def test_title_with_preposition_needs_full_match_or_explicit_qualification(setup):
    assert not music.play_song("Blue in Atlantis").operation_outcome.success
    ha._post.assert_not_called()
    setup["search"]["tracks"] = [dict(TRACK, name="Take on Me")]
    assert music.play_song("Take on Me").operation_outcome.success
    assert targets.split_destination("Take on Me by Guest") == ("Take on Me by Guest", None)
    assert targets.split_destination("Evenings in Paris playlist") == ("Evenings in Paris playlist", None)
    assert targets.split_destination("Take on Me by Guest on Sonos") == ("Take on Me by Guest", "Sonos")


def test_legacy_default_and_explicit_native_device_restrictions(setup, monkeypatch):
    ha.HA_CONFIG.clear()
    ha.HA_CONFIG["spotify_entity"] = NATIVE
    monkeypatch.setattr(ha, "MUSIC_ENTITY", NATIVE)
    assert targets.candidate() == SONOS
    ha.HA_CONFIG["music_explicit_only"] = SONOS
    monkeypatch.setattr(ha, "AVR_ENTITY", NATIVE)
    assert targets.candidate("living room") is None
    assert media._media_target(None, prefer_music=False) is None
    assert targets.candidate(NATIVE) == SONOS


def test_no_effect_when_discovery_or_library_read_fails(setup):
    setup["get_library"] = None
    assert not music.play_song("Calm Evening playlist").operation_outcome.success
    ha.MUSIC_ACTIONS.clear()
    assert not music.play_song("music").operation_outcome.success
    ha._post.assert_not_called()


@pytest.mark.parametrize("reason", ["unavailable", "denied", "denied_native", "grouped", "missing", "duplicate"])
def test_no_speaker_substitution(setup, monkeypatch, reason):
    if reason == "unavailable":
        ha._get_state.return_value["state"] = "unavailable"
    elif reason.startswith("denied"):
        monkeypatch.setattr(ha, "_DENIED_ENTITIES", frozenset({NATIVE if reason == "denied_native" else SONOS}))
    elif reason == "grouped":
        ha._get_state.return_value["attributes"]["group_members"] = [SONOS, VSX]
    elif reason == "duplicate":
        ha.MUSIC_PLAYERS["media_player.duplicate"] = ("entry", "living_room")
        ha._ENTITY_ALIASES_MULTI["sonos"] = [SONOS, "media_player.duplicate"]
        ha.HA_CONFIG["music_entity"] = "Sonos"
    else:
        ha.MUSIC_PLAYERS.pop(SONOS)
    assert not music.play_song("music").operation_outcome.success
    media.resume()
    media.volume_up()
    ha._post.assert_not_called()


def test_group_must_be_known_and_every_member_allowed(setup, monkeypatch):
    ha.HA_CONFIG.clear()
    ha.MUSIC_PLAYERS[GROUP] = ("entry", None)
    ha._ENTITY_METADATA[GROUP]["mass_player_type"] = "group"
    attrs = ha._get_state.return_value["attributes"]
    assert not music.play_song("music everywhere").operation_outcome.success
    attrs["group_members"] = [SONOS, VSX]
    monkeypatch.setattr(ha, "_DENIED_ENTITIES", frozenset({VSX}))
    assert not music.play_song("music everywhere").operation_outcome.success
    ha._post.assert_not_called()
    monkeypatch.setattr(ha, "_DENIED_ENTITIES", frozenset())
    assert "Playing Blue" in music.play_song("music everywhere")
    ha._post.assert_called_once_with("/api/services/media_player/media_play", json={"entity_id": GROUP})


def test_followups_scoped_to_caller_and_room(setup):
    ha.HA_CONFIG.clear()
    area = current_satellite_ha_area.set("living_room")
    sid = current_satellite_id.set("satellite")
    try:
        assert targets.candidate() == SONOS
        music.play_song("music", entity="Office")
        for tool in (media.pause, media.resume, media.skip, media.previous, media.volume_up,
                     media.volume_down, media.ha_mute):
            tool()
            assert ha._post.call_args.kwargs["json"]["entity_id"] == VSX
        current_satellite_id.set("other")
        media.pause()
        assert ha._post.call_args.kwargs["json"]["entity_id"] == SONOS
        media.pause("TV")
        assert ha._post.call_args.kwargs["json"]["entity_id"] == TV
    finally:
        current_satellite_id.reset(sid)
        current_satellite_ha_area.reset(area)


def test_second_page_exact_playlist_wins_with_legacy_shuffle(setup):
    partials = [dict(LIST, name=f"Calm Evening {i}", uri=f"library://playlist/{i+2}") for i in range(100)]
    ha._call_service_with_response.side_effect = [{"items": partials}, {"items": [LIST]}, setup["get_queue"]]
    ha._get_state.side_effect = [{"state": "idle"}, {"state": "idle"}, ha._get_state.return_value]
    args = catchAll("shuffle the Calm Evening playlist everywhere")["actions"][0]["args"]
    assert "Playing Blue" in music.play_song(**args)
    assert ha._call_service_with_response.call_args_list[1].args[2]["offset"] == 100
    assert ha._post.call_args_list == [
        call(PLAY, json={"entity_id": SONOS, "media_id": LIST["uri"], "media_type": "playlist", "enqueue": "replace"}),
        call("/api/services/media_player/shuffle_set", json={"entity_id": SONOS, "shuffle": True}),
    ]


def test_missing_or_ambiguous_playlist_never_plays_a_substitute(setup):
    setup["get_library"]["items"].append(dict(LIST, name="calm evening", uri="library://playlist/2"))
    for query in ("Calm Evening playlist", "unknown playlist"):
        assert music.play_song(query).startswith("Reactive question:")
    ha._post.assert_not_called()
    setup["get_library"]["items"][1]["favorite"] = True
    ha.MUSIC_ACTIONS["play_media"] = {"shuffle"}
    music.play_song("Calm Evening playlist", shuffle=True)
    assert ha._post.call_count == 1
    assert ha._post.call_args.kwargs["json"]["media_id"] == "library://playlist/2"
    assert ha._post.call_args.kwargs["json"]["shuffle"] is True


def test_dominance_fallback_plays_and_says_closest(setup, monkeypatch):
    monkeypatch.setattr(music.match, "_best_semantic_playlist", lambda *_: None)
    best = dict(TRACK, name="Yesterday Tonight", uri="provider://track/9")
    setup["search"] = {"tracks": [dict(TRACK, name="Completely Different", uri="provider://track/8"), best]}
    ha._get_state.return_value["attributes"].update(media_content_id=best["uri"], media_title="Yesterday Tonight")
    result = music.play_song("yestardey")
    assert ha._post.call_args.kwargs["json"]["media_id"] == best["uri"]
    assert "closest match" in result


def test_dominance_fallback_refuses_a_close_group(setup, monkeypatch):
    monkeypatch.setattr(music.match, "_best_semantic_playlist", lambda *_: None)
    setup["search"] = {"tracks": [dict(TRACK, name="Yesterday's Kids", uri="provider://track/9"),
                                  dict(TRACK, name="Yesterday Tonight", uri="provider://track/8")]}
    assert music.play_song("yestardey").startswith("Reactive question:")
    ha._post.assert_not_called()


def test_ambiguous_playlists_auto_pick_only_a_clear_dominant(setup):
    setup["get_library"]["items"] = [
        {"media_type": "playlist", "name": "Driving At Night", "uri": "library://playlist/7"},
        {"media_type": "playlist", "name": "Night Driving Mix", "uri": "library://playlist/8"},
    ]
    ha._get_state.return_value["attributes"].update(media_content_id="library://playlist/8",
                                                    media_title="Night Driving Mix")
    result = music.play_song("night driving")
    assert ha._post.call_args.kwargs["json"]["media_id"] == "library://playlist/8"
    assert "closest match" in result


def test_ambiguous_playlists_still_offer_the_card_when_tied(setup):
    setup["get_library"]["items"] = [
        {"media_type": "playlist", "name": "Cooking Slowly", "uri": "library://playlist/9"},
        {"media_type": "playlist", "name": "Cooking Jazz Dinner", "uri": "library://playlist/10"},
    ]
    assert music.play_song("cooking").startswith("Reactive question:")
    ha._post.assert_not_called()


def test_shuffle_error_does_not_repeat_playback(setup):
    ha._post.side_effect = [Mock(), ha.requests.exceptions.Timeout()]
    ha._get_state.side_effect = [{"state": "idle"}, {"state": "idle"}, ha._get_state.return_value]
    assert not music.play_song("Calm Evening playlist", shuffle=True).operation_outcome.success
    assert [c.args[0] for c in ha._post.call_args_list] == [PLAY, "/api/services/media_player/shuffle_set"]


@pytest.mark.parametrize("kind", ["artist", "album", "radio", "audiobook", "podcast"])
def test_plays_native_context_and_radio_mode(setup, kind):
    item = {"name": "Ocean", "media_type": kind, "uri": f"library://{kind}/5"}
    setup["search"] = {kind if kind == "radio" else kind + "s": [item]}
    music.play_song("Ocean", media_type=kind, radio_mode=kind == "artist")
    payload = ha._post.call_args.kwargs["json"]
    assert payload["media_id"] == item["uri"]
    assert payload.get("radio_mode", False) == (kind == "artist")


def test_filtered_search_fallback_and_stale_metadata(setup):
    ha._call_service_with_response.side_effect = [{"tracks": []}, {"tracks": [TRACK]}] + [setup["get_queue"]] * 4
    ha._get_state.return_value["attributes"].update(media_content_id="provider://previous", media_title="Stale")
    result = music.play_song("Guest", "Blue")
    assert not result.operation_outcome.success and "Stale" not in result
    first, second = [c.args[2] for c in ha._call_service_with_response.call_args_list[:2]]
    assert first["artist"] == "Guest" and first["name"] == "Blue"
    assert second["name"] == "Guest Blue" and "artist" not in second
    assert ha._post.call_count == 1


def test_no_shuffle_of_an_old_queue(setup):
    result = music.play_song("Calm Evening playlist", shuffle=True)
    assert not result.operation_outcome.success
    assert [c.args[0] for c in ha._post.call_args_list] == [PLAY]


def test_no_shuffle_if_queue_identity_changed_during_verification(setup):
    setup["get_queue"][SONOS]["queue_id"] = "other"
    ha._get_state.side_effect = [{"state": "idle"}] * 2 + [ha._get_state.return_value] * 4
    assert not music.play_song("Calm Evening", shuffle=True).operation_outcome.success
    assert [c.args[0] for c in ha._post.call_args_list] == [PLAY]


def test_verified_queue_can_confirm_if_ha_title_is_stale(setup):
    attrs = ha._get_state.return_value["attributes"]
    attrs.update(media_content_id="provider://previous", media_title="Stale")
    queue = setup["get_queue"][SONOS]
    queue["current_item"]["media_item"] = TRACK
    assert "Playing Blue by Singer" in music.play_song("Blue by Guest")
    queue["queue_id"] = "other"
    assert not music.play_song("Blue by Guest").operation_outcome.success
    assert not music.music_queue().operation_outcome.success


def test_album_by_artist_and_tied_tracks_use_library_history(setup):
    album = dict(TRACK, media_type="album", uri="library://album/1")
    setup["search"]["albums"] = [album]
    music.play_song("the album Blue by Guest")
    assert ha._post.call_args.kwargs["json"]["media_id"] == album["uri"]
    ha.MUSIC_ACTIONS["get_library"] = {"order_by"}
    favorite = dict(TRACK, uri="library://track/9")
    other = dict(TRACK, uri="library://track/5")
    ha._call_service_with_response.side_effect = [{"tracks": [other, favorite]}, {"items": [favorite]}, None]
    ha._get_state.return_value["attributes"]["media_content_id"] = favorite["uri"]
    music.play_song("Blue by Guest")
    assert ha._post.call_args.kwargs["json"]["media_id"] == favorite["uri"]
    assert ha._call_service_with_response.call_args.args[2]["order_by"] == "play_count_desc"


def test_missing_integration_and_unsupported_actions(setup):
    assert music._available()
    ha.MUSIC_ACTIONS["play_media"] = {"media_id"}
    assert not music.queue_music("Blue").operation_outcome.success
    assert not music.play_song("Blue", radio_mode=True).operation_outcome.success
    ha.MUSIC_PLAYERS.clear()
    assert not music._available()
    assert not music.play_song("Blue").operation_outcome.success
    ha._post.assert_not_called()


def test_mood_and_library_preference(setup, monkeypatch):
    monkeypatch.setattr(music.match, "_best_semantic_playlist", lambda *_: LIST)
    music.play_song("something for cooking")
    assert ha._post.call_args.kwargs["json"]["media_id"] == LIST["uri"]
    setup["search"]["tracks"].append(dict(TRACK, favorite=True, uri="library://track/25"))
    music.play_song("Blue by Guest")
    assert ha._post.call_args.kwargs["json"]["media_id"] == "library://track/25"


def test_read_actions_and_idle_queue(setup):
    assert "Blue" in music.search_music("Blue", library_only=True)
    assert ha._call_service_with_response.call_args.args[2]["library_only"]
    assert "Calm Evening" in music.music_library()
    assert "Green" in music.music_queue()
    assert "Playing Blue by Singer" in music.now_playing()
    ha._get_state.return_value = {"state": "idle"}
    assert "no active" in music.music_queue()
    assert "Nothing" in music.now_playing()
    assert not music.queue_music("Blue").operation_outcome.success
    ha._post.assert_not_called()


def test_enqueue_transfer_and_announcement(setup):
    music.queue_music("Blue by Guest")
    assert ha._post.call_args.kwargs["json"]["enqueue"] == "add"
    music.queue_music("Blue by Guest", play_next=True)
    assert ha._post.call_args.kwargs["json"]["enqueue"] == "next"
    music.transfer_music("VSX")
    ha._post.assert_called_with("/api/services/music_assistant/transfer_queue",
                                json={"entity_id": VSX, "source_player": SONOS})
    music.announce_music("everywhere", "Tea & coffee")
    ha._post.assert_called_with("/api/services/media_player/play_media", json={
        "entity_id": SONOS, "media_content_type": "music", "announce": True,
        "media_content_id": "media-source://tts/tts.local?message=Tea+%26+coffee",
        "extra": {"use_pre_announce": False}})


def test_cross_instance_transfer_and_ambiguous_tts_fail_closed(setup):
    ha.MUSIC_PLAYERS[VSX] = ("other", None)
    ha._ENTITY_CAPABILITIES["domain:tts"].add("tts.cloud")
    assert not music.transfer_music("VSX").operation_outcome.success
    assert not music.announce_music("Sonos", "Test").operation_outcome.success
    ha._post.assert_not_called()


@pytest.mark.parametrize("command, intent, args", [
    ("What's playing in the Living Room?", "now_playing", ["Living Room"]),
    ("What's up next?", "music_queue", []),
    ("Move the music from Sonos to VSX", "transfer_music", ["VSX", "Sonos"]),
    ("Announce on the kitchen speaker that dinner is ready", "announce_music", ["kitchen", "dinner is ready"]),
    ("Play Blue next", "queue_music", {"query": "Blue", "play_next": True}),
    ("Add Blue to the queue", "queue_music", {"query": "Blue", "play_next": False}),
    ("Play Blue next on VSX", "queue_music", {"query": "Blue", "play_next": True, "entity": "VSX"}),
    ("Stop music everywhere", "pause", ["everywhere"]),
    ("Previous on Sonos", "previous", ["Sonos"]),
    ("Resume on VSX", "resume", ["VSX"]),
    ("Skip in the office", "skip", ["office"]),
    ("Play radio based on Ocean", "play_song", {"artist_query": "Ocean", "radio_mode": True}),
])
def test_music_routing_and_permissions(command, intent, args):
    action = {"intent": intent, "args": args}
    assert catchAll(command) == {"actions": [action]}
    assert unrequested_action([action], command, [], tool_registry) is None
    if intent not in ("now_playing", "music_queue"):
        assert unrequested_action([action], "What is playing?", [], tool_registry) == intent


@pytest.mark.parametrize("intent,args", [
    ("play_song", ["Blue on VSX"]), ("play_song", ["Blue", None, "VSX"]),
    ("resume", ["VSX"]), ("transfer_music", ["Sonos", "VSX"]),
    ("announce_music", ["VSX", "hello"]), ("queue_music", ["Blue", "VSX"]),
])
def test_model_cannot_add_or_reverse_an_explicit_target(intent, args):
    prompt = "Play Blue and resume and move music from Sonos to VSX and announce on Sonos and queue Blue"
    assert unrequested_action([{"intent": intent, "args": args}], prompt, [], tool_registry) == intent
