"""Typed browser room context through HTTP, real dispatch, and HA boundaries."""

import json
from base64 import b64decode
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import BadRequestError
from PIL import Image, PngImagePlugin

from core.llm_openai import load_openai
from core.satellite import SatelliteSession
from core.satellite_context import current_satellite_ha_area
from server.dashboard import create_app
from server.lifecycle import READY, AppContext, Lifecycle
from tools import ha_client, ha_devices
from tools.tool_registry import tool_registry


@pytest.fixture
def room_chat(tmp_path, monkeypatch):
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    monkeypatch.setattr("core.satellite_context._current_assistant", None)
    monkeypatch.setattr("server.auth.load_sessions", lambda: {})
    monkeypatch.setattr(ha_client, "_loaded", True)
    monkeypatch.setattr(ha_client, "HA_TOKEN", "test-token")
    monkeypatch.setattr(ha_client, "_AREA_MAP", {
        "downstairs_office": "Downstairs Office", "kitchen": "Kitchen",
    })
    aliases = {
        "entry light": "light.entry_light",
        "downstairs office": "light.office",
        "office pendant": "light.office_pendant",
        "kitchen light": "light.kitchen",
    }
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES", aliases)
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES_MULTI", {k: [v] for k, v in aliases.items()})
    monkeypatch.setattr(ha_client, "_DENIED_ENTITIES", frozenset())
    monkeypatch.setattr(ha_client, "_render_template", Mock(side_effect=lambda template: json.dumps(
        ["light.office", "light.office_pendant"] if "downstairs_office" in template
        else ["light.kitchen"]
    )))
    post = Mock(return_value=Mock())
    monkeypatch.setattr(ha_client, "_post", post)
    # Ensure both normal dispatch and the local tool schema are exercised,
    # regardless of the developer machine's integration configuration.
    for attr in ("_tools", "_schemas", "_aliases", "_availability"):
        monkeypatch.setattr(tool_registry, attr, {})
    for name in ("turn_on", "turn_off", "toggle"):
        tool_registry.register_tool(getattr(ha_devices, name), name=name)
    tool_registry.register_tool(ha_devices.set_ha_brightness, name="ha_set_brightness")

    with patch("core.assistant.AudioCapture", return_value=MagicMock()):
        from core.assistant import Assistant

        assistant = Assistant(wakeword="hey atticus", barge_in="off")
    assistant.models_ready.set()
    assistant.llm_enabled = False
    assistant.laya_enabled = False
    assistant._generate_with_context_recovery = Mock(side_effect=AssertionError("No LLM needed"))
    config = tmp_path / "config.yml"
    config.write_text("general: {}\n")
    context = AppContext(lifecycle=Lifecycle(phase=READY), assistant=assistant, config_path=str(config))
    with TestClient(create_app(context=context)) as http:
        yield http, assistant, post


@pytest.fixture
def screenshot():
    buffer = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Private", "Original metadata")
    Image.new("RGB", (32, 32), "red").save(buffer, "PNG", pnginfo=metadata)
    return buffer.getvalue()


def test_image_chat_bypasses_ha_and_persists_only_metadata(room_chat, screenshot):
    http, assistant, ha_post = room_chat
    _, model = load_openai()
    assistant.slm_model = model
    assistant.llm_backend = "openai"
    assistant.generate_conversation_title = Mock(return_value="Image question")
    chunk = SimpleNamespace(usage=None, choices=[SimpleNamespace(
        delta=SimpleNamespace(content="The screenshot shows a red square."), finish_reason="stop",
    )])
    provider_request = httpx.Request("POST", "http://model.test/v1/chat/completions")
    provider_error = BadRequestError("Image rejected", response=httpx.Response(400, request=provider_request), body=None)
    create = Mock(side_effect=[provider_error, iter([chunk])])
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    fields = {"text": "turn on lights", "ha_area": "kitchen", "conversation_revision": "0"}
    files = {"image": ("screenshot.png", screenshot, "image/png")}
    assert http.get("/status").json()["image_attachments"] is True
    rejected = http.post("/chat", data=fields, files=files)
    assert rejected.status_code == 422
    assert http.get("/history?state=true").json()["events"] == []

    result = http.post("/chat", data=fields, files=files)
    assert result.json() == {"answer": "The screenshot shows a red square."}
    sent = create.call_args.kwargs
    assert "tools" not in sent and "grammar" not in sent["extra_body"]
    question, image = sent["messages"][-1]["content"]
    assert question == {"type": "text", "text": fields["text"]}
    encoded = image["image_url"]["url"].removeprefix("data:image/png;base64,")
    with Image.open(BytesIO(b64decode(encoded))) as normalized:
        assert normalized.getpixel((0, 0)) == (255, 0, 0)
        assert "Private" not in normalized.info
    ha_post.assert_not_called()
    events = http.get("/history?state=true").json()["events"]
    assert [event["role"] for event in events] == ["user", "assistant"]
    assert events[0]["attachment"] == {"filename": "screenshot.png", "media_type": "image/png"}
    assert encoded not in json.dumps(events)


def test_image_chat_rejects_unsupported_stale_or_invalid_uploads(room_chat, screenshot):
    http, assistant, ha_post = room_chat
    files = {"image": ("screenshot.png", screenshot, "image/png")}
    fields = {"text": "What is this?", "conversation_revision": "0"}
    assert http.post("/chat", data=fields, files=files).status_code == 422
    assistant.slm_model = SimpleNamespace(image_input=True, generate=Mock())
    assert http.post("/chat", data={**fields, "conversation_revision": "1"}, files=files).status_code == 409
    assert http.post("/chat", data=fields, files={"image": ("fake.png", b"not a PNG", "image/png")}).status_code == 415
    assert http.post("/chat", data=fields, files=list(files.items()) * 2).status_code == 400
    assert http.post(
        "/chat", data=fields, files={"image": ("too-big.png", b"x" * (9 * 1024 * 1024), "image/png")},
    ).status_code == 413
    tall = BytesIO()
    Image.new("RGB", (10, 4097)).save(tall, "PNG")
    assert http.post("/chat", data=fields, files={"image": ("tall.png", tall.getvalue(), "image/png")}).status_code == 413
    assert http.get("/history?state=true").json()["events"] == []
    assistant.slm_model.generate.assert_not_called()
    ha_post.assert_not_called()


@pytest.mark.parametrize("text,service,data", [
    ("turn on lights", "turn_on", {}),
    ("turn off lights", "turn_off", {}),
    ("toggle lights", "toggle", {}),
    ("set lights to 50 percent", "turn_on", {"brightness": 127}),
])
def test_typed_fast_path_targets_pinned_room_without_voice_connection(room_chat, text, service, data):
    http, assistant, post = room_chat
    response = http.post("/chat", json={"text": text, "ha_area": "downstairs_office"})

    assert response.status_code == 200
    assert "Downstairs Office" in response.json()["answer"]
    post.assert_called_once_with(f"/api/services/light/{service}", json={
        "entity_id": ["light.office", "light.office_pendant"], **data,
    })
    assert assistant._last_turn_stats["route"] == "regex"
    assistant._generate_with_context_recovery.assert_not_called()
    assert current_satellite_ha_area.get() is None
    assert assistant.satellites["dashboard-text"].ha_area is None


def test_hassil_dispatches_through_chat_and_preserves_satellite_room(room_chat, tmp_path):
    http, assistant, post = room_chat
    assistant.configure_hassil(["en"], str(tmp_path / "intents"))
    response = http.post("/chat", json={"text": "turn on lights", "ha_area": "downstairs_office"})
    assert response.status_code == 200
    assert "Downstairs Office" in response.json()["answer"]
    post.assert_called_once_with("/api/services/light/turn_on", json={
        "entity_id": ["light.office", "light.office_pendant"],
    })


def test_hassil_dispatches_area_through_registered_tool(room_chat, tmp_path):
    http, assistant, post = room_chat
    tool_registry.register_tool(ha_devices.hassil_area, name="ha_hassil_area")
    assistant.configure_hassil(["en"], str(tmp_path / "intents"))
    response = http.post("/chat", json={"text": "turn on the lights in the kitchen"})
    assert response.status_code == 200
    post.assert_called_once_with("/api/services/light/turn_on", json={"entity_id": ["light.kitchen"]})


def test_hassil_language_config_hot_reloads(room_chat, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    http, assistant, post = room_chat
    intent_dir = tmp_path / "intents"
    assistant.configure_hassil(["en"], str(intent_dir))
    assistant._tts_backend = "qwen"
    target = intent_dir / "de" / "2025.6.23.yaml"
    target.parent.mkdir()
    shutil.copyfile(Path(__file__).parent / "fixtures/hassil/de/2025.6.23.yaml", target)
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES_MULTI", {"küchenlicht": ["light.kitchen"]})
    monkeypatch.setattr(ha_client, "_ENTITY_ALIASES", {"küchenlicht": "light.kitchen"})

    response = http.put("/config", json={"updates": {"general.intent_languages": ["de"]}})
    assert response.status_code == 200
    assert response.json()["restart_required"] is False
    assert response.json()["applied"][0]["hot_applied"] is True
    result = http.post("/chat", json={"text": "schalte das küchenlicht ein"})
    assert result.status_code == 200
    post.assert_called_once_with("/api/services/light/turn_on", json={"entity_id": "light.kitchen"})


def test_multilingual_time_timer_and_music_dispatch_without_ha_discovery(room_chat, monkeypatch):
    from pathlib import Path

    from utils.hassil_fastpath import HassilFastPath

    http, assistant, post = room_chat
    assistant._hassil_fastpath = HassilFastPath(["de"], str(Path(__file__).parent / "fixtures/hassil"))
    monkeypatch.setattr(ha_client, "_loaded", False)
    monkeypatch.setattr(ha_client, "HA_TOKEN", "")
    time_tool = Mock(return_value="The time")
    timer_tool = Mock(return_value="Timer started")
    play_tool = Mock(return_value="Playing")
    tool_registry.register_tool(time_tool, name="get_current_time")
    tool_registry.register_tool(timer_tool, name="start_countdown")
    tool_registry.register_tool(play_tool, name="play_song")
    for text in ("um wie viel uhr ist es", "um wie viel uhr ist das", "timer für fünf minuten", "spiele jazz"):
        assert http.post("/chat", json={"text": text}).status_code == 200
    assert time_tool.call_count == 2
    time_tool.assert_called_with()
    timer_tool.assert_called_once_with("300 seconds")
    play_tool.assert_called_once_with("jazz")
    post.assert_not_called()


def test_original_three_turn_conversation_stays_on_fast_path(room_chat):
    http, assistant, post = room_chat
    for text in (
        "turn off lights", "turn off downstairs office lights", "turn them back on",
    ):
        response = http.post("/chat", json={"text": text, "ha_area": "downstairs_office"})
        assert response.status_code == 200
        assert assistant._last_turn_stats["route"] == "regex"
    assert [call.args[0] for call in post.call_args_list] == [
        "/api/services/light/turn_off", "/api/services/light/turn_off", "/api/services/light/turn_on",
    ]
    assert [call.kwargs["json"]["entity_id"] for call in post.call_args_list] == [
        ["light.office", "light.office_pendant"], "light.office", "light.office",
    ]
    assistant._generate_with_context_recovery.assert_not_called()


def test_bare_light_follow_up_reuses_the_pinned_room(room_chat):
    http, assistant, post = room_chat
    for text in ("turn off lights", "turn them back on"):
        response = http.post("/chat", json={"text": text, "ha_area": "downstairs_office"})
        assert response.status_code == 200
        assert assistant._last_turn_stats["route"] == "regex"
    assert post.call_count == 2
    assert all(call.kwargs["json"]["entity_id"] == ["light.office", "light.office_pendant"]
               for call in post.call_args_list)


def test_voice_fast_path_still_uses_satellite_room(room_chat):
    _http, assistant, post = room_chat
    assistant.satellites["office-voice"] = SatelliteSession(
        id="office-voice", chunk_q=None, ha_area="downstairs_office",
    )
    assert "Downstairs Office" in assistant._handle_wakeword(
        "turn off lights", source="voice", satellite_id="office-voice",
    )
    post.assert_called_once_with("/api/services/light/turn_off", json={
        "entity_id": ["light.office", "light.office_pendant"],
    })
    assistant._generate_with_context_recovery.assert_not_called()
    assert current_satellite_ha_area.get() is None


@pytest.mark.parametrize("text", ["turn off the light", "turn off light"])
def test_voice_hassil_singular_light_targets_satellite_room(room_chat, tmp_path, text):
    _http, assistant, post = room_chat
    assistant.configure_hassil(["en"], str(tmp_path / "intents"))
    assistant.llm_enabled = True
    assistant.satellites["office-voice"] = SatelliteSession(
        id="office-voice", chunk_q=None, ha_area="downstairs_office",
    )
    assistant._handle_wakeword(text, source="voice", satellite_id="office-voice")
    post.assert_called_once_with("/api/services/light/turn_off", json={
        "entity_id": ["light.office", "light.office_pendant"],
    })
    assistant._generate_with_context_recovery.assert_not_called()


@pytest.mark.parametrize("text", ["turn off light", "turn off the lights"])
def test_native_handshake_location_drives_voice_room_fastpath(room_chat, tmp_path, monkeypatch, text):
    http, assistant, post = room_chat
    monkeypatch.setitem(ha_client._ENTITY_ALIASES, "light", "light.entry_light")
    monkeypatch.setitem(ha_client._ENTITY_ALIASES_MULTI, "light", ["light.entry_light"])
    assistant.configure_hassil(["en"], str(tmp_path / "intents"))
    assistant.llm_enabled = True
    with http.websocket_connect("/ws/satellite-v2") as ws:
        ws.send_json({
            "type": "satellite.hello", "protocol": {"name": "satellite-v2", "major": 2, "minor": 4},
            "device": {"id": "office-01", "name": "Downstairs Office"}, "capabilities": {},
        })
        session_id = ws.receive_json()["session_id"]
        assert assistant.satellites[session_id].ha_area == "Downstairs Office"
        assistant._handle_wakeword(text, source="voice", satellite_id=session_id)
        post.assert_called_once_with("/api/services/light/turn_off", json={
            "entity_id": ["light.office", "light.office_pendant"],
        })
        assistant._generate_with_context_recovery.assert_not_called()


def test_native_handshake_location_reaches_model_and_bare_light_tool(room_chat, tmp_path):
    http, assistant, post = room_chat
    assistant.configure_hassil(["en"], str(tmp_path / "intents"))
    assistant.llm_enabled = True
    assistant.replan_stall_cache = []
    assistant._generate_with_context_recovery = Mock(return_value=json.dumps({
        "actions": [{"intent": "turn_off", "args": ["light"]}],
    }))
    with http.websocket_connect("/ws/satellite-v2") as ws:
        ws.send_json({
            "type": "satellite.hello", "protocol": {"name": "satellite-v2", "major": 2, "minor": 4},
            "device": {"id": "office-01", "name": "Downstairs Office"}, "capabilities": {},
        })
        session_id = ws.receive_json()["session_id"]
        assistant._handle_wakeword("please switch the light off now", source="voice", satellite_id=session_id)
        prompt = assistant._generate_with_context_recovery.call_args.kwargs["system_prompt"]
        assert "Downstairs Office" in prompt
        post.assert_called_once_with("/api/services/light/turn_off", json={
            "entity_id": ["light.office", "light.office_pendant"],
        })


@pytest.mark.parametrize("language,text", [
    ("de", "schalte das licht aus"), ("fr", "éteins la lumière"),
])
def test_native_handshake_location_works_for_multilingual_intents(room_chat, language, text):
    from pathlib import Path

    from utils.hassil_fastpath import HassilFastPath

    http, assistant, post = room_chat
    assistant._hassil_fastpath = HassilFastPath([language], str(Path(__file__).parent / "fixtures/hassil"))
    with http.websocket_connect("/ws/satellite-v2") as ws:
        ws.send_json({
            "type": "satellite.hello", "protocol": {"name": "satellite-v2", "major": 2, "minor": 4},
            "device": {"id": "office-01", "name": "Downstairs Office"}, "capabilities": {},
        })
        session_id = ws.receive_json()["session_id"]
        assistant._handle_wakeword(text, source="voice", satellite_id=session_id)
        post.assert_called_once_with("/api/services/light/turn_off", json={
            "entity_id": ["light.office", "light.office_pendant"],
        })
        assistant._generate_with_context_recovery.assert_not_called()


def test_invalid_native_location_does_not_fall_through_to_entry_light(room_chat, tmp_path):
    http, assistant, post = room_chat
    assistant.configure_hassil(["en"], str(tmp_path / "intents"))
    with http.websocket_connect("/ws/satellite-v2") as ws:
        ws.send_json({
            "type": "satellite.hello", "protocol": {"name": "satellite-v2", "major": 2, "minor": 4},
            "device": {"id": "office-01", "name": "Office"}, "capabilities": {},
        })
        session_id = ws.receive_json()["session_id"]
        assistant._handle_wakeword("turn off light", source="voice", satellite_id=session_id)
        post.assert_not_called()


def test_room_default_keeps_denylist_enforcement(room_chat, monkeypatch):
    http, _assistant, post = room_chat
    monkeypatch.setattr(ha_client, "_DENIED_ENTITIES", frozenset({"light.office_pendant"}))
    response = http.post("/chat", json={"text": "turn off lights", "ha_area": "downstairs_office"})
    assert response.status_code == 200
    post.assert_called_once_with("/api/services/light/turn_off", json={"entity_id": ["light.office"]})


def test_room_is_request_scoped_and_does_not_leak_to_roomless_callers(room_chat):
    http, _assistant, post = room_chat
    for area, target in (("downstairs_office", ["light.office", "light.office_pendant"]),
                         ("kitchen", ["light.kitchen"]), (None, "light.entry_light")):
        response = http.post("/chat", json={"text": "turn off lights", "ha_area": area})
        assert response.status_code == 200
        assert post.call_args.kwargs["json"]["entity_id"] == target


def test_explicit_target_still_overrides_pinned_room(room_chat):
    http, _assistant, post = room_chat
    http.post("/chat", json={"text": "turn off kitchen light", "ha_area": "downstairs_office"})
    assert post.call_args.kwargs["json"]["entity_id"] == "light.kitchen"


def test_invalid_room_is_rejected_without_dispatch(room_chat):
    http, assistant, post = room_chat
    response = http.post("/chat", json={"text": "turn off lights", "ha_area": "unknown"})
    assert response.status_code == 400
    assert "no command was sent" in response.json()["detail"]
    post.assert_not_called()
    assert assistant._history == []


@pytest.mark.parametrize("raw", [None, "[]", "not json", "{}", '[null]'])
def test_failed_room_lookup_never_fuzzy_matches_entry_light(room_chat, monkeypatch, raw):
    http, assistant, post = room_chat
    monkeypatch.setattr(ha_client, "_render_template", Mock(return_value=raw))
    response = http.post("/chat", json={"text": "turn off lights", "ha_area": "downstairs_office"})
    assert "No command was sent" in response.json()["answer"]
    post.assert_not_called()
    assistant._generate_with_context_recovery.assert_not_called()


def test_typed_llm_prompt_receives_the_same_room_as_fast_path(room_chat, monkeypatch):
    http, assistant, post = room_chat
    assistant.llm_enabled = True
    assistant.replan_stall_cache = []
    assistant.grammar = None
    assistant._generate_with_context_recovery = Mock(return_value='{"reply":"Which device?"}')
    prompt_builder = Mock(return_value="system prompt")
    monkeypatch.setattr("core.agent_loop.get_agent_system_prompt", prompt_builder)

    response = http.post("/chat", json={"text": "what is in this room?", "ha_area": "downstairs_office"})
    assert response.status_code == 200
    assert prompt_builder.call_args.kwargs["satellite_area"] == "downstairs_office"
    assert prompt_builder.call_args.kwargs["vault_context"] == assistant._vault_current_file
    post.assert_not_called()
    assert current_satellite_ha_area.get() is None
