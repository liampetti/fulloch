"""Schema-validated config-store reads and writes."""

import hashlib
import re
from pathlib import Path

import pytest

from server import config_store as cs  # noqa: E402
from server.config_schema import (  # noqa: E402
    SCHEMA,
    WAKEWORD_PRESETS,
    field_for,
    wakeword_presets_as_dicts,
)


def _write(tmp_path, text):
    p = tmp_path / "config.yml"
    p.write_text(text)
    return str(p)


def test_every_field_has_unique_path_and_valid_group():
    from server.config_schema import GROUPS

    paths = [f.path for f in SCHEMA]
    assert len(paths) == len(set(paths)), "duplicate field paths"
    for f in SCHEMA:
        assert f.group in GROUPS
        if f.type == "enum":
            assert f.choices, f.path


def test_update_writes_clean_comment_free_config(tmp_path):
    # Writes drop comments so the active values are easy to read (docs live in
    # config.example.yml). Values are preserved; comments are not.
    path = _write(tmp_path, "general:\n  wakeword: hey atticus  # the phrase\n")
    cs.update_config({"general.wakeword": "computer"}, path)
    text = Path(path).read_text()
    assert "computer" in text
    assert "#" not in text, "comments must be stripped on write"


@pytest.mark.parametrize("field", ["proactive.min_relevance", "proactive.min_confidence"])
def test_recall_and_card_thresholds_must_be_positive_finite_scores(field):
    for invalid in (True, "nan", "inf", 0, -0.1, 1.1):
        with pytest.raises(cs.ConfigValidationError):
            cs.validate_updates({field: invalid})
    assert cs.validate_updates({field: "0.7"})[0][1] == 0.7


@pytest.mark.parametrize("key,invalid", [
    ("max_runs_per_day", 0), ("max_runs_per_day", 13), ("investigate_min_hours", 73),
    ("announce_max", -1), ("announce_max", 5), ("announce_max", 1.5), ("announce_max", True),
    ("quiet_hours", "23:60-07:00"), ("announce_window", "12:00-24:01"), ("quiet_hours", "night"),
])
def test_proactive_schedule_validation_is_atomic(tmp_path, key, invalid):
    path = _write(tmp_path, "proactive:\n  min_relevance: 0.74\n")
    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"proactive.enabled": True, f"proactive.{key}": invalid}, path)
    assert cs.read_config(path)["proactive"] == {"min_relevance": 0.74}


def test_proactive_settings_round_trip_preserves_hidden_options(tmp_path):
    path = _write(tmp_path, "proactive:\n  max_cards: 85\n  min_confidence: 0.92\n")
    cs.update_config({"proactive.allow_web": True, "proactive.announce_max": "0",
                      "proactive.quiet_hours": "23:00-07:00", "proactive.announce_window": "08:00-24:00"}, path)
    assert cs.read_config(path)["proactive"] == {
        "max_cards": 85, "min_confidence": 0.92, "allow_web": True, "announce_max": 0,
        "quiet_hours": "23:00-07:00", "announce_window": "08:00-24:00",
    }


def test_announce_enabled_round_trips_and_rejects_non_booleans(tmp_path):
    path = _write(tmp_path, "proactive:\n  announce_max: 2\n")
    cs.update_config({"proactive.announce_enabled": False}, path)
    assert cs.read_config(path)["proactive"] == {"announce_max": 2, "announce_enabled": False}
    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"proactive.announce_enabled": "maybe"}, path)


def test_update_coerces_types(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config(
        {
            "general.use_vad": "false",
            "general.vad_threshold": "0.7",
            "general.vad_min_speech_ms": "400",
            "general.persistent_logging_enabled": "true",
            "general.telemetry_enabled": "true",
        },
        path,
    )
    cfg = cs.read_config(path)
    assert cfg["general"]["use_vad"] is False
    assert cfg["general"]["vad_threshold"] == 0.7
    assert cfg["general"]["vad_min_speech_ms"] == 400
    assert cfg["general"]["persistent_logging_enabled"] is True
    assert cfg["general"]["telemetry_enabled"] is True


def test_persistent_logging_defaults_to_disabled():
    field = field_for("general.persistent_logging_enabled")
    assert field is not None
    assert field.default is False


def test_example_and_schema_default_to_auto_asr_with_editable_intent_languages():
    example = Path(__file__).resolve().parents[1] / "data/config.example.yml"
    config = cs.read_config(str(example))
    assert config["general"]["asr_language"] is None
    assert config["general"]["intent_languages"] == ["en"]
    assert field_for("general.asr_language").default is None
    assert field_for("general.asr_language").apply != "hot"


def test_asr_language_override_and_intent_languages_are_independent(tmp_path):
    path = _write(tmp_path, 'general:\n  asr_language: "English"\n')
    cs.update_config({"general.intent_languages": ["en", "fr", "de"]}, path)
    assert cs.read_config(path)["general"] == {"asr_language": "English", "intent_languages": ["en", "fr", "de"]}
    cs.update_config({"general.asr_language": "French"}, path)
    assert cs.read_config(path)["general"]["asr_language"] == "French"
    cs.update_config({"general.asr_language": ""}, path)
    assert "asr_language" not in cs.read_config(path)["general"]
    assert cs.read_config(path)["general"]["intent_languages"] == ["en", "fr", "de"]


def test_tts_model_language_is_restart_setting(tmp_path):
    from server.config_schema import field_for

    path = _write(tmp_path, 'general:\n  wakeword: "hey atticus"\n')
    spec = field_for("general.tts_language")
    assert spec.default == "english" and spec.apply == "restart"
    cs.update_config({"general.tts_language": "french"}, path)
    assert cs.read_config(path)["general"]["tts_language"] == "french"
    assert "french" in cs.settings_view(path)["tts_model_languages"]["pocket-tts-onnx"]
    languages = cs.settings_view(path)["tts_model_languages"]
    assert {"dutch", "chinese", "hindi", "egyptian", "wolof"} <= set(languages["pocket-tts-pytorch"])
    assert "wolof" not in languages["pocket-tts-onnx"]
    cs.update_config({"general.tts_language": "wolof"}, path)
    assert cs.read_config(path)["general"]["tts_language"] == "wolof"


def test_thinking_settings_expose_only_valid_slot_choices(tmp_path):
    enabled = field_for("thinking.enabled")
    slots = field_for("thinking.server_slots")
    assert enabled is None
    assert slots is not None and slots.default == 1 and slots.choices == (1, 2)

    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config({"thinking.server_slots": "2"}, path)
    assert cs.read_config(path)["thinking"] == {"server_slots": 2}

    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"thinking.server_slots": 3}, path)


def test_update_coerces_voice_satellite_limit(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config({"general.max_voice_satellites": "3"}, path)
    assert cs.read_config(path)["general"]["max_voice_satellites"] == 3


def test_satellite_uplink_channels_is_a_constrained_integer_enum(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config({"satellite.uplink_channels": "2"}, path)
    assert cs.read_config(path)["satellite"]["uplink_channels"] == 2
    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"satellite.uplink_channels": 3}, path)


def test_satellite_audio_defaults_preserve_mono_best_channel_fallback():
    uplink_channels = field_for("satellite.uplink_channels")
    processing = field_for("satellite.dual_mic_processing")
    assert uplink_channels is not None and uplink_channels.default == 1
    assert processing is not None and processing.default == "best_channel"


def test_unknown_key_raises_before_writing(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    with pytest.raises(cs.ConfigValidationError) as ei:
        cs.update_config({"general.bogus": "x", "general.wakeword": "ok"}, path)
    assert "general.bogus" in ei.value.errors
    # Nothing applied — the valid key in the same batch wasn't written.
    assert cs.read_config(path)["general"]["wakeword"] == "hi"


def test_enum_validation(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"general.barge_in": "maybe"}, path)
    cs.update_config({"general.barge_in": "off"}, path)
    assert cs.read_config(path)["general"]["barge_in"] == "off"


def test_empty_value_unsets_key(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n  voice_clone: atticus\n")
    cs.update_config({"general.voice_clone": ""}, path)
    assert "voice_clone" not in cs.read_config(path)["general"]


def test_list_coercion_from_csv(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config({"general.asr_context_terms": "phoebe bridgers, downstairs office"}, path)
    terms = cs.read_config(path)["general"]["asr_context_terms"]
    assert terms == ["phoebe bridgers", "downstairs office"]


def test_intent_languages_default_and_round_trip(tmp_path):
    field = field_for("general.intent_languages")
    assert field is not None and field.default == ["en"]
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config({"general.intent_languages": ["en", "fr", "de"]}, path)
    assert cs.read_config(path)["general"]["intent_languages"] == ["en", "fr", "de"]
    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"general.intent_languages": ["../fr"]}, path)
    assert cs.read_config(path)["general"]["intent_languages"] == ["en", "fr", "de"]


def test_intent_languages_schema_download_and_hot_reload_round_trip(tmp_path, monkeypatch):
    import shutil
    from unittest.mock import MagicMock, patch

    from fastapi.testclient import TestClient

    from core.assistant import Assistant
    from server import downloader
    from server.dashboard import create_app
    from server.lifecycle import READY, AppContext, Lifecycle
    from tools import ha_client

    config = tmp_path / "config.yml"
    config.write_text("general:\n  wakeword: hi\n")
    intent_dir = tmp_path / "intents"
    monkeypatch.setattr(ha_client, "_loaded", True)
    with patch("core.assistant.AudioCapture", return_value=MagicMock()):
        assistant = Assistant(wakeword="hi")
    assistant._tts_backend = "qwen"
    assistant.configure_hassil(["en"], str(intent_dir))
    context = AppContext(lifecycle=Lifecycle(phase=READY), config_path=str(config), assistant=assistant)
    client = TestClient(create_app(context=context))
    field = next(f for f in client.get("/setup/schema").json()["fields"] if f["path"] == "general.intent_languages")
    assert field["default"] == ["en"] and field["value"] is None
    calls = []

    def prepare(languages, directory):
        calls.append((list(languages), directory, list(cs.read_config(str(config))["general"].get("intent_languages", ["en"]))))
        if "fr" in languages:
            target = Path(directory) / "fr" / "2025.6.23.yaml"
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(Path(__file__).parent / "fixtures/hassil/fr/2025.6.23.yaml", target)

    monkeypatch.setattr(downloader, "ensure_hassil_intents", prepare)
    response = client.put("/config", json={"updates": {"general.intent_languages": ["en", "fr"]}})
    assert response.status_code == 200 and response.json()["restart_required"] is False
    assert calls[0] == (["en", "fr"], str(intent_dir), ["en"])
    assert cs.read_config(str(config))["general"]["intent_languages"] == ["en", "fr"]
    assert [language for language, _ in assistant._hassil_fastpath.tables] == ["en", "fr"]
    saved_field = next(f for f in client.get("/setup/schema").json()["fields"] if f["path"] == "general.intent_languages")
    assert saved_field["value"] == ["en", "fr"]

    before = config.read_text()
    old_matcher = assistant._hassil_fastpath
    def fail_download(*args):
        raise OSError("offline")

    monkeypatch.setattr(downloader, "ensure_hassil_intents", fail_download)
    response = client.put("/config", json={"updates": {"general.intent_languages": ["en", "fr", "de"]}})
    assert response.status_code == 503
    assert config.read_text() == before
    assert assistant._hassil_fastpath is old_matcher
def test_intent_language_names():
    from utils.locale import intent_languages

    languages = intent_languages()
    assert languages["en"] == "English"
    assert languages["de"] == "Deutsch (German)"
    assert languages["fr"] == "Français (French)"


def test_dict_coercion_accepts_json_and_rejects_non_objects(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.update_config({"obsidian.path_translation": '{"/host": "/vault"}'}, path)
    assert cs.read_config(path)["obsidian"]["path_translation"] == {"/host": "/vault"}
    with pytest.raises(cs.ConfigValidationError):
        cs.update_config({"obsidian.path_translation": "not json"}, path)


def test_write_models_block(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    cs.write_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "none"},
        },
        path,
    )
    cfg = cs.read_config(path)
    assert cfg["models"]["asr"]["backend"] == "moonshine"
    assert cfg["models"]["llm"]["backend"] == "none"


def test_write_models_validates_public_llm_modes(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")

    with pytest.raises(ValueError, match="custom local model"):
        cs.write_models({"llm": {"backend": "local", "local_model": "custom", "model": "model.bin"}}, path)
    with pytest.raises(ValueError, match="external LLM needs a base_url"):
        cs.write_models({"llm": {"backend": "external"}}, path)

    cs.write_models({"llm": {"backend": "local", "local_model": "qwen"}}, path)
    assert cs.read_config(path)["models"]["llm"]["local_model"] == "qwen"

    cs.write_models({"llm": {"backend": "local", "local_model": "ornith"}}, path)
    assert cs.read_config(path)["models"]["llm"]["local_model"] == "ornith"

    cs.write_models({"llm": {"backend": "local", "local_model": "qwen27b"}}, path)
    assert cs.read_config(path)["models"]["llm"]["local_model"] == "qwen27b"

    cs.write_models({"llm": {"backend": "laya"}}, path)
    assert cs.read_config(path)["models"]["llm"]["backend"] == "laya"


def test_write_models_validates_generation_timeout(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")

    with pytest.raises(ValueError, match="generation_timeout"):
        cs.write_models(
            {"llm": {"backend": "local", "local_model": "qwen", "generation_timeout": 0}}, path
        )

    cs.write_models(
        {"llm": {"backend": "local", "local_model": "qwen", "generation_timeout": 120}}, path
    )
    assert cs.read_config(path)["models"]["llm"]["generation_timeout"] == 120


def test_write_models_preserves_and_validates_prompt_cache(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    for size in (0, 2048):
        cs.write_models({"llm": {"backend": "local", "prompt_cache_mib": size}}, path)
        assert cs.read_config(path)["models"]["llm"]["prompt_cache_mib"] == size
    with pytest.raises(ValueError, match="prompt_cache_mib"):
        cs.write_models({"llm": {"backend": "local", "prompt_cache_mib": -1}}, path)
    assert cs.read_config(path)["models"]["llm"]["prompt_cache_mib"] == 2048


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_write_models_rejects_invalid_laya_confidence_threshold(tmp_path, threshold):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")

    with pytest.raises(ValueError, match="confidence_threshold"):
        cs.write_models({"llm": {"backend": "laya", "confidence_threshold": threshold}}, path)


def test_write_models_validates_and_preserves_openwakeword_config(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hey atticus\n")
    models = {
        "llm": {"backend": "none"},
        "wakeword": {
            "backend": "openwakeword",
            "model": "data/models/wakeword/hey_atticus.onnx",
            "threshold": 0.5,
            "smoothing_frames": 3,
            "cooldown_ms": 1500,
        },
    }
    cs.write_models(models, path)
    assert cs.read_config(path)["models"]["wakeword"]["backend"] == "openwakeword"

    models["wakeword"]["threshold"] = 2
    with pytest.raises(ValueError, match="threshold"):
        cs.write_models(models, path)


def test_atticus_default_matches_seed_and_bundled_model():
    root = Path(__file__).resolve().parents[1]
    config = cs.read_config(str(root / "data/config.example.yml"))
    assert [p.wakeword for p in WAKEWORD_PRESETS] == ["atticus", "alexa", "hey jarvis"]
    preset, = [p for p in wakeword_presets_as_dicts() if p["recommended"]]
    assert preset["wakeword"] == config["general"]["wakeword"] == field_for("general.wakeword").default == "atticus"
    assert preset["pattern"] == config["general"]["wakeword_pattern"]
    pattern = re.compile(preset["pattern"], re.IGNORECASE)
    assert pattern.fullmatch("Atticus")
    assert pattern.match("Atticus turn on the lights")
    assert not pattern.search("atticuses")
    assert config["models"]["wakeword"] == {
        "backend": "openwakeword",
        **{key: preset[key] for key in ("model", "threshold", "smoothing_frames", "cooldown_ms")},
    }
    assert hashlib.sha256((root / preset["model"]).read_bytes()).hexdigest() == (
        "56bc0b316c2680beac253f99d76c169686834c3e2d8ea5caff4096f48f3ee78c"
    )


def test_set_llm_model_name_preserves_rest_of_block(tmp_path):
    path = _write(
        tmp_path,
        "models:\n  llm:\n    backend: openai\n    base_url: http://x/v1\n    model: old\n",
    )
    cs.set_llm_model_name("new-model", path)
    cfg = cs.read_config(path)
    assert cfg["models"]["llm"]["model"] == "new-model"
    assert cfg["models"]["llm"]["backend"] == "openai"  # untouched
    assert cfg["models"]["llm"]["base_url"] == "http://x/v1"  # untouched


def test_set_llm_model_name_raises_without_llm_block(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")
    with pytest.raises(KeyError):
        cs.set_llm_model_name("m", path)


def test_settings_view_merges_values(tmp_path):
    path = _write(tmp_path, "general:\n  wakeword: hey atticus\n")
    view = cs.settings_view(path)
    by_path = {f["path"]: f for f in view["fields"]}
    assert by_path["general.wakeword"]["value"] == "hey atticus"
    assert by_path["general.wakeword"]["set"] is True
    # an unset key reports its default + set=False
    assert by_path["search.searxng_url"]["set"] is False
    assert view["wakeword_presets"] and view["tier_presets"]
    asr = {x["backend"]: x for x in view["backends"]["asr"]}
    assert asr["qwen"]["display_name"] == "Qwen3 1.7B PyTorch (default GPU)"
    # An absent models block uses the Qwen stack regardless of dropdown order.
    assert view["default_backends"] == {"asr": "qwen", "tts": "qwen", "llm": "llama"}


def test_legacy_learn_opt_in_is_migrated_on_save(tmp_path):
    legacy = "experimental:\n  learn_enabled: true\n"
    path = _write(tmp_path, legacy)
    by_path = {f["path"]: f for f in cs.settings_view(path)["fields"]}
    learn = by_path["language_learning.enabled"]
    assert (learn["group"], learn["value"], learn["set"]) == ("Language Learning", True, True)
    assert Path(path).read_text() == legacy

    cs.update_config({"experimental.learn_enabled": False}, path)
    assert Path(path).read_text() == "language_learning:\n  enabled: false\n"


def test_settings_view_reads_legacy_higgs_personality(tmp_path):
    path = _write(tmp_path, "general:\n  higgs_personality: wry\n")
    by_path = {f["path"]: f for f in cs.settings_view(path)["fields"]}
    assert by_path["general.personality"]["value"] == "wry"
    assert by_path["general.personality"]["set"] is False



def test_seeds_from_example_when_absent(tmp_path):
    example = tmp_path / "config.example.yml"
    example.write_text("general:\n  wakeword: hey atticus  # seeded\n")
    target = str(tmp_path / "config.yml")
    cs.update_config({"general.voice_clone": "atticus"}, target)
    text = Path(target).read_text()
    # The example's *values* seed the new config, but its comments are stripped.
    assert "hey atticus" in text and "atticus" in text
    assert "#" not in text


def test_field_for_lookup():
    assert field_for("general.wakeword").type == "str"
    assert field_for("nope.nope") is None


def test_settings_view_marks_offerable_by_variant(tmp_path, monkeypatch):
    path = _write(tmp_path, "general:\n  wakeword: hi\n")

    monkeypatch.delenv("FULLOCH_VARIANT", raising=False)
    gpu = cs.settings_view(path)
    assert gpu["variant"] == "gpu"
    assert {t["id"]: t["offerable"] for t in gpu["tier_presets"]} == {
        "max": True,
        "pro": True,
        "premium": True,
        "economy": True,
        "lite": True,
    }

    monkeypatch.setenv("FULLOCH_VARIANT", "cpu")
    cpu = cs.settings_view(path)
    assert cpu["variant"] == "cpu"
    tiers = {t["id"]: t["offerable"] for t in cpu["tier_presets"]}
    # GPU tiers need GPU-only backends; only Lite (all-CPU) runs on the CPU image.
    assert tiers == {"max": False, "pro": False, "premium": False, "economy": False, "lite": True}
    llm = {x["backend"]: x["offerable"] for x in cpu["backends"]["llm"]}
    assert llm["none"] is True and llm["openai"] is True and llm["llama"] is False
    asr = {x["backend"]: x["offerable"] for x in cpu["backends"]["asr"]}
    assert asr["moonshine"] is True and asr["qwen"] is False


def test_model_save_rejects_gpu_backend_on_cpu_image(tmp_path, monkeypatch):
    monkeypatch.setenv("FULLOCH_VARIANT", "cpu")
    path = _write(tmp_path, "general:\n  wakeword: hey atticus\n")
    with pytest.raises(ValueError, match="not available"):
        cs.write_models({"llm": {"backend": "local", "local_model": "ornith"}}, path)
    assert "models" not in cs.read_config(path)


def test_backend_metadata_exposes_wakeword_and_voice_capabilities(tmp_path):
    view = cs.settings_view(_write(tmp_path, "general: {}\n"))
    asr = {b["backend"]: b for b in view["backends"]["asr"]}
    tts = {b["backend"]: b for b in view["backends"]["tts"]}
    assert asr["moonshine"]["verify_asr_wakeword"] is False
    assert asr["moonshine-tiny"]["verify_asr_wakeword"] is False
    assert asr["qwen"]["verify_asr_wakeword"] is True
    assert tts["pocket-tts-onnx"]["voice_cloning"] is True
    assert tts["kokoro-onnx"]["voice_cloning"] is False
    assert tts["pocket-tts-pytorch"]["gated_repo"] is None
    assert tts["pocket-tts-onnx"]["gated_repo"] is None
