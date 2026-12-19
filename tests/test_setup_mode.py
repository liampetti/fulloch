"""First-run setup detection, lifecycle, and dashboard setup mode.

An empty `data/models` (or missing config) must boot into setup mode: the
dashboard serves a setup page, reports NEEDS_SETUP on `/status`, and every
assistant-backed route returns 503 — without crashing on absent models.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.setup import detect_setup_state  # noqa: E402
from server import lifecycle as lc  # noqa: E402
from server.dashboard import create_app  # noqa: E402
from server.lifecycle import Lifecycle  # noqa: E402

# --- detect_setup_state -----------------------------------------------------


def _mk_hub(models_dir: Path, repo_id: str) -> None:
    root = models_dir / "hub" / f"models--{repo_id.replace('/', '--')}"
    root.mkdir(parents=True)
    (root / ".fulloch_complete").touch()


def test_no_config_is_first_run():
    d = detect_setup_state(None)
    assert d.needs_setup and not d.config_present
    assert d.config_error is None


def test_config_without_general_is_first_run():
    d = detect_setup_state({"search": {}})
    assert d.needs_setup and not d.config_present


def test_missing_required_key_is_config_error():
    d = detect_setup_state({"general": {"voice_clone": "atticus"}})
    assert d.needs_setup and d.config_present
    assert d.config_error and "general.wakeword" in d.config_error


def test_existing_install_with_assets_present(tmp_path):
    models = tmp_path / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "qwen"},
            "tts": {"backend": "qwen"},
            "llm": {"backend": "none"},
        },
    }
    d = detect_setup_state(config, models_dir=str(models))
    assert not d.needs_setup
    assert d.missing_assets == []


def test_freshly_seeded_config_requires_wizard_even_when_default_assets_exist(tmp_path):
    """Deleting config.yml must not make a GPU install silently reuse defaults."""
    models = tmp_path / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    (models / "qwen3.5-9b-mtp").mkdir()
    (models / "qwen3.5-9b-mtp" / "Qwen3.5-9B-UD-Q4_K_XL.gguf").touch()
    (models / "grammars").mkdir()
    (models / "grammars" / "agent.gbnf").touch()

    decision = detect_setup_state(
        {"general": {"wakeword": "hey atticus"}},
        models_dir=str(models),
        freshly_seeded_config=True,
    )

    assert decision.needs_setup
    assert decision.reason == "new config — first run"


def test_cpu_variant_forces_setup_for_gpu_only_backends(tmp_path, monkeypatch):
    """On the CPU image, a config resolving to gpu_only backends (e.g. the qwen
    defaults, even with the GPU assets on disk from a shared ./data) must route
    to the wizard, not try to load qwen_asr and crash."""
    import core.setup as setup

    models = tmp_path / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    # No models: block -> resolves to the qwen GPU defaults.
    config = {"general": {"wakeword": "hey atticus"}}

    monkeypatch.setattr(setup, "variant", lambda: "cpu")
    d = detect_setup_state(
        config,
        models_dir=str(models),
        completion_marker=str(tmp_path / ".setup_complete"),
    )
    assert d.needs_setup and d.config_present
    assert "GPU-only" in d.reason

    # Same config on the GPU image runs (assets present, no grammar needed for
    # the default llama... it does need the grammar, so assert the gpu path is
    # at least not blocked by the variant guard).
    monkeypatch.setattr(setup, "variant", lambda: "gpu")
    d_gpu = detect_setup_state(config, models_dir=str(models))
    assert "GPU-only" not in (d_gpu.reason or "")


def test_cpu_variant_runs_with_cpu_backends(tmp_path, monkeypatch):
    """The CPU image runs normally when the config picks CPU-capable backends."""
    import core.setup as setup

    # Explicit paths under tmp_path so the asset check is hermetic (path-style
    # models resolve to the literal path, not models_dir).
    asr_dir = tmp_path / "asr-onnx"
    asr_dir.mkdir()
    (asr_dir / "model.onnx").write_text("x")
    tts_dir = tmp_path / "tts-onnx"
    tts_dir.mkdir()
    (tts_dir / "model.onnx").write_text("x")
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "qwen-onnx", "model": str(asr_dir)},
            "tts": {"backend": "kokoro-onnx", "model": str(tts_dir)},
            "llm": {"backend": "none"},
        },
    }
    monkeypatch.setattr(setup, "variant", lambda: "cpu")
    d = detect_setup_state(config, models_dir=str(tmp_path / "models"))
    assert not d.needs_setup


def test_reset_marker_forces_setup(tmp_path):
    # An armed reset re-runs the wizard even though config + assets are present.
    models = tmp_path / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "qwen"},
            "tts": {"backend": "qwen"},
            "llm": {"backend": "none"},
        },
    }
    marker = tmp_path / ".setup_pending"

    # No marker -> ready.
    d = detect_setup_state(config, models_dir=str(models), reset_marker=str(marker))
    assert not d.needs_setup

    # Marker present -> wizard, config still seen as present.
    marker.write_text("reset requested\n")
    d = detect_setup_state(config, models_dir=str(models), reset_marker=str(marker))
    assert d.needs_setup and d.config_present
    assert "reset" in d.reason


def test_remote_llm_needs_no_local_asset(tmp_path):
    # A remote OpenAI-compatible LLM has a model *name*, not a local asset —
    # it must not keep the install stuck reporting setup-needed.
    models = tmp_path / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {"llm": {"backend": "openai", "model": "gpt-x", "base_url": "http://x/v1"}},
    }
    d = detect_setup_state(config, models_dir=str(models))
    assert not d.needs_setup
    assert d.missing_assets == []


def test_missing_model_assets_needs_setup(tmp_path, monkeypatch):
    import core.setup as setup

    monkeypatch.setattr(setup, "variant", lambda: "gpu")
    models = tmp_path / "models"
    models.mkdir()
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "qwen-gguf", "model": str(models / "asr.gguf")},
            "tts": {"backend": "qwen-gguf", "model": str(models / "tts")},
            "llm": {"backend": "none"},
        },
    }
    d = detect_setup_state(
        config,
        models_dir=str(models),
        completion_marker=str(tmp_path / ".setup_complete"),
    )
    assert d.needs_setup
    # Both selected Qwen GGUF backend assets are absent.
    joined = " ".join(d.missing_assets)
    assert "asr:qwen-gguf" in joined and "tts:qwen-gguf" in joined
    assert d.auto_download is False
    assert d.reason == "setup incomplete"


@pytest.mark.parametrize("backend", ["cohere", "cohere-nano", "cohere-nano-cpu"])
def test_cohere_setup_requires_only_selected_file(tmp_path, monkeypatch, backend):
    from core.backends import get_spec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FULLOCH_VARIANT", "gpu")
    models = Path("data/models")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    complete = tmp_path / ".setup_complete"
    complete.touch()
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {"asr": {"backend": backend}, "llm": {"backend": "none"}},
    }
    decision = detect_setup_state(config, models_dir=str(models), completion_marker=str(complete))
    assert decision.needs_setup and decision.auto_download
    assert len(decision.missing_assets) == 1
    assert decision.missing_assets[0].startswith(f"asr:{backend}")
    Path(get_spec("asr", backend).default_model).touch()
    assert not detect_setup_state(config, models_dir=str(models), completion_marker=str(complete)).needs_setup


def test_missing_orukeet_snapshot_enters_setup_and_auto_downloads(tmp_path, monkeypatch):
    import core.setup as setup

    monkeypatch.setattr(setup, "variant", lambda: "gpu")
    models = tmp_path / "models"
    models.mkdir()
    complete = tmp_path / ".setup_complete"
    complete.touch()
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "orukeet"},
            "tts": {"backend": "pocket-tts-pytorch"},
            "llm": {"backend": "none"},
        },
    }

    decision = detect_setup_state(config, models_dir=str(models), completion_marker=str(complete))

    assert decision.needs_setup and decision.auto_download
    assert "asr:orukeet" in " ".join(decision.missing_assets)


def test_pocket_pytorch_requires_both_pinned_mirror_and_tokenizer(tmp_path):
    from core.backends import get_spec
    from core.setup import _asset_present

    spec = get_spec("tts", "pocket-tts-pytorch")
    cfg = {"spec": spec, "model": spec.default_model}
    old_cache = tmp_path / "hub/models--kyutai--pocket-tts"
    old_cache.mkdir(parents=True)
    (old_cache / ".fulloch_complete").touch()
    assert not _asset_present(cfg, str(tmp_path))
    for repo, filenames, revision in spec.hf_snapshots:
        for filename in filenames:
            path = tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    assert _asset_present(cfg, str(tmp_path))


def test_only_completed_setup_auto_downloads_missing_assets(tmp_path, monkeypatch):
    import core.setup as setup

    monkeypatch.setattr(setup, "variant", lambda: "gpu")
    models = tmp_path / "models"
    models.mkdir()
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "qwen-gguf", "model": str(models / "asr.gguf")},
            "tts": {"backend": "qwen-gguf", "model": str(models / "tts")},
            "llm": {"backend": "none"},
        },
    }
    complete = tmp_path / ".setup_complete"

    incomplete = detect_setup_state(config, models_dir=str(models), completion_marker=str(complete))
    assert incomplete.needs_setup and not incomplete.auto_download

    complete.touch()
    completed = detect_setup_state(config, models_dir=str(models), completion_marker=str(complete))
    assert completed.needs_setup and completed.auto_download
    assert completed.reason == "missing model assets"


def test_compound_gguf_tts_requires_every_declared_file(tmp_path, monkeypatch):
    import core.setup as setup

    models = tmp_path / "models"
    tts = models / "qwen3-tts-crispasr-gguf"
    tts.mkdir(parents=True)
    # An old Q8 talker + codec must not satisfy the F16 backend selection.
    (tts / "qwen3-tts-12hz-1.7b-base-q8_0.gguf").write_text("old")
    (tts / "qwen3-tts-tokenizer-12hz.gguf").write_text("codec")
    asr = models / "qwen3-asr-1.7b-q4_k.gguf"
    asr.write_text("asr")
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {
            "asr": {"backend": "qwen-gguf", "model": str(asr)},
            "tts": {"backend": "qwen-gguf", "model": str(tts)},
            "llm": {"backend": "none"},
        },
    }
    monkeypatch.setattr(setup, "variant", lambda: "gpu")

    missing = detect_setup_state(config, models_dir=str(models))
    assert missing.needs_setup
    assert any(asset.startswith("tts:qwen-gguf") for asset in missing.missing_assets)

    (tts / "qwen3-tts-12hz-1.7b-base-f16.gguf").write_text("f16")
    assert not detect_setup_state(config, models_dir=str(models)).needs_setup


def test_llama_requires_gguf_and_grammar(tmp_path):
    models = tmp_path / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    gguf = models / "model.gguf"
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {"llm": {"backend": "llama", "model": str(gguf)}},
    }

    # gguf + grammar both missing
    d = detect_setup_state(config, models_dir=str(models))
    assert d.needs_setup
    joined = " ".join(d.missing_assets)
    assert "llm:llama" in joined and "grammar" in joined

    # provide both -> ready
    gguf.write_text("x")
    (models / "grammars").mkdir()
    (models / "grammars" / "agent.gbnf").write_text('root ::= "x"')
    d2 = detect_setup_state(config, models_dir=str(models))
    assert not d2.needs_setup


@pytest.mark.parametrize("bundled", [False, True])
def test_qwen27b_requires_gguf_and_grammar(tmp_path, monkeypatch, bundled):
    models = tmp_path / "models"
    seed = tmp_path / "seed"
    monkeypatch.setenv("FULLOCH_SEED_DIR", str(seed))
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    gguf = models / "Qwen3.8-27B-UD-IQ4_XS.gguf"
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {"llm": {"backend": "local", "local_model": "qwen27b", "model": str(gguf)}},
    }

    d = detect_setup_state(config, models_dir=str(models))
    assert d.needs_setup
    joined = " ".join(d.missing_assets)
    assert "llm:qwen27b" in joined and "grammar" in joined

    gguf.write_text("x")
    grammar = (seed if bundled else models) / "grammars" / "agent.gbnf"
    grammar.parent.mkdir(parents=True)
    grammar.write_text('root ::= "x"')
    assert not detect_setup_state(config, models_dir=str(models)).needs_setup


def test_qwen4_setup_requires_both_shards_and_opt_in_projector(tmp_path, monkeypatch):
    from core.backends import resolve_models
    from server.downloader import plan_assets

    monkeypatch.chdir(tmp_path)
    models = tmp_path / "data" / "models"
    _mk_hub(models, "Qwen/Qwen3-ASR-1.7B")
    _mk_hub(models, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    bundle = models / "Qwen4-35B-A3B-GGUF"
    config = {
        "general": {"wakeword": "hey atticus"},
        "models": {"llm": {"backend": "local", "local_model": "qwen4", "model": str(bundle)}},
    }
    resolved = resolve_models(config["models"])
    first, second = sorted(
        (asset for asset in plan_assets(resolved) if asset.key.startswith("llm:")), key=lambda asset: asset.key,
    )
    assert first.key != second.key
    assert first.filename == resolved["llm"]["opts"]["model_file"]
    assert first.filename.endswith("-00001-of-00002.gguf")
    assert second.filename.endswith("-00002-of-00002.gguf")
    assert first.dest == second.dest == str(bundle)

    first_shard = bundle / first.filename
    first_shard.parent.mkdir(parents=True)
    first_shard.touch()
    assert first.snapshot()["present"] and not second.snapshot()["present"]
    missing = detect_setup_state(config, models_dir=str(models)).missing_assets
    assert any(asset.startswith("llm:qwen4") for asset in missing)
    assert "grammar (agent.gbnf)" in missing

    (bundle / second.filename).touch()
    (models / "grammars").mkdir()
    (models / "grammars" / "agent.gbnf").touch()
    assert not detect_setup_state(config, models_dir=str(models)).needs_setup

    config["models"]["llm"]["vision"] = True
    resolved = resolve_models(config["models"])
    projector, = (asset for asset in plan_assets(resolved) if asset.key == "llm:vision")
    projector_path = Path(projector.dest) / projector.filename
    assert projector_path == Path(resolved["llm"]["opts"]["vision_projector"])
    assert projector.repo == first.repo

    missing = detect_setup_state(config, models_dir=str(models)).missing_assets
    assert missing == [f"llm:vision ({projector_path})"]

    projector_path.parent.mkdir(parents=True)
    projector_path.touch()
    assert not detect_setup_state(config, models_dir=str(models)).needs_setup


# --- Lifecycle --------------------------------------------------------------


def test_lifecycle_transitions_and_snapshot():
    life = Lifecycle(phase=lc.NEEDS_SETUP, detail="first run", missing_assets=["asr"])
    snap = life.snapshot()
    assert snap["phase"] == lc.NEEDS_SETUP
    assert snap["detail"] == "first run"
    assert snap["missing_assets"] == ["asr"]
    assert not life.is_ready()

    life.set(lc.READY)
    assert life.is_ready()
    assert life.snapshot()["phase"] == lc.READY

    assert not life.proceed.is_set()
    life.signal_proceed()
    assert life.proceed.is_set()


# --- Dashboard setup mode (no assistant) ------------------------------------


def _setup_client():
    life = Lifecycle(
        phase=lc.NEEDS_SETUP, detail="first run", missing_assets=["asr:qwen (Qwen/Qwen3-ASR-1.7B)"]
    )
    return TestClient(create_app(None, lifecycle=life)), life


def test_setup_mode_status_reports_phase():
    client, _ = _setup_client()
    r = client.get("/status")
    assert r.status_code == 200
    body = r.json()
    assert body["phase"] == lc.NEEDS_SETUP
    assert body["state"] == "idle"
    assert body["mic_enabled"] is False
    assert body["missing_assets"]


def test_setup_mode_serves_setup_page():
    client, _ = _setup_client()
    for path in ("/", "/setup"):
        r = client.get(path)
        assert r.status_code == 200
        # The wizard subtitle flips to "First-run setup" at runtime in setup.js;
        # here we verify the static page (title + wizard shell) is what we serve.
        assert "<title>Fulloch — Setup</title>" in r.text
        assert 'id="screen"' in r.text


def test_setup_mode_assistant_routes_return_503():
    client, _ = _setup_client()
    assert client.post("/chat", json={"text": "hi"}).status_code == 503
    assert client.post("/mic", json={"enabled": True}).status_code == 503
    assert client.post("/stop").status_code == 503
    assert client.get("/facts").status_code == 503


def test_ready_lifecycle_with_no_assistant_still_503s():
    # Defensive: even if a stray READY phase is reported, a None assistant
    # must not let routes dereference it.
    client = TestClient(create_app(None, lifecycle=Lifecycle(phase=lc.READY)))
    assert client.post("/chat", json={"text": "hi"}).status_code == 503


def test_loading_phase_serves_setup_loading_view_not_dashboard():
    # Assistant is attached (post set_assistant) but still loading models /
    # warming up — the dashboard must NOT be served yet; '/' returns the setup
    # page (which routes itself to the loading screen by phase).
    from unittest.mock import MagicMock

    life = Lifecycle(phase=lc.LOADING, detail="loading models")
    client = TestClient(create_app(MagicMock(), lifecycle=life))
    body = client.get("/").text
    assert "Fulloch — Setup" in body and "Fulloch</title>" not in body


def test_ready_phase_serves_dashboard():
    from unittest.mock import MagicMock

    life = Lifecycle(phase=lc.READY)
    client = TestClient(create_app(MagicMock(), lifecycle=life))
    body = client.get("/").text
    assert "<title>Fulloch</title>" in body  # the dashboard, not the setup page
