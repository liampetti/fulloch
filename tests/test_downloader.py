"""Download manager and preflight checks."""

import os
import threading
import time
from pathlib import Path

import pytest

from core.backends import resolve_models  # noqa: E402
from server import downloader as dl  # noqa: E402
from server import preflight as pf  # noqa: E402


def _wait_done(mgr, timeout=5.0):
    deadline = time.time() + timeout
    while mgr.active and time.time() < deadline:
        time.sleep(0.01)


def test_asset_tqdm_stub_survives_ensure_lock_cycle():
    """Reproduces huggingface_hub's tqdm.contrib.concurrent.ensure_lock sequence
    (used during parallel multi-file snapshot downloads), which does
    `getattr(cls, "_lock", None)`, `set_lock(...)`, then `del cls._lock` when no
    prior lock existed. A stub that only tracks the lock in a closure — instead
    of a real `_lock` class attribute — breaks on that final `del`.
    """
    asset = dl.Asset(key="asr:qwen-onnx", label="x", kind="dir_snapshot", dest="/tmp/x")
    tqdm_class = dl._make_asset_tqdm(asset, threading.Lock())

    old_lock = getattr(tqdm_class, "_lock", None)
    assert old_lock is None
    lock = old_lock or tqdm_class.get_lock()
    tqdm_class.set_lock(lock)
    del tqdm_class._lock  # must not raise AttributeError


def test_asset_tqdm_stub_propagates_iterable_errors():
    """The outer bar wraps a `concurrent.futures.Executor.map()` result
    iterator; a failed per-file download surfaces as an exception when that
    iterator is consumed. A stub whose `__iter__` doesn't actually iterate the
    wrapped iterable (e.g. `return iter([])`) would silently swallow it.
    """
    asset = dl.Asset(key="asr:qwen-onnx", label="x", kind="dir_snapshot", dest="/tmp/x")
    tqdm_class = dl._make_asset_tqdm(asset, threading.Lock())

    def gen():
        yield 1
        raise ValueError("boom")

    seen = []
    with pytest.raises(ValueError):
        for item in tqdm_class(gen(), total=2):
            seen.append(item)
    assert seen == [1]


def test_byte_progress_patches_hf_tqdm_and_restores():
    """`_byte_progress` must patch huggingface_hub's internal per-file tqdm
    class (the only place real byte totals are known — `snapshot_download`'s
    own `tqdm_class=` kwarg only sees file *counts*), accumulate concurrent
    bars' totals/updates onto the asset, and restore the original class after.
    """
    hf_utils_tqdm = pytest.importorskip("huggingface_hub.utils.tqdm")
    original = hf_utils_tqdm.tqdm

    asset = dl.Asset(key="asr:qwen-onnx", label="x", kind="dir_snapshot", dest="/tmp/x")
    lock = threading.Lock()

    with dl._byte_progress(asset, lock):
        assert hf_utils_tqdm.tqdm is not original
        bar1 = hf_utils_tqdm.tqdm(total=1000)
        bar2 = hf_utils_tqdm.tqdm(total=2000)
        bar1.update(500)
        bar2.update(1000)
        assert asset.bytes_total == 3000
        assert asset.bytes_done == 1500

    assert hf_utils_tqdm.tqdm is original


def test_hf_online_replaces_cached_offline_http_session():
    """A failed offline model load must not keep the wizard downloader offline."""
    import huggingface_hub.constants as constants
    from huggingface_hub import configure_http_backend, get_session
    from huggingface_hub.utils._http import OfflineAdapter

    original_env = os.environ.get("HF_HUB_OFFLINE")
    original_flag = constants.HF_HUB_OFFLINE
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        constants.HF_HUB_OFFLINE = True
        configure_http_backend()
        assert isinstance(get_session().get_adapter("https://example.test"), OfflineAdapter)

        with dl._hf_online():
            assert constants.HF_HUB_OFFLINE is False
            assert not isinstance(get_session().get_adapter("https://example.test"), OfflineAdapter)
    finally:
        constants.HF_HUB_OFFLINE = original_flag
        if original_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = original_env
        configure_http_backend()


def test_plan_assets_covers_backends_and_always_required():
    resolved = resolve_models(
        {"asr": {"backend": "qwen"}, "tts": {"backend": "qwen"}, "llm": {"backend": "llama"}}
    )
    assets = dl.plan_assets(resolved, models_dir="/tmp/nope")
    keys = {a.key for a in assets}
    assert "asr:qwen" in keys and "tts:qwen" in keys and "llm:llama" in keys
    assert "bge" in keys and "grammar" in keys
    # GGUF SLM is a single-file download; the rest are snapshots/url.
    llm = next(a for a in assets if a.key == "llm:llama")
    assert llm.kind == "file" and llm.filename.endswith(".gguf")


def test_plan_downloads_ornith_gguf(tmp_path):
    resolved = resolve_models({"llm": {"backend": "local", "local_model": "ornith"}})

    asset = next(
        asset
        for asset in dl.plan_assets(resolved, models_dir=str(tmp_path))
        if asset.key == "llm:ornith"
    )
    assert asset.kind == "file"
    assert asset.repo == "ornith-ai/Ornith-1.5-9B-GGUF"
    assert asset.filename == "Ornith-1.5-9B-Q4_K_M.gguf"
    assert asset.dest == "data/models"


def test_plan_downloads_qwen27b_gguf(tmp_path):
    resolved = resolve_models({"llm": {"backend": "local", "local_model": "qwen27b"}})

    asset = next(
        asset
        for asset in dl.plan_assets(resolved, models_dir=str(tmp_path))
        if asset.key == "llm:qwen27b"
    )
    assert asset.kind == "file"
    assert asset.repo == "unsloth/Qwen3.8-27B-GGUF"
    assert asset.filename == "Qwen3.8-27B-UD-IQ4_XS.gguf"
    assert asset.dest == "data/models"


def test_plan_skips_none_llm():
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "none"},
        }
    )
    keys = {a.key for a in dl.plan_assets(resolved)}
    assert not any(k.startswith("llm:") for k in keys)
    assert "asr:moonshine" in keys and "tts:kokoro-onnx" in keys
    # Kokoro-ONNX is a directory model fetched as a partial dir_snapshot.
    kok = next(a for a in dl.plan_assets(resolved) if a.key == "tts:kokoro-onnx")
    assert kok.kind == "dir_snapshot" and kok.allow


def test_snapshot_without_completion_marker_is_not_present(tmp_path):
    asset = dl.Asset(
        key="asr:qwen", label="x", kind="snapshot", dest=str(tmp_path), repo="Qwen/model"
    )
    (tmp_path / "models--Qwen--model").mkdir()

    assert dl._already_present(asset) is False

    (tmp_path / "models--Qwen--model" / dl.COMPLETE_SENTINEL).touch()
    assert dl._already_present(asset) is True


def test_legacy_complete_hf_snapshot_is_present_without_marker(tmp_path):
    root = tmp_path / "models--Qwen--model"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("abc")
    (root / "snapshots" / "abc").mkdir(parents=True)
    (root / "snapshots" / "abc" / "config.json").write_text("{}")

    asset = dl.Asset(
        key="asr:qwen", label="x", kind="snapshot", dest=str(tmp_path), repo="Qwen/model"
    )
    assert dl._already_present(asset) is True


@pytest.mark.parametrize(("backend", "size"), [("cohere", 2.3), ("cohere-nano", 0.5), ("cohere-nano-cpu", 0.5)])
def test_plan_cohere_single_file(backend, size):
    suffix = "-nano" if "nano" in backend else ""
    resolved = resolve_models({"asr": {"backend": backend}})
    asset, = [a for a in dl.plan_assets(resolved) if a.key.startswith("asr:")]
    assert asset.key == f"asr:{backend}"
    assert asset.kind == "file" and asset.size_gb == size
    assert asset.repo == f"cstr/cohere-transcribe-2.0{suffix}-GGUF"
    assert asset.filename == f"cohere-transcribe-2{suffix}-q8_0.gguf"
    assert Path(asset.dest) / asset.filename == Path(resolved["asr"]["model"])


def test_plan_downloads_compound_crispasr_tts_model_to_one_directory(tmp_path):
    resolved = resolve_models(
        {
            "asr": {"backend": "qwen-gguf"},
            "tts": {"backend": "qwen-gguf"},
            "llm": {"backend": "none"},
        }
    )
    assets = dl.plan_assets(resolved, models_dir=str(tmp_path))
    asr = next(asset for asset in assets if asset.key == "asr:qwen-gguf")
    tts = [asset for asset in assets if asset.key.startswith("tts:qwen-gguf")]
    assert asr.kind == "file" and asr.filename.endswith("q4_k.gguf")
    assert len(tts) == 2
    assert {asset.filename for asset in tts} == {
        "qwen3-tts-12hz-1.7b-base-f16.gguf",
        "qwen3-tts-tokenizer-12hz.gguf",
    }
    assert len({asset.dest for asset in tts}) == 1


def test_plan_downloads_pocket_tts_english_bundle_only():
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "pocket-tts-onnx"},
            "llm": {"backend": "none"},
        }
    )
    pocket = next(a for a in dl.plan_assets(resolved) if a.key == "tts:pocket-tts-onnx")
    assert pocket.kind == "dir_snapshot"
    assert "pocket_tts_onnx.py" in pocket.allow
    assert "onnx/english_2026-04/flow_lm_main_int8.onnx" in pocket.allow
    assert all("flow_lm_main.onnx" not in item for item in pocket.allow)


def test_pocket_french_bundle_download_and_presence(tmp_path):
    import json

    from core.setup import _asset_present

    root = tmp_path / "pocket"
    models = {"tts": {"backend": "pocket-tts-onnx", "model": str(root)}}
    resolved = resolve_models(models, "french")
    asset = next(a for a in dl.plan_assets(resolved) if a.key == "tts:pocket-tts-onnx")
    assert resolved["tts"]["opts"]["language"] == "french_24l"
    assert "onnx/french_24l/flow_lm_main_int8.onnx" in asset.allow
    root.mkdir()
    (root / ".fulloch_complete").touch()
    (root / "pocket_tts_onnx.py").touch()
    bundle = root / "onnx" / "french_24l"
    bundle.mkdir(parents=True)
    (bundle / "bundle.json").write_text(json.dumps({"tokenizer_file": "tokenizer.model", "bos_before_voice_file": "bos_before_voice.npy"}))
    assert not dl._already_present(asset)
    assert not _asset_present(resolved["tts"], str(tmp_path))
    for name in ("tokenizer.model", "bos_before_voice.npy", "mimi_encoder.onnx", "text_conditioner.onnx",
                 "flow_lm_main_int8.onnx", "flow_lm_flow_int8.onnx", "mimi_decoder_int8.onnx"):
        (bundle / name).touch()
    assert dl._already_present(asset)
    assert _asset_present(resolved["tts"], str(tmp_path))
    assert not _asset_present(resolve_models(models, "german")["tts"], str(tmp_path))


def test_plan_downloads_pocket_tts_gguf_file():
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "pocket-tts-gguf"},
            "llm": {"backend": "none"},
        }
    )
    pocket = next(a for a in dl.plan_assets(resolved) if a.key == "tts:pocket-tts-gguf")
    assert pocket.kind == "file"
    assert pocket.filename == "pocket-tts-english-q8_0.gguf"


def test_plan_downloads_pocket_tts_pytorch_weights_into_hub_cache():
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "pocket-tts-pytorch"},
            "llm": {"backend": "none"},
        }
    )
    assets = [a for a in dl.plan_assets(resolved) if a.key.startswith("tts:pocket-tts-pytorch")]

    assert len(assets) == 1
    assert assets[0].repo == "lookbe/pocket-tts-6l"
    assert assets[0].allow == ["english/model.safetensors", "english/tokenizer.model"]
    assert all(asset.kind == "snapshot" for asset in assets)
    assert all(asset.revision for asset in assets)


def test_pocket_pytorch_download_and_presence_follow_language(tmp_path):
    from core.setup import _asset_present

    resolved = resolve_models({"tts": {"backend": "pocket-tts-pytorch"}}, "french")
    asset = next(a for a in dl.plan_assets(resolved, models_dir=str(tmp_path)) if a.key == "tts:pocket-tts-pytorch")
    assert asset.allow == ["french/model.safetensors", "french/tokenizer.model"]
    assert not _asset_present(resolved["tts"], str(tmp_path))
    snapshot = tmp_path / "hub" / "models--lookbe--pocket-tts-6l" / "snapshots" / asset.revision
    for filename in asset.allow:
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert _asset_present(resolved["tts"], str(tmp_path))
    assert not _asset_present(resolve_models({"tts": {"backend": "pocket-tts-pytorch"}}, "german")["tts"], str(tmp_path))


def test_pinned_snapshot_does_not_accept_another_revision_or_missing_files(tmp_path):
    resolved = resolve_models({"tts": {"backend": "pocket-tts-pytorch"}})
    asset = next(a for a in dl.plan_assets(resolved, models_dir=str(tmp_path))
                 if a.repo == "lookbe/pocket-tts-6l")
    root = Path(asset.dest) / f"models--{asset.repo.replace('/', '--')}"
    root.mkdir(parents=True)
    (root / dl.COMPLETE_SENTINEL).touch()
    assert not dl._already_present(asset)
    file = root / "snapshots" / asset.revision / asset.allow[0]
    file.parent.mkdir(parents=True)
    file.touch()
    assert not dl._already_present(asset)
    tokenizer = root / "snapshots" / asset.revision / asset.allow[1]
    tokenizer.touch()
    assert dl._already_present(asset)


def test_custom_pocket_language_uses_local_assets_instead_of_download(tmp_path):
    from core.setup import _asset_present

    paths = {key: str(tmp_path / key) for key in ("config", "weights", "tokenizer")}
    resolved = resolve_models({"tts": {"backend": "pocket-tts-pytorch", "language_models": {"french": paths}}}, "french")
    assert not any(a.key == "tts:pocket-tts-pytorch" for a in dl.plan_assets(resolved))
    assert not _asset_present(resolved["tts"], str(tmp_path))
    for path in paths.values():
        Path(path).touch()
    assert _asset_present(resolved["tts"], str(tmp_path))


def test_invalid_custom_pocket_language_is_rejected():
    import pytest
    with pytest.raises(ValueError, match="language override"):
        resolve_models({"tts": {"backend": "pocket-tts-pytorch", "language_models": {"french": {"weights": "missing"}}}})


def test_plan_downloads_audio8_checkpoint_into_hub_cache():
    resolved = resolve_models(
        {
            "asr": {"backend": "qwen-onnx"},
            "tts": {"backend": "audio8"},
            "llm": {"backend": "none"},
        }
    )

    audio8 = next(asset for asset in dl.plan_assets(resolved) if asset.key == "tts:audio8")

    assert audio8.kind == "snapshot"
    assert audio8.repo == "Edge0/Audio8-TTS-Realistic-Air"
    assert audio8.revision == "23c305cc013fde378edb459f538317043c993a74"


def test_plan_downloads_small_audio8_checkpoint_into_hub_cache():
    resolved = resolve_models({"tts": {"backend": "audio8-small"}})
    audio8 = next(asset for asset in dl.plan_assets(resolved) if asset.key == "tts:audio8-small")

    assert audio8.kind == "snapshot"
    assert audio8.repo == "Edge0/Audio8-TTS-Preview-0.1b"
    assert audio8.revision == "8c837020ab800498834038363dea06757872afda"


def test_plan_downloads_pinned_orukeet_checkpoint_into_hub_cache():
    resolved = resolve_models(
        {
            "asr": {"backend": "orukeet"},
            "tts": {"backend": "pocket-tts-onnx"},
            "llm": {"backend": "none"},
        }
    )

    orukeet = next(asset for asset in dl.plan_assets(resolved) if asset.key == "asr:orukeet")

    assert orukeet.kind == "snapshot"
    assert orukeet.repo == "oruk/orukeet"
    assert orukeet.allow == ["orukeet-v0.1.0.nemo"]
    assert orukeet.revision == "555136b50265a132d4cea0d35560c26fc4f657ab"


def test_plan_downloads_compound_small_crispasr_tts_model(tmp_path):
    resolved = resolve_models(
        {
            "asr": {"backend": "qwen-gguf-small"},
            "tts": {"backend": "qwen-gguf-small"},
            "llm": {"backend": "none"},
        }
    )
    assets = dl.plan_assets(resolved, models_dir=str(tmp_path))
    asr = next(asset for asset in assets if asset.key == "asr:qwen-gguf-small")
    tts = [asset for asset in assets if asset.key.startswith("tts:qwen-gguf-small")]
    assert asr.filename == "qwen3-asr-0.6b-q4_k.gguf"
    assert {asset.filename for asset in tts} == {
        "qwen3-tts-12hz-0.6b-base-q8_0.gguf",
        "qwen3-tts-tokenizer-12hz.gguf",
    }


def test_download_runs_all_and_reports_done(tmp_path):
    calls = []
    mgr = dl.DownloadManager(
        snapshot_fn=lambda repo, dest: calls.append(("snap", repo)),
        file_fn=lambda repo, fn, dest: calls.append(("file", repo, fn)),
        url_fn=lambda url, dest: calls.append(("url", url)),
    )
    resolved = resolve_models({"llm": {"backend": "llama"}})
    assets = dl.plan_assets(resolved, models_dir=str(tmp_path))
    done = {}
    mgr.start(assets, on_complete=lambda ok: done.setdefault("ok", ok))
    _wait_done(mgr)
    snap = mgr.snapshot()
    assert snap["state"] == "done"
    assert snap["completed"] == snap["total"] == len(assets)
    assert done["ok"] is True
    assert calls  # the fakes ran


def test_download_marks_error_and_stops(tmp_path):
    def boom(*a):
        raise RuntimeError("network down")

    mgr = dl.DownloadManager(snapshot_fn=boom, file_fn=boom, url_fn=boom)
    resolved = resolve_models({"asr": {"backend": "qwen"}, "llm": {"backend": "none"}})
    assets = dl.plan_assets(resolved, models_dir=str(tmp_path))
    err = {}
    mgr.start(assets, on_complete=lambda ok: err.setdefault("ok", ok))
    _wait_done(mgr)
    snap = mgr.snapshot()
    assert snap["state"] == "error"
    assert err["ok"] is False
    assert any(a["status"] == "error" for a in snap["assets"])


def test_download_marks_hf_access_denial_as_token_eligible(tmp_path):
    def denied(*_args):
        raise RuntimeError("403 Client Error: Forbidden: access to model is restricted")

    mgr = dl.DownloadManager(snapshot_fn=denied)
    assets = [dl.Asset("tts:test", "test", "snapshot", str(tmp_path), repo="owner/model")]
    mgr.start(assets)
    _wait_done(mgr)

    snap = mgr.snapshot()
    assert snap["needs_hf_token"] is True
    assert snap["assets"][0]["needs_hf_token"] is True


def test_download_does_not_offer_token_for_network_error(tmp_path):
    mgr = dl.DownloadManager(
        snapshot_fn=lambda *_args: (_ for _ in ()).throw(RuntimeError("network down"))
    )
    assets = [dl.Asset("tts:test", "test", "snapshot", str(tmp_path), repo="owner/model")]
    mgr.start(assets)
    _wait_done(mgr)

    assert mgr.snapshot()["needs_hf_token"] is False


def test_already_present_assets_skip(tmp_path):
    # Pre-create the grammar so it's marked done without downloading.
    (tmp_path / "grammars").mkdir()
    (tmp_path / "grammars" / "json.gbnf").write_text("x")
    ran = []
    mgr = dl.DownloadManager(
        snapshot_fn=lambda *a: ran.append("snap"),
        url_fn=lambda *a: ran.append("url"),
        dir_snapshot_fn=lambda *a: ran.append("dir"),
    )
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "none"},
        }
    )
    assets = dl.plan_assets(resolved, models_dir=str(tmp_path))
    mgr.start(assets)
    _wait_done(mgr)
    grammar = next(a for a in mgr.snapshot()["assets"] if a["key"] == "grammar")
    assert grammar["status"] == "done"
    assert "url" not in ran  # grammar was skipped


def test_sentinel_only_dir_is_not_present(tmp_path):
    # A dir_snapshot dest holding only the completion sentinel (no actual model
    # files) simulates a run killed between mkdir+touch and the real transfer —
    # must be treated as missing so it re-downloads, not silently loaded as done.
    asset = dl.Asset(
        key="asr:qwen-onnx-small",
        label="Qwen3-ASR 0.6B",
        kind="dir_snapshot",
        dest=str(tmp_path / "qwen3-asr-0.6b-onnx"),
        repo="Daumee/Qwen3-ASR-0.6B-ONNX-CPU",
    )
    d = Path(asset.dest)
    d.mkdir(parents=True)
    (d / dl.COMPLETE_SENTINEL).touch()
    assert dl._already_present(asset) is False

    (d / "onnx_models").mkdir()
    (d / "onnx_models" / "encoder_conv.onnx").write_text("x")
    assert dl._already_present(asset) is True


def test_snapshot_exposes_domain_and_present(tmp_path):
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "none"},
        }
    )
    assets = dl.plan_assets(resolved, models_dir=str(tmp_path))
    asr = next(a for a in assets if a.key == "asr:moonshine").snapshot()
    assert asr["domain"] == "asr" and asr["present"] is False and "dest" in asr
    # The always-required extras carry no domain.
    bge = next(a for a in assets if a.key == "bge").snapshot()
    assert bge["domain"] is None


def test_custom_gguf_path_is_planned_and_present_in_place(tmp_path):
    # A user-supplied .gguf path should be present-checked (and loaded) in place,
    # not re-downloaded to the default location.
    gguf = tmp_path / "mine" / "custom-model.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_text("weights")
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "kokoro-onnx"},
            "llm": {"backend": "llama", "model": str(gguf)},
        }
    )
    llm = next(
        a for a in dl.plan_assets(resolved, models_dir=str(tmp_path)) if a.key == "llm:llama"
    )
    assert llm.kind == "file" and llm.filename == "custom-model.gguf"
    assert Path(llm.dest) == gguf.parent
    assert llm.snapshot()["present"] is True  # already on disk -> no download


def test_custom_dir_path_honoured_for_snapshot_backend(tmp_path):
    # A custom local folder for a normally-HF-snapshot backend (qwen TTS) must be
    # present-checked at that folder, not fall back to the default repo's hub.
    tts_dir = tmp_path / "my-tts"
    tts_dir.mkdir()
    (tts_dir / "model.bin").write_text("x")  # non-empty -> present
    resolved = resolve_models(
        {
            "asr": {"backend": "moonshine"},
            "tts": {"backend": "qwen", "model": str(tts_dir)},
            "llm": {"backend": "none"},
        }
    )
    tts = next(a for a in dl.plan_assets(resolved, models_dir=str(tmp_path)) if a.key == "tts:qwen")
    assert tts.kind == "dir_snapshot" and Path(tts.dest) == tts_dir
    assert tts.snapshot()["present"] is True


# --- preflight --------------------------------------------------------------


def test_disk_free_is_positive():
    assert pf.disk_free_gb(".") > 0


def test_tier_fit_badges_without_gpu():
    gpu = {"available": False, "name": None, "vram_gb": None}
    fits = pf.tier_fit(gpu, disk_gb=999)
    by_id = {f["id"]: f for f in fits}
    # GPU-needing tiers warn on a CPU-only box; the Lite stack (all-CPU) is ok.
    assert by_id["lite"]["badge"] == "ok"
    assert by_id["max"]["badge"] == "warn"
    assert by_id["pro"]["badge"] == "warn"
    assert by_id["premium"]["badge"] == "warn"
    assert by_id["economy"]["badge"] == "warn"


def test_tier_fit_warns_on_low_disk():
    gpu = {"available": True, "name": "X", "vram_gb": 24}
    fits = pf.tier_fit(gpu, disk_gb=0.1)
    assert all(f["badge"] == "warn" for f in fits if f["download_gb"] > 0.1)


def test_tier_fit_warns_on_low_ram():
    gpu = {"available": False, "name": None, "vram_gb": None}
    # Lite needs ~3.4 GB RAM including Laya; 1 GB available should warn.
    ram = {"total_gb": 4.0, "available_gb": 1.0}
    fits = pf.tier_fit(gpu, disk_gb=999, ram=ram)
    by_id = {f["id"]: f for f in fits}
    assert by_id["lite"]["badge"] == "warn"
    assert "RAM" in by_id["lite"]["reason"]


def test_tier_fit_ok_with_sufficient_ram():
    gpu = {"available": False, "name": None, "vram_gb": None}
    ram = {"total_gb": 16.0, "available_gb": 8.0}
    fits = pf.tier_fit(gpu, disk_gb=999, ram=ram)
    by_id = {f["id"]: f for f in fits}
    assert by_id["lite"]["badge"] == "ok"


def test_tier_fit_skips_ram_check_when_unknown():
    gpu = {"available": False, "name": None, "vram_gb": None}
    # ram=None (unreadable) and available_gb=None should not trigger a warn.
    fits_no_ram = pf.tier_fit(gpu, disk_gb=999, ram=None)
    fits_null = pf.tier_fit(gpu, disk_gb=999, ram={"total_gb": None, "available_gb": None})
    for fits in (fits_no_ram, fits_null):
        by_id = {f["id"]: f for f in fits}
        assert by_id["lite"]["badge"] == "ok"


def test_tier_fit_exposes_ram_gb():
    gpu = {"available": False, "name": None, "vram_gb": None}
    fits = pf.tier_fit(gpu, disk_gb=999)
    by_id = {f["id"]: f for f in fits}
    # lite: moonshine (1.0) + kokoro-onnx (0.4) + laya (2.0) = 3.4
    assert by_id["lite"]["ram_gb"] == pytest.approx(3.4)
    # max: ASR/TTS/LLM are all GPU-resident, none set ram_gb
    assert by_id["max"]["ram_gb"] == pytest.approx(0.0)


def test_ram_info_returns_dict():
    info = pf.ram_info()
    assert "total_gb" in info and "available_gb" in info
    # On Linux (CI / dev box) both should be readable; skip assertion on other OS.
    import os

    if os.path.exists("/proc/meminfo"):
        assert info["total_gb"] is not None and info["total_gb"] > 0
        assert info["available_gb"] is not None


def test_preflight_shape():
    out = pf.preflight(".")
    assert "disk_free_gb" in out and "gpu" in out and "ram" in out and "tier_fit" in out
    assert "ram_gb" in out["tier_fit"][0]
