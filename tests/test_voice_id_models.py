"""Regression tests for Voice ID model loading and provisioning.

Covers the deployment fixes verified against the real pinned models:

* ``extract()`` must handle both pyannote output shapes — 3.x returned a
  NumPy array, 4.x may return a torch tensor (the old code called ``.numpy()``
  on whatever came back and crashed with ``AttributeError`` on arrays);
* embeddings are coerced to ``float32`` and L2-normalised regardless of the
  model's raw output dtype;
* ``ensure_model_cached`` provisions the pinned snapshot in a separate online
  subprocess (runtime model loading is deliberately offline) and never
  downgrades a failed download to "ok";
* ``_load_model`` refuses to run when provisioning fails — the voice routes
  map that ``RuntimeError`` to a clean 503 — and rejects unknown model names
  before provisioning.

The fakes below stand in for model objects, so no model library or network
access is needed (CI stubs torch; these tests never rely on it).
"""

import subprocess

import numpy as np
import pytest

import core.voice_id as voice_id_mod
from core.voice_id import MODEL_REPOS, MODEL_REVISIONS, VoiceExtractor, ensure_model_cached


def _pcm(n: int = 1600) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


class _FakeEncoded:
    """Stands in for SpeechBrain's encode_batch output (tensor-like)."""

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def squeeze(self):
        return _FakeEncoded(self._arr.squeeze())

    def numpy(self):
        return self._arr


class _FakeTensorLike:
    """Mimics pyannote 4.x output: a torch tensor has .detach()."""

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class TestPins:
    def test_repo_and_revision_tables_agree(self):
        assert set(MODEL_REPOS) == set(MODEL_REVISIONS)
        for revision in MODEL_REVISIONS.values():
            assert len(revision) == 40
            int(revision, 16)  # a full commit SHA

    def test_speechbrain_is_the_default_model(self, monkeypatch):
        # routes_voice._model_name() defaults to speechbrain; keep the
        # contract visible here since the deployment story assumes it.
        from server import routes_voice

        monkeypatch.delenv("FULLOCH_VOICE_MODEL", raising=False)
        assert routes_voice._model_name() == "speechbrain"


class TestExtractOutputShapes:
    def test_pyannote_numpy_output(self):
        """pyannote 3.x returned a bare ndarray — the old code crashed on it."""
        ex = VoiceExtractor("pyannote")
        raw = np.array([[0.6, 0.8, 0.0]])  # (1, 3); not L2-normalised
        ex._model = lambda inp: raw
        emb = ex.extract(_pcm())
        assert emb.dtype == np.float32
        assert emb.ndim == 1
        assert np.isclose(np.linalg.norm(emb), 1.0)
        assert np.isclose(emb[0], 0.6) and np.isclose(emb[1], 0.8)

    def test_pyannote_tensor_output(self):
        """pyannote 4.x may return a torch tensor; detach().cpu().numpy() path."""
        ex = VoiceExtractor("pyannote")
        raw = np.array([[0.0, 0.0, 1.0]])
        ex._model = lambda inp: _FakeTensorLike(raw)
        emb = ex.extract(_pcm())
        assert emb.dtype == np.float32
        assert np.isclose(np.linalg.norm(emb), 1.0)
        assert np.isclose(emb[2], 1.0)

    def test_speechbrain_output_coerced_to_float32(self):
        """encode_batch(...).squeeze().numpy() yields float64; coerce to float32."""
        ex = VoiceExtractor("speechbrain")
        ex._model = type("FakeClassifier", (), {
            "encode_batch": staticmethod(lambda w: _FakeEncoded(np.array([[3.0, 4.0]]))),
        })()
        emb = ex.extract(_pcm())
        assert emb.dtype == np.float32
        assert np.isclose(np.linalg.norm(emb), 1.0)
        assert np.isclose(emb[0], 0.6) and np.isclose(emb[1], 0.8)

    def test_zero_vector_stays_zero(self):
        ex = VoiceExtractor("speechbrain")
        ex._model = type("FakeClassifier", (), {
            "encode_batch": staticmethod(lambda w: _FakeEncoded(np.array([[0.0, 0.0]]))),
        })()
        emb = ex.extract(_pcm())
        assert np.isclose(np.linalg.norm(emb), 0.0)  # no division blow-up


class TestEnsureModelCached:
    def test_unknown_model(self):
        ok, detail = ensure_model_cached("nonexistent")
        assert ok is False
        assert "unknown speaker model" in detail

    def test_cached_snapshot_skips_subprocess(self, monkeypatch):
        monkeypatch.setattr(voice_id_mod, "_snapshot_cached", lambda repo, rev: True)

        def boom(*a, **k):
            raise AssertionError("must not spawn a subprocess for a cached model")

        monkeypatch.setattr(subprocess, "run", boom)
        ok, detail = ensure_model_cached("speechbrain")
        assert (ok, detail) == (True, "")

    def test_download_failure_reports_last_error_line(self, monkeypatch):
        monkeypatch.setattr(voice_id_mod, "_snapshot_cached", lambda repo, rev: False)

        def fake_run(cmd, **kwargs):
            assert kwargs["env"]["HF_HUB_OFFLINE"] == "0"  # explicit online subprocess
            return subprocess.CompletedProcess(
                cmd, returncode=1, stdout="", stderr="traceback...\nhf_hub.errors.HFValidationError: gated repo\n",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        ok, detail = ensure_model_cached("pyannote")
        assert ok is False
        assert "download failed" in detail
        assert "HFValidationError" in detail

    def test_timeout(self, monkeypatch):
        monkeypatch.setattr(voice_id_mod, "_snapshot_cached", lambda repo, rev: False)

        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=900)

        monkeypatch.setattr(subprocess, "run", fake_run)
        ok, detail = ensure_model_cached("speechbrain")
        assert ok is False
        assert "timed out" in detail

    def test_successful_download_verified_against_cache(self, monkeypatch):
        checks = {"n": 0}

        def fake_cached(repo, rev):
            checks["n"] += 1
            return checks["n"] > 1  # missing before, present after the download

        monkeypatch.setattr(voice_id_mod, "_snapshot_cached", fake_cached)
        monkeypatch.setattr(
            subprocess, "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr=""),
        )
        ok, detail = ensure_model_cached("speechbrain")
        assert (ok, detail) == (True, "")
        assert checks["n"] == 2  # pre-check and post-check

    def test_download_success_but_incomplete_cache_is_failure(self, monkeypatch):
        monkeypatch.setattr(voice_id_mod, "_snapshot_cached", lambda repo, rev: False)
        monkeypatch.setattr(
            subprocess, "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr=""),
        )
        ok, detail = ensure_model_cached("speechbrain")
        assert ok is False
        assert "incomplete" in detail


class TestLoadModelGate:
    def test_provisioning_failure_raises_runtime_error(self, monkeypatch):
        """routes_voice maps RuntimeError to a clean 503, never an opaque 500."""
        seen = []
        monkeypatch.setattr(
            voice_id_mod, "ensure_model_cached",
            lambda name: (seen.append(name), (False, "no network route to huggingface.co"))[1],
        )
        ex = VoiceExtractor("speechbrain")
        with pytest.raises(RuntimeError, match="not available: no network route"):
            ex._load_model()
        assert seen == ["speechbrain"]

    def test_unknown_name_rejected_before_provisioning(self, monkeypatch):
        monkeypatch.setattr(
            voice_id_mod, "ensure_model_cached",
            lambda name: pytest.fail(f"must not provision unknown model {name!r}"),
        )
        ex = VoiceExtractor("nonexistent")
        with pytest.raises(ValueError, match="Unknown model_name"):
            ex._load_model()

    def test_cached_model_loads_without_subprocess(self, monkeypatch):
        """Happy path: provisioned + speechbrain present → model loads."""
        monkeypatch.setattr(voice_id_mod, "ensure_model_cached", lambda name: (True, ""))
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no subprocess needed"))

        class FakeClassifier:
            @staticmethod
            def from_hparams(source, savedir, run_opts):
                assert source == MODEL_REPOS["speechbrain"] or source.startswith("/")
                return object()

        import sys
        import types

        fake_mod = types.ModuleType("speechbrain.inference.speaker")
        fake_mod.EncoderClassifier = FakeClassifier
        fake_pkg = types.ModuleType("speechbrain.inference")
        fake_pkg.speaker = fake_mod
        fake_root = types.ModuleType("speechbrain")
        fake_root.inference = fake_pkg
        monkeypatch.setitem(sys.modules, "speechbrain", fake_root)
        monkeypatch.setitem(sys.modules, "speechbrain.inference", fake_pkg)
        monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", fake_mod)

        ex = VoiceExtractor("speechbrain")
        ex._load_model()
        assert ex._model is not None
