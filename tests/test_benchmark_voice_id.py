"""Pure-helper tests for scripts/benchmark_voice_id.py.

No model libraries are imported here — the adapter classes are exercised
only through a stub embedder, so these run in the light CI environment.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_voice_id as bench  # noqa: E402


def _pcm(seconds: float, sr: int = 16000, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _write_wav(path: Path, pcm: np.ndarray, sr: int = 16000) -> None:
    """Write float32 mono samples as a standard 16-bit PCM WAV (stdlib only).

    The benchmark loader reads with ``wave``, and CI stubs heavy audio
    libraries out — the fixtures must not depend on soundfile.
    """
    import wave

    clipped = np.clip(pcm, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((clipped * 32767).astype("<i2").tobytes())


class TestValidateClip:
    def test_accepts_normal_speech(self):
        assert bench.validate_clip(_pcm(2.0)) == []

    def test_rejects_short(self):
        reasons = bench.validate_clip(_pcm(0.3))
        assert any("too short" in r for r in reasons)

    def test_rejects_silence(self):
        reasons = bench.validate_clip(np.zeros(16000, dtype=np.float32))
        assert any("silence" in r for r in reasons)

    def test_rejects_clipping(self):
        pcm = np.full(32000, 0.999, dtype=np.float32)
        reasons = bench.validate_clip(pcm)
        assert any("clipped" in r for r in reasons)

    def test_rejects_nan(self):
        pcm = _pcm(2.0)
        pcm[100] = np.nan
        assert bench.validate_clip(pcm) == ["invalid samples"]

    def test_rejects_empty(self):
        assert bench.validate_clip(np.array([], dtype=np.float32)) == ["invalid samples"]


class TestTrimSilence:
    def test_trims_leading_and_trailing_silence(self):
        pcm = np.concatenate([
            np.zeros(8000, dtype=np.float32),   # 0.5 s silence
            _pcm(2.0),
            np.zeros(8000, dtype=np.float32),
        ])
        trimmed = bench.trim_silence(pcm)
        assert len(trimmed) < len(pcm)
        # Core speech survives.
        assert len(trimmed) >= 16000

    def test_pure_silence_unchanged(self):
        pcm = np.zeros(16000, dtype=np.float32)
        assert np.array_equal(bench.trim_silence(pcm), pcm)

    def test_short_clip_unchanged(self):
        pcm = _pcm(0.05)
        assert np.array_equal(bench.trim_silence(pcm), pcm)


class TestResample:
    def test_changes_length_proportionally(self):
        pcm = _pcm(1.0, sr=44100)
        out = bench._resample(pcm, 44100, 16000)
        assert abs(len(out) - 16000) <= 2

    def test_same_rate_identity(self):
        pcm = _pcm(1.0)
        assert np.array_equal(bench._resample(pcm, 16000, 16000), pcm)


class _StubEmbedder(bench.BaseEmbedder):
    """Deterministic stand-in: embedding encodes a scalar seed per call."""

    name = "speechbrain"

    def __init__(self):
        self.vectors = []

    def load(self):
        return 0.0

    def embed(self, pcm):
        vec = np.zeros(8, dtype=np.float32)
        vec[len(self.vectors) % 8] = 1.0
        self.vectors.append(vec)
        return vec


class TestEnrol:
    def test_averages_consistent_clips_and_normalises(self, tmp_path):
        clips = []
        for i in range(3):
            p = tmp_path / f"alice_{i}.wav"
            _write_wav(p, _pcm(2.0))
            clips.append(p)
        stub = _StubEmbedder()
        result = bench.enrol(stub, clips, "alice")
        assert result.embedding is not None
        assert abs(np.linalg.norm(result.embedding) - 1.0) < 1e-5
        assert result.clips_used == 3
        assert result.failed == ""

    def test_drops_inconsistent_clips(self, tmp_path):
        clips = []
        for i in range(4):
            p = tmp_path / f"alice_{i}.wav"
            _write_wav(p, _pcm(2.0))
            clips.append(p)

        class MixedStub(_StubEmbedder):
            def embed(self, pcm):
                n = len(self.vectors)
                vec = np.zeros(8, dtype=np.float32)
                if n < 3:  # two near-identical clips
                    vec[0] = 1.0
                else:      # then an outlier
                    vec[7] = 1.0
                self.vectors.append(vec)
                return self._l2_normalize(vec)

        result = bench.enrol(MixedStub(), clips, "alice")
        assert result.embedding is not None
        # Outlier was dropped; the kept clips dominate the mean direction.
        assert float(np.dot(result.embedding, np.eye(8)[0])) > 0.9
        assert any("inconsistent" in reason for _, reason in result.clips_dropped)

    def test_all_clips_rejected_fails(self, tmp_path):
        p = tmp_path / "alice_0.wav"
        _write_wav(p, np.zeros(16000, dtype=np.float32))
        result = bench.enrol(_StubEmbedder(), [p], "alice")
        assert result.embedding is None
        assert result.failed == "no usable clips"
        assert result.clips_dropped


class TestIdentify:
    def _refs(self):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return {"alice": a, "bob": b}

    def test_correct_match(self):
        q = np.array([0.99, 0.14, 0.0], dtype=np.float32)
        q /= np.linalg.norm(q)
        verdict = bench.identify(q, self._refs())
        assert verdict.user_id == "alice"
        assert verdict.rejected == ""

    def test_below_minimum_is_unknown(self):
        q = np.array([0.5, 0.5, np.sqrt(0.5)], dtype=np.float32)
        q /= np.linalg.norm(q)
        verdict = bench.identify(q, self._refs(), min_similarity=0.9)
        assert verdict.user_id is None
        assert verdict.rejected == "below minimum"

    def test_margin_rejection(self):
        # Equidistant from alice and bob -> margin check must reject.
        q = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0], dtype=np.float32)
        verdict = bench.identify(q, self._refs(), min_similarity=0.1, margin=0.05)
        assert verdict.user_id is None
        assert verdict.rejected == "margin"

    def test_no_references(self):
        verdict = bench.identify(np.array([1.0, 0.0], dtype=np.float32), {})
        assert verdict.user_id is None

    def test_single_enrollee_keeps_absolute_minimum_only(self):
        refs = {"alice": np.array([1.0, 0.0], dtype=np.float32)}
        q = np.array([0.8, 0.6], dtype=np.float32)
        q /= np.linalg.norm(q)
        assert bench.identify(q, refs).user_id == "alice"


class TestCollectFixtures:
    def test_parses_people_and_unknown(self, tmp_path):
        for name in ("alice", "bob"):
            (tmp_path / name / "enrol").mkdir(parents=True)
            (tmp_path / name / "test").mkdir(parents=True)
            (tmp_path / name / "enrol" / "rec0_clip0.wav").touch()
            (tmp_path / name / "test" / "rec1_clip0.wav").touch()
        (tmp_path / "unknown").mkdir()
        (tmp_path / "unknown" / "stranger.wav").touch()

        people, unknown, warnings = bench.collect_fixtures(tmp_path)
        assert [p.user_id for p in people] == ["alice", "bob"]
        assert all(len(p.enrol) == 1 and len(p.test) == 1 for p in people)
        assert len(unknown) == 1
        assert not warnings

    def test_warns_on_shared_recording_prefix(self, tmp_path):
        (tmp_path / "alice" / "enrol").mkdir(parents=True)
        (tmp_path / "alice" / "test").mkdir(parents=True)
        (tmp_path / "alice" / "enrol" / "rec0_clip0.wav").touch()
        (tmp_path / "alice" / "test" / "rec0_clip1.wav").touch()  # same recording!

        people, _, warnings = bench.collect_fixtures(tmp_path)
        assert len(people) == 1
        assert any("shared by enrol and test" in w for w in warnings)

    def test_skips_person_without_enrol(self, tmp_path):
        (tmp_path / "ghost" / "test").mkdir(parents=True)
        (tmp_path / "ghost" / "test" / "x.wav").touch()
        people, _, warnings = bench.collect_fixtures(tmp_path)
        assert people == []
        assert any("no enrolment clips" in w for w in warnings)


class TestReport:
    def test_markdown_renders_without_error(self):
        report = {
            "model": "speechbrain",
            "repo": "speechbrain/spkrec-ecapa-voxceleb",
            "revision_pin": None,
            "device": "cpu",
            "cpu_count": 4,
            "python": "3.12.0",
            "platform": "test",
            "enrolment": [{"user": "alice", "status": "ok"}],
            "counts": {
                "correct": 3, "wrong-member": 0, "enrolled-rejected": 1,
                "unknown-accepted": 0, "unknown-rejected": 2, "enrolment-failed": 0,
            },
            "rates": {
                "correct_pct": 75.0, "wrong_member_pct": 0.0,
                "enrolled_rejected_pct": 25.0, "unknown_accepted_pct": 0.0,
            },
            "latency_ms": {"warm_p50": 10.0, "warm_p95": 20.0, "n": 5},
            "cold_load_s": 3.2,
            "peak_rss_mb": 512.0,
            "peak_vram_mb": 0.0,
            "warnings": [],
        }
        md = bench.render_markdown(report)
        assert "Voice ID benchmark" in md
        assert "Correct identification: **3**" in md
        assert "Cold load: 3.2 s" in md
