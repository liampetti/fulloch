#!/usr/bin/env python3
"""Offline benchmark for the two candidate Voice ID speaker models.

Phase 3 of docs/multi-user-voice-id-plan.md. Runs entirely offline once the
models are downloaded; nothing here touches the running application.

Usage (inside one of the isolated benchmark environments)::

    python scripts/benchmark_voice_id.py \
        --model speechbrain \
        --fixtures /path/to/fixtures \
        --out results/speechbrain-YYYYMMDD

Fixtures layout::

    fixtures/
      alice/
        enrol/   *.wav   (>= 3 clean clips; the enrolment set)
        test/    *.wav   (held-out clips of the *same* person)
      bob/
        enrol/ ...
        test/ ...
      unknown/
        *.wav               (speakers who are NOT enrolled)

Each model gets the same recordings. Segments from one recording must never
be split across enrolment and test sets (checked by filename prefix).

Reports (markdown + JSON) cover: correct identification, wrong household
member, unknown speaker accepted, enrolled speaker rejected, failed
enrolment, per-voiced-duration breakdowns, cold load, warm p50/p95 added
turn latency and peak RSS/VRAM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- Pinned model revisions (resolved 2026-12-26; the benchmark records the
# resolved SHA in every report). `None` means "latest". ---
MODEL_REVISIONS = {
    "speechbrain": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",  # spkrec-ecapa-voxceleb
    "pyannote": "837717ddb9ff5507820346191109dc79c958d614",     # wespeaker-voxceleb-resnet34-LM
}
MODEL_REPOS = {
    "speechbrain": "speechbrain/spkrec-ecapa-voxceleb",
    "pyannote": "pyannote/wespeaker-voxceleb-resnet34-LM",
}

# Clip validation thresholds (plan: trim silence, reject insufficient
# speech, clipping and invalid vectors).
MIN_SPEECH_SECONDS = 1.0      # below this the clip is rejected outright
MIN_RMS = 1e-4                # near-silence guard
CLIPPED_RATIO = 0.001         # fraction of |sample| >= 0.99 that flags clipping
CONSISTENCY_COSINE = 0.5      # enrolment clips this far from the median are
                              # dropped as inconsistent before averaging

TARGET_MIN_SIMILARITY = 0.75  # plan defaults; tune per model, then freeze
TARGET_MARGIN = 0.05

DURATION_BUCKETS = [(0.0, 3.0), (3.0, 6.0), (6.0, float("inf"))]


# --------------------------------------------------------------------------
# Audio loading / validation / trimming (pure — CI-testable without models)
# --------------------------------------------------------------------------

def load_pcm_16k(wav_path: Path) -> np.ndarray:
    """Load a 16-bit PCM WAV as mono float32 at 16 kHz (stdlib only).

    Uses ``wave`` rather than soundfile so the benchmark helper stays
    dependency-free — the fixtures the generator writes are standard
    PCM_16 WAVs, and CI environments stub heavy audio libraries out.
    """
    import wave

    with wave.open(str(wav_path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{wav_path.name}: only 16-bit PCM WAV is supported")
        n_ch = w.getnchannels()
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    if sr != 16000:
        pcm = _resample(pcm, sr, 16000)
    return pcm


def _resample(pcm: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """Linear-interpolation resample; adequate for benchmarking 16 kHz audio."""
    if orig_sr == new_sr:
        return pcm
    n = int(round(len(pcm) * new_sr / orig_sr))
    return np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(
        np.float32
    )


def validate_clip(pcm: np.ndarray, sr: int = 16000) -> list[str]:
    """Return a list of rejection reasons (empty == acceptable clip)."""
    reasons = []
    if pcm.size == 0 or not np.isfinite(pcm).all():
        reasons.append("invalid samples")
        return reasons
    duration = len(pcm) / sr
    if duration < MIN_SPEECH_SECONDS:
        reasons.append(f"too short ({duration:.1f}s)")
    rms = float(np.sqrt(np.mean(pcm**2)))
    if rms < MIN_RMS:
        reasons.append(f"silence (rms={rms:.2e})")
    clipped = float(np.mean(np.abs(pcm) >= 0.99))
    if clipped > CLIPPED_RATIO:
        reasons.append(f"clipped ({clipped:.1%})")
    return reasons


def trim_silence(pcm: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Energy-based leading/trailing silence trim (no VAD dependency)."""
    if pcm.size == 0:
        return pcm
    frame = max(1, int(0.02 * sr))  # 20 ms frames
    n = len(pcm)
    n_frames = math.ceil(n / frame)
    # Zero-pad the final partial frame so short clips are not truncated.
    padded = np.zeros(n_frames * frame, dtype=pcm.dtype)
    padded[:n] = pcm
    energies = np.sqrt((padded**2).reshape(n_frames, frame).mean(axis=1))
    threshold = max(float(energies.max()) * 0.05, MIN_RMS)
    voiced = np.flatnonzero(energies >= threshold)
    if voiced.size == 0:
        return pcm
    start = voiced[0] * frame
    end = min(n, (voiced[-1] + 1) * frame)
    return pcm[start:end]


# --------------------------------------------------------------------------
# Embedding adapters — the common `embed(pcm_16k) -> vector` interface
# --------------------------------------------------------------------------

class BaseEmbedder:
    name = "base"

    def load(self) -> float:
        """Load the model; return cold-load seconds."""
        raise NotImplementedError

    def embed(self, pcm_16k: np.ndarray) -> np.ndarray:
        """L2-normalised speaker embedding for one clip."""
        raise NotImplementedError

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _revision_info(self) -> str:
        pin = MODEL_REVISIONS.get(self.name)
        return f"{MODEL_REPOS[self.name]} @ {pin or 'latest'}"


class SpeechBrainEmbedder(BaseEmbedder):
    name = "speechbrain"

    def load(self) -> float:
        t0 = time.perf_counter()
        from speechbrain.inference.speaker import EncoderClassifier

        savedir = os.environ.get("HF_HOME", "./models") + "/spkrec-ecapa-voxceleb"
        self._model = EncoderClassifier.from_hparams(
            source=self._local_source(savedir),
            savedir=savedir,
            run_opts={"device": "cpu"},
        )
        return time.perf_counter() - t0

    def _local_source(self, savedir: str):
        revision = MODEL_REVISIONS.get(self.name)
        if revision:
            local = self._snapshot(revision)
            if local is not None:
                return local
        return MODEL_REPOS[self.name]

    @staticmethod
    def _snapshot(revision: str) -> str | None:
        try:
            from huggingface_hub import snapshot_download

            return snapshot_download(MODEL_REPOS["speechbrain"], revision=revision)
        except Exception as exc:  # offline / not cached
            print(f"  snapshot_download failed ({exc}); falling back to repo id", file=sys.stderr)
            return None

    def embed(self, pcm_16k: np.ndarray) -> np.ndarray:
        import torch

        waveform = torch.from_numpy(np.ascontiguousarray(pcm_16k)).unsqueeze(0)
        emb = self._model.encode_batch(waveform).squeeze().numpy()
        return self._l2_normalize(np.asarray(emb, dtype=np.float32))


class PyannoteEmbedder(BaseEmbedder):
    name = "pyannote"

    def load(self) -> float:
        t0 = time.perf_counter()
        import torch
        from pyannote.audio import Inference, Model

        # pyannote.audio >= 3.1: `token`/`revision` kwargs (3.x also accepted
        # the older `use_auth_token`; 4.x removed it). A pinned revision is
        # resolved via snapshot_download first — from_pretrained rejects
        # `revision` together with a local checkpoint path.
        source = MODEL_REPOS[self.name]
        kwargs = {"token": os.environ.get("HF_TOKEN") or None}
        revision = MODEL_REVISIONS.get(self.name)
        if revision:
            try:
                from huggingface_hub import snapshot_download

                source = snapshot_download(MODEL_REPOS[self.name], revision=revision)
            except Exception as exc:
                print(f"  snapshot_download failed ({exc}); falling back to repo id", file=sys.stderr)
                kwargs["revision"] = revision
        model = Model.from_pretrained(source, **kwargs)
        self._model = Inference(model, window="whole", device=torch.device("cpu"))
        return time.perf_counter() - t0

    def embed(self, pcm_16k: np.ndarray) -> np.ndarray:
        import torch

        waveform = torch.from_numpy(np.ascontiguousarray(pcm_16k)).unsqueeze(0)
        out = self._model({"waveform": waveform, "sample_rate": 16000})
        # pyannote 3.x returned numpy; 4.x may return a torch tensor.
        if hasattr(out, "detach"):
            out = out.detach().cpu().numpy()
        emb = np.asarray(out, dtype=np.float32).squeeze()
        return self._l2_normalize(emb)


EMBEDDERS = {"speechbrain": SpeechBrainEmbedder, "pyannote": PyannoteEmbedder}


# --------------------------------------------------------------------------
# Enrolment
# --------------------------------------------------------------------------

@dataclass
class EnrolmentResult:
    user_id: str
    embedding: np.ndarray | None = None
    clips_used: int = 0
    clips_dropped: list = field(default_factory=list)  # (name, reason)
    failed: str = ""


def enrol(embedder: BaseEmbedder, clips: list[Path], user_id: str) -> EnrolmentResult:
    """Average consistent clips per person, then L2-normalise again."""
    result = EnrolmentResult(user_id=user_id)
    vectors = []
    for clip in clips:
        pcm = load_pcm_16k(clip)
        pcm = trim_silence(pcm)
        reasons = validate_clip(pcm)
        if reasons:
            result.clips_dropped.append((clip.name, "; ".join(reasons)))
            continue
        try:
            vectors.append(embedder.embed(pcm))
        except Exception as exc:
            result.clips_dropped.append((clip.name, f"extraction failed: {exc}"))

    if not vectors:
        result.failed = "no usable clips"
        return result

    # Consistency: drop clips far from the mean direction, then re-average.
    if len(vectors) > 1:
        mean = np.mean(vectors, axis=0)
        mean = mean / max(np.linalg.norm(mean), 1e-9)
        kept = [v for v in vectors if float(np.dot(v, mean)) >= CONSISTENCY_COSINE]
        dropped = len(vectors) - len(kept)
        if kept:
            vectors = kept
        if dropped:
            result.clips_dropped.append(("<aggregate>", f"{dropped} inconsistent clip(s) dropped"))

    result.embedding = BaseEmbedder._l2_normalize(np.mean(vectors, axis=0))
    result.clips_used = len(vectors)
    return result


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

@dataclass
class Scored:
    user_id: str | None  # None == unknown
    score: float
    runner_up: float
    rejected: str = ""


def identify(
    query: np.ndarray,
    references: dict[str, np.ndarray],
    min_similarity: float = TARGET_MIN_SIMILARITY,
    margin: float = TARGET_MARGIN,
) -> Scored:
    """Best match if it clears the absolute minimum and beats the runner-up."""
    if not references:
        return Scored(None, 0.0, 0.0, "no references")
    scores = sorted(
        ((uid, float(np.dot(query, ref))) for uid, ref in references.items()),
        key=lambda pair: pair[1],
        reverse=True,
    )
    best_uid, best = scores[0]
    runner_up = scores[1][1] if len(scores) > 1 else 0.0
    if best < min_similarity:
        return Scored(None, best, runner_up, "below minimum")
    if len(scores) > 1 and best - runner_up < margin:
        return Scored(None, best, runner_up, "margin")
    return Scored(best_uid, best, runner_up)


# --------------------------------------------------------------------------
# Fixture layout
# --------------------------------------------------------------------------

@dataclass
class PersonFixtures:
    user_id: str
    enrol: list[Path]
    test: list[Path]


def collect_fixtures(fixtures_dir: Path) -> tuple[list[PersonFixtures], list[Path], list[str]]:
    """Parse the fixtures tree; return (people, unknown clips, warnings)."""
    people: list[PersonFixtures] = []
    unknown: list[Path] = []
    warnings: list[str] = []

    for person_dir in sorted(p for p in fixtures_dir.iterdir() if p.is_dir()):
        if person_dir.name == "unknown":
            continue  # reserved directory, handled below
        enrol_dir = person_dir / "enrol"
        test_dir = person_dir / "test"
        if not enrol_dir.is_dir() and not test_dir.is_dir():
            warnings.append(f"{person_dir.name}: no enrol/ or test/ dir, skipped")
            continue
        enrol_clips = sorted(enrol_dir.glob("*.wav")) if enrol_dir.is_dir() else []
        test_clips = sorted(test_dir.glob("*.wav")) if test_dir.is_dir() else []
        if not enrol_clips:
            # Without enrolment clips the person cannot be scored at all.
            warnings.append(f"{person_dir.name}: no enrolment clips, skipped as person")
            continue
        if not test_clips:
            warnings.append(f"{person_dir.name}: no test clips")
        # Plan: never split segments from one recording across sets.
        enrol_stems = {p.stem.split("_")[0] for p in enrol_clips}
        test_stems = {p.stem.split("_")[0] for p in test_clips}
        overlap = enrol_stems & test_stems
        if overlap:
            warnings.append(
                f"{person_dir.name}: recording prefix shared by enrol and test "
                f"({sorted(overlap)}) — segments may be correlated"
            )
        people.append(PersonFixtures(person_dir.name, enrol_clips, test_clips))

    unknown_dir = fixtures_dir / "unknown"
    if unknown_dir.is_dir():
        unknown = sorted(unknown_dir.glob("*.wav"))
    else:
        warnings.append("no unknown/ directory — unknown-speaker rate not measurable")
    return people, unknown, warnings


# --------------------------------------------------------------------------
# Benchmark run
# --------------------------------------------------------------------------

def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # linux: KB->MB


def peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def lib_versions() -> dict:
    """Installed versions of the benchmark-relevant packages (for the report)."""
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("torch", "torchaudio", "speechbrain", "pyannote.audio", "numpy", "soundfile"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def run_benchmark(model_name: str, fixtures_dir: Path, device: str) -> dict:
    embedder = EMBEDDERS[model_name]()
    report: dict = {
        "model": model_name,
        "repo": MODEL_REPOS[model_name],
        "revision_pin": MODEL_REVISIONS.get(model_name),
        "fixtures": str(fixtures_dir),
        "device": device,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "libs": lib_versions(),
    }

    people, unknown, warnings = collect_fixtures(fixtures_dir)
    report["warnings"] = warnings
    if not people:
        report["error"] = "no usable people in fixtures"
        return report

    # --- Cold load, measured explicitly ---
    cold_load = embedder.load()
    report["cold_load_s"] = round(cold_load, 2)

    # --- Enrolment ---
    references: dict[str, np.ndarray] = {}
    enrolment_rows = []
    for person in people:
        if not person.enrol:
            enrolment_rows.append({"user": person.user_id, "status": "no clips"})
            continue
        res = enrol(embedder, person.enrol, person.user_id)
        if res.embedding is not None:
            references[res.user_id] = res.embedding
        enrolment_rows.append({
            "user": person.user_id,
            "status": "ok" if res.embedding is not None else "failed",
            "error": res.failed,
            "clips_used": res.clips_used,
            "dropped": [{"clip": n, "reason": r} for n, r in res.clips_dropped],
        })
    report["enrolment"] = enrolment_rows

    # --- Held-out test clips ---
    warm_latencies = []
    rows = []
    for person in people:
        for clip in person.test:
            raw = load_pcm_16k(clip)
            pcm = trim_silence(raw)
            reasons = validate_clip(pcm)
            if reasons:
                rows.append({"user": person.user_id, "clip": clip.name,
                             "expected": person.user_id, "rejected_clip": "; ".join(reasons)})
                continue
            t0 = time.perf_counter()
            query = embedder.embed(pcm)
            warm_latencies.append(time.perf_counter() - t0)
            verdict = identify(query, references)
            rows.append({
                "user": person.user_id,
                "clip": clip.name,
                "expected": person.user_id,
                "predicted": verdict.user_id,
                "score": round(verdict.score, 4),
                "runner_up": round(verdict.runner_up, 4),
                "outcome": classify(verdict, person.user_id),
                "note": verdict.rejected,
                "seconds": round(len(pcm) / 16000, 2),
                "raw_seconds": round(len(raw) / 16000, 2),
            })
    for clip in unknown:
        raw = load_pcm_16k(clip)
        pcm = trim_silence(raw)
        reasons = validate_clip(pcm)
        if reasons:
            rows.append({"user": "<unknown>", "clip": clip.name,
                         "expected": None, "rejected_clip": "; ".join(reasons)})
            continue
        t0 = time.perf_counter()
        query = embedder.embed(pcm)
        warm_latencies.append(time.perf_counter() - t0)
        verdict = identify(query, references)
        rows.append({
            "user": "<unknown>",
            "clip": clip.name,
            "expected": None,
            "predicted": verdict.user_id,
            "score": round(verdict.score, 4),
            "runner_up": round(verdict.runner_up, 4),
            "outcome": "unknown-accepted" if verdict.user_id else "unknown-rejected",
            "note": verdict.rejected,
            "seconds": round(len(pcm) / 16000, 2),
            "raw_seconds": round(len(raw) / 16000, 2),
        })
    report["rows"] = rows

    # --- Aggregate counts and rates (plan's five outcomes) ---
    test_rows = [r for r in rows if "rejected_clip" not in r]
    enrolled_test = [r for r in test_rows if r["expected"]]
    counts = {
        "correct": sum(1 for r in enrolled_test if r["outcome"] == "correct"),
        "wrong-member": sum(1 for r in enrolled_test if r["outcome"] == "wrong-member"),
        "enrolled-rejected": sum(1 for r in enrolled_test if r["outcome"] == "rejected"),
        "unknown-accepted": sum(1 for r in test_rows if r["outcome"] == "unknown-accepted"),
        "unknown-rejected": sum(1 for r in test_rows if r["outcome"] == "unknown-rejected"),
        "enrolment-failed": sum(1 for r in enrolment_rows if r["status"] != "ok"),
    }
    n_enrolled = len(enrolled_test)
    n_unknown = len(test_rows) - n_enrolled
    report["counts"] = counts
    report["rates"] = {
        "correct_pct": round(100 * counts["correct"] / n_enrolled, 1) if n_enrolled else None,
        "wrong_member_pct": round(100 * counts["wrong-member"] / n_enrolled, 1) if n_enrolled else None,
        "enrolled_rejected_pct": round(100 * counts["enrolled-rejected"] / n_enrolled, 1) if n_enrolled else None,
        "unknown_accepted_pct": round(100 * counts["unknown-accepted"] / n_unknown, 1) if n_unknown else None,
    }

    # --- Breakdown by clip duration bucket (raw, pre-trim) ---
    breakdown = {}
    for lo, hi in DURATION_BUCKETS:
        bucket = [r for r in enrolled_test
                  if lo <= (r.get("raw_seconds") or r.get("seconds") or 0) < hi]
        if bucket:
            breakdown[f"{lo}-{hi if hi != float('inf') else 'inf'}s"] = {
                "n": len(bucket),
                "correct": sum(1 for r in bucket if r["outcome"] == "correct"),
            }
    report["duration_breakdown"] = breakdown

    # --- Latency and memory ---
    if warm_latencies:
        warm = sorted(warm_latencies)
        p50 = warm[len(warm) // 2]
        p95 = warm[min(len(warm) - 1, int(math.ceil(0.95 * len(warm))) - 1)]
        report["latency_ms"] = {
            "warm_p50": round(p50 * 1000, 1),
            "warm_p95": round(p95 * 1000, 1),
            "n": len(warm),
        }
    report["peak_rss_mb"] = round(peak_rss_mb(), 1)
    report["peak_vram_mb"] = round(peak_vram_mb(), 1)
    return report


def classify(verdict: Scored, expected_user: str) -> str:
    if verdict.user_id is None:
        return "rejected"
    return "correct" if verdict.user_id == expected_user else "wrong-member"


# --------------------------------------------------------------------------
# Report rendering
# --------------------------------------------------------------------------

def render_markdown(report: dict) -> str:
    lines = [
        f"# Voice ID benchmark — {report['model']}",
        "",
        f"- Model: `{report['repo']}` (pin: {report.get('revision_pin') or 'latest'})",
        f"- Device: {report['device']} · CPU count: {report['cpu_count']}",
        f"- Python {report['python']} on {report['platform']}",
        "",
    ]
    if report.get("error"):
        lines += [f"**Error:** {report['error']}", ""]
        return "\n".join(lines)

    lines += ["## Enrolment", ""]
    for row in report["enrolment"]:
        detail = ""
        if row.get("error"):
            detail = f" — {row['error']}"
        elif row.get("dropped"):
            detail = " — dropped: " + ", ".join(f"{d['clip']} ({d['reason']})" for d in row["dropped"])
        lines.append(f"- `{row['user']}`: {row['status']}{detail}")
    lines.append("")

    counts = report["counts"]
    rates = report["rates"]
    lines += [
        "## Outcomes",
        "",
        f"- Correct identification: **{counts['correct']}** ({rates['correct_pct']}%)",
        f"- Wrong household member: **{counts['wrong-member']}** ({rates['wrong_member_pct']}%)",
        f"- Enrolled speaker rejected: **{counts['enrolled-rejected']}** ({rates['enrolled_rejected_pct']}%)",
        f"- Unknown speaker accepted: **{counts['unknown-accepted']}** ({rates['unknown_accepted_pct']}%)",
        f"- Failed enrolments: **{counts['enrolment-failed']}**",
        "",
    ]
    if report.get("latency_ms"):
        lat = report["latency_ms"]
        lines += [
            "## Latency (warm, per clip)",
            "",
            f"- Cold load: {report.get('cold_load_s')} s",
            f"- p50: {lat['warm_p50']} ms · p95: {lat['warm_p95']} ms (n={lat['n']})",
            f"- Peak RSS: {report['peak_rss_mb']} MB · Peak VRAM: {report['peak_vram_mb']} MB",
            "",
        ]
    if report.get("duration_breakdown"):
        lines += ["## By clip duration (raw, pre-trim)", ""]
        for label, b in report["duration_breakdown"].items():
            lines.append(f"- {label}: {b['correct']}/{b['n']} correct")
        lines.append("")
    if report.get("warnings"):
        lines += ["## Warnings", ""] + [f"- {w}" for w in report["warnings"]] + [""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(EMBEDDERS), required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None,
                        help="write results.json / results.md here")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)

    if not args.fixtures.is_dir():
        parser.error(f"fixtures dir not found: {args.fixtures}")

    report = run_benchmark(args.model, args.fixtures, args.device)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.json").write_text(json.dumps(report, indent=2, default=str))
        (args.out / "results.md").write_text(render_markdown(report))
        print(f"Wrote {args.out}/results.{{json,md}}")
    print(render_markdown(report))
    return 0 if not report.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
