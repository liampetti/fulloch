#!/usr/bin/env python3
"""Generate synthetic Voice ID benchmark fixtures with Kokoro ONNX TTS.

Phase 3 support tool (docs/multi-user-voice-id-plan.md). The resulting
fixtures are *synthetic speech* — useful to exercise the whole benchmark
pipeline end to end, but NOT a security validation: published verification
error rates on real household speech still require consented human
recordings (plan: "a small clean run cannot establish security").

Roster (fixed so runs are comparable):

* enrolled people: alice=af_heart, bob=am_adam, carol=bf_emma
* unknown speakers (never enrolled): am_eric, af_sky, bm_george

Each person enrols with the three wizard prompts from the plan and is
tested on *different* phrases. Carol also gets a sub-second clip (must be
rejected by validation) and Alice a noisy variant of one test clip.

Usage::

    .venv/bin/python scripts/generate_voice_fixtures.py --out /tmp/voice-fixtures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running as `python scripts/generate_voice_fixtures.py` from the repo
# root (the script dir lands on sys.path, not the project root).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENROL_PROMPTS = [
    "The sun came through the window while I was making breakfast.",
    "After lunch I'll walk to the shop and pick up some fresh fruit.",
    "Could you check the weather before we head out tomorrow morning?",
]

TEST_PROMPTS = [
    "Where did I leave my blue jacket?",
    "The meeting moved to three o'clock this afternoon.",
    "I bought some bread and milk on the way home yesterday evening.",
]

PEOPLE = {
    "alice": "af_heart",
    "bob": "am_adam",
    "carol": "bf_emma",
}
UNKNOWN = {
    "stranger_eric": "am_eric",
    "stranger_sky": "af_sky",
    "stranger_george": "bm_george",
}

SAMPLE_RATE = 24000


def synth(text: str, voice: str) -> np.ndarray:
    """Synthesize one clip; returns float32 mono at 24 kHz."""
    from core import tts_onnx

    tts_onnx.set_voice(voice)
    chunks, sr = tts_onnx.synthesize(text)
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    assert sr == SAMPLE_RATE, f"unexpected sample rate {sr}"
    return audio.astype(np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    # int16 like a browser recorder would produce.
    sf.write(str(path), np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


def add_noise(audio: np.ndarray, snr_db: float = 15.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    signal_power = float(np.mean(audio**2)) or 1e-9
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    return audio + noise * np.sqrt(noise_power)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", default="data/models/kokoro-82m-onnx")
    args = parser.parse_args(argv)

    out: Path = args.out
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty; choose a fresh directory")

    from core import tts_onnx

    tts_onnx.load_tts(model_id=args.model_dir)
    tts_onnx.warmup_model()

    manifest = {"sample_rate": SAMPLE_RATE, "enrol_prompts": ENROL_PROMPTS,
                "test_prompts": TEST_PROMPTS, "people": {}, "unknown": {}}

    for person, voice in PEOPLE.items():
        clips = []
        for i, text in enumerate(ENROL_PROMPTS):
            name = f"rec{i}.wav"
            write_wav(out / person / "enrol" / name, synth(text, voice))
            clips.append(f"enrol/{name}")
        for i, text in enumerate(TEST_PROMPTS):
            # "trec" prefix keeps test recordings distinct from enrolment
            # "rec" recordings (the benchmark flags shared prefixes).
            name = f"trec{i}.wav"
            audio = synth(text, voice)
            write_wav(out / person / "test" / name, audio)
            clips.append(f"test/{name}")
            if person == "alice" and i == 1:
                # Noisy variant of the same test clip (test-only augmentation).
                write_wav(out / person / "test" / "trec1_noisy.wav", add_noise(audio))
                clips.append("test/trec1_noisy.wav")
        if person == "carol":
            # Sub-second reply: must be rejected by clip validation.
            write_wav(out / person / "test" / "trec3_short.wav", synth("Yes.", voice))
            clips.append("test/trec3_short.wav")
        manifest["people"][person] = {"voice": voice, "clips": clips}

    for name, voice in UNKNOWN.items():
        write_wav(out / "unknown" / f"{name}.wav", synth(TEST_PROMPTS[0], voice))
        manifest["unknown"][name] = {"voice": voice, "clip": f"unknown/{name}.wav"}

    import json

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote fixtures to {out} (manifest.json included)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
