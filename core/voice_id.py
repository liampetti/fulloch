"""Voice embedding extraction and comparison for speaker identification.

Supports two pretrained models:
- pyannote/wespeaker-voxceleb-resnet34-LM (CC BY 4.0)
- speechbrain/spkrec-ecapa-voxceleb (Apache 2.0)

Enrollment stores a reference embedding. Recognition compares cosine
similarity against enrolled profiles and returns the best match if it
clears the absolute minimum and beats the runner-up by the margin.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Cosine similarity thresholds (tunable per deployment).
MIN_SIMILARITY = 0.75  # Best match must exceed this.
MARGIN_THRESHOLD = 0.05  # Best must beat runner-up by this.

# Pinned model revisions (resolved 2026-12-26, same pins the benchmark
# records). Stored references carry the revision they were built with; a
# mismatch with the current pin means the reference is stale and the person
# must re-enrol — model changes never silently reinterpret old vectors.
MODEL_REVISIONS = {
    "speechbrain": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",  # spkrec-ecapa-voxceleb
    "pyannote": "837717ddb9ff5507820346191109dc79c958d614",     # wespeaker-voxceleb-resnet34-LM
}

# Upstream repo ids for the pinned revisions above (same as the benchmark).
MODEL_REPOS = {
    "speechbrain": "speechbrain/spkrec-ecapa-voxceleb",
    "pyannote": "pyannote/wespeaker-voxceleb-resnet34-LM",
}

# Bumped whenever WAV decoding/preprocessing changes so references built with
# different audio handling are detectable (and therefore re-enrolled).
PREPROCESS_VERSION = 1


@dataclass
class VoiceReference:
    """Stored voice embedding for one profile.

    ``model_revision``, ``preprocess_version`` and ``quality`` are metadata
    about how the vector was produced; they live in this owner-only JSON file
    (outside vaults, ``data/voices``, backups and logs) and never contain
    audio. Older files without the extra keys load with safe defaults.
    """
    user_id: str
    embedding: np.ndarray  # L2-normalised; 192-d (ECAPA) or 256-d (WeSpeaker)
    model_name: str
    created_at: str
    model_revision: str = ""
    preprocess_version: int = PREPROCESS_VERSION
    quality: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "embedding": self.embedding.tolist(),
            "model_name": self.model_name,
            "created_at": self.created_at,
            "model_revision": self.model_revision,
            "preprocess_version": self.preprocess_version,
            "quality": self.quality,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VoiceReference":
        return cls(
            user_id=data["user_id"],
            embedding=np.array(data["embedding"]),
            model_name=data["model_name"],
            created_at=data["created_at"],
            model_revision=data.get("model_revision", ""),
            preprocess_version=data.get("preprocess_version", PREPROCESS_VERSION),
            quality=data.get("quality") or {},
        )

    def is_stale(self) -> bool:
        """True when this reference must be re-enrolled.

        Stale means the pinned model revision moved (or the file records a
        different one) or the preprocessing version changed. References from
        before revision pinning (``model_revision == ""``) stay valid.
        """
        pin = MODEL_REVISIONS.get(self.model_name)
        if pin and self.model_revision and self.model_revision != pin:
            return True
        return self.preprocess_version != PREPROCESS_VERSION


def pcm_from_wav(data: bytes) -> np.ndarray:
    """Decode a 16-bit PCM WAV blob to float32 mono samples at 16 kHz.

    Uses the stdlib ``wave`` module only — no torchaudio import — so this
    stays usable where the heavy audio stack is unavailable or stubbed.
    Raises ``ValueError`` for anything that is not a usable recording.
    """
    import io
    import wave

    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            n_channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except Exception as e:
        raise ValueError("not a readable WAV recording") from e
    if sample_width != 2 or n_channels < 1 or sample_rate < 8000 or not frames:
        raise ValueError("unsupported WAV format (need 16-bit PCM)")

    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    if sample_rate != 16000:
        # Linear resample; wizard clips are recorded at 16 kHz already.
        duration = samples.size / sample_rate
        target = max(1, int(round(duration * 16000)))
        idx = np.linspace(0, samples.size - 1, target).astype(np.int64)
        samples = samples[idx]
    return samples


def save_reference(reference: VoiceReference, path: Path) -> None:
    """Persist a voice reference as owner-only JSON (atomic replace)."""
    import json
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(reference.to_dict(), f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_reference(path: Path) -> Optional[VoiceReference]:
    """Load a stored voice reference, or None when missing/corrupt."""
    import json

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return VoiceReference.from_dict(data)
    except FileNotFoundError:
        return None
    except Exception:
        logger.warning("Corrupt voice reference at %s; ignoring", path)
        return None


def _snapshot_cached(repo: str, revision: str) -> bool:
    """True when the pinned revision is fully in the local HF cache (no network)."""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo, revision=revision, local_files_only=True)
        return True
    except Exception:
        return False


def ensure_model_cached(model_name: str) -> tuple[bool, str]:
    """Make sure the pinned speaker model is in the local HF cache.

    Returns ``(ok, detail)``. Runtime model loading is deliberately offline
    (``HF_HUB_OFFLINE=1`` once setup completes), so a missing speaker model is
    downloaded here in a *separate process* with ``HF_HUB_OFFLINE=0`` — the
    same explicit-download pattern Pocket TTS uses — rather than flipping the
    global offline flag (and cached HTTP sessions) for unrelated inference
    threads. ``ok=False`` means the caller should surface a clear error
    instead of attempting inference.
    """
    repo = MODEL_REPOS.get(model_name)
    if repo is None:
        return False, f"unknown speaker model '{model_name}'"
    revision = MODEL_REVISIONS.get(model_name, "")
    if revision and _snapshot_cached(repo, revision):
        return True, ""

    import subprocess
    import sys

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "0"
    try:
        proc = subprocess.run(
            [
                sys.executable, "-c",
                "import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2])",
                repo, revision or "main",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        return False, "the voice model download timed out"
    except OSError as exc:
        return False, f"could not start the voice model download: {exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, f"the voice model download failed: {tail[-1] if tail else 'no detail'}"
    if revision and not _snapshot_cached(repo, revision):
        return False, "the voice model download completed but the snapshot is incomplete"
    return True, ""


class VoiceExtractor:
    """Extract embeddings from 16 kHz mono PCM audio."""

    def __init__(self, model_name: str = "speechbrain"):
        """Initialize extractor. model_name: 'speechbrain' or 'pyannote'."""
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazy-load model on first use."""
        if self._model is not None:
            return

        if self.model_name not in MODEL_REPOS:
            raise ValueError(f"Unknown model_name: {self.model_name}")

        # Provision before the offline loader runs: after setup the app runs
        # with HF_HUB_OFFLINE=1, so a model missing from the cache is
        # downloaded in a separate online subprocess (see ensure_model_cached).
        # A failure raises RuntimeError, which the voice routes map to a
        # clean 503 instead of an opaque 500.
        ok, detail = ensure_model_cached(self.model_name)
        if not ok:
            logger.warning("Speaker model not provisioned: %s", detail)
            raise RuntimeError(f"Voice speaker model not available: {detail}")

        if self.model_name == "speechbrain":
            try:
                from speechbrain.inference.speaker import EncoderClassifier

                savedir = os.environ.get("HF_HOME", "./models") + "/spkrec-ecapa-voxceleb"
                self._model = EncoderClassifier.from_hparams(
                    source=self._local_source(),
                    savedir=savedir,
                    run_opts={"device": "cpu"},
                )
                logger.info("Loaded SpeechBrain ECAPA-TDNN model")
            except ImportError as err:
                raise RuntimeError(
                    "SpeechBrain not installed. Run: pip install speechbrain"
                ) from err

        elif self.model_name == "pyannote":
            try:
                # pyannote.audio pulls in torch itself; importing it here adds
                # nothing and the try/except below only guards the pyannote
                # import.
                import torch
                from pyannote.audio import Inference, Model

                # pyannote.audio >= 3.1: `token`/`revision` kwargs (3.x also
                # accepted the older `use_auth_token`; 4.x removed it). A
                # pinned revision is resolved via snapshot_download first —
                # from_pretrained rejects `revision` together with a local
                # checkpoint path.
                source = MODEL_REPOS[self.model_name]
                kwargs = {"token": os.environ.get("HF_TOKEN") or None}
                revision = MODEL_REVISIONS.get(self.model_name)
                if revision:
                    local = self._snapshot()
                    if local is not None:
                        source = local
                    else:
                        kwargs["revision"] = revision
                try:
                    model = Model.from_pretrained(source, **kwargs)
                except TypeError:
                    # Older pyannote used ``use_auth_token`` instead of ``token``.
                    kwargs["use_auth_token"] = kwargs.pop("token")
                    model = Model.from_pretrained(source, **kwargs)
                self._model = Inference(model, window="whole", device=torch.device("cpu"))
                logger.info("Loaded Pyannote WeSpeaker model")
            except ImportError as err:
                raise RuntimeError(
                    "pyannote.audio not installed. Run: pip install pyannote.audio"
                ) from err

        else:
            raise ValueError(f"Unknown model_name: {self.model_name}")

    def _local_source(self) -> str:
        """SpeechBrain source: the pinned snapshot dir when available."""
        revision = MODEL_REVISIONS.get(self.model_name)
        if revision:
            local = self._snapshot()
            if local is not None:
                return local
        return MODEL_REPOS[self.model_name]

    def _snapshot(self) -> Optional[str]:
        """Materialise the pinned revision locally; None on any failure.

        A failed download falls back to the repo id so an installation with
        network access still loads (unpinned) rather than failing outright;
        the revision pin is recorded on the stored reference either way.
        """
        try:
            from huggingface_hub import snapshot_download

            return snapshot_download(MODEL_REPOS[self.model_name], revision=MODEL_REVISIONS[self.model_name])
        except Exception as exc:  # offline / not cached
            logger.warning(
                "snapshot_download of %s @ %s failed (%s); falling back to the repo id",
                MODEL_REPOS[self.model_name],
                MODEL_REVISIONS[self.model_name],
                exc,
            )
            return None

    def extract(self, pcm_16k: np.ndarray) -> np.ndarray:
        """Extract an L2-normalised embedding from 16 kHz mono PCM.

        Dimension is model-dependent: SpeechBrain ECAPA-TDNN yields 192,
        pyannote WeSpeaker ResNet34-LM yields 256.
        """
        self._load_model()

        if self.model_name == "speechbrain":
            # SpeechBrain expects torch tensor.
            import torch

            waveform = torch.from_numpy(np.ascontiguousarray(pcm_16k)).unsqueeze(0)
            emb = self._model.encode_batch(waveform).squeeze().numpy()
            embedding = np.asarray(emb, dtype=np.float32)

        elif self.model_name == "pyannote":
            # Pyannote expects dict with waveform and sample_rate.
            import torch

            waveform = torch.from_numpy(np.ascontiguousarray(pcm_16k)).unsqueeze(0)
            out = self._model({"waveform": waveform, "sample_rate": 16000})
            # pyannote 3.x returned numpy; 4.x may return a torch tensor.
            if hasattr(out, "detach"):
                out = out.detach().cpu().numpy()
            embedding = np.asarray(out, dtype=np.float32).squeeze()

        else:
            raise ValueError(f"Unknown model_name: {self.model_name}")

        # L2-normalise.
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def extract_from_file(self, wav_path: str) -> np.ndarray:
        """Extract embedding from WAV file. Returns L2-normalised vector."""
        try:
            import torchaudio

            waveform, sample_rate = torchaudio.load(wav_path)

            # Resample to 16 kHz if needed.
            if sample_rate != 16000:
                waveform = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=16000
                )(waveform)

            # Mono.
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            pcm_16k = waveform.squeeze().numpy()
            return self.extract(pcm_16k)

        except Exception as e:
            logger.exception("Failed to extract embedding from %s", wav_path)
            raise RuntimeError(f"Failed to extract embedding: {e}") from e


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalised vectors."""
    return float(np.dot(a, b))


class VoiceIdentifier:
    """Match audio embeddings against enrolled profiles."""

    def __init__(self, extractor: VoiceExtractor):
        self.extractor = extractor
        self._references: dict[str, VoiceReference] = {}

    def enroll(self, reference: VoiceReference) -> None:
        """Store voice reference for a profile."""
        self._references[reference.user_id] = reference
        logger.info("Enrolled voice for user %s", reference.user_id)

    def unenroll(self, user_id: str) -> None:
        """Remove voice reference for a profile."""
        if user_id in self._references:
            del self._references[user_id]
            logger.info("Unenrolled voice for user %s", user_id)

    def stored(self) -> dict[str, VoiceReference]:
        """Snapshot of the currently cached references (close-match checks)."""
        return dict(self._references)

    def set_references(self, references: dict[str, "VoiceReference"]) -> None:
        """Atomically replace the cached reference set.

        The shared recognition registry rebuilds its view of the profile
        store on every pass; swapping the dict keeps concurrent `identify()`
        calls consistent (they iterate one snapshot) without a lock.
        """
        self._references = dict(references)

    def identify(self, pcm_16k: np.ndarray) -> Optional[tuple[str, float]]:
        """Identify speaker from audio. Returns (user_id, similarity) or None.
        Returns None if:
        - No profiles enrolled
        - Best match below MIN_SIMILARITY
        - Best doesn't beat runner-up by MARGIN_THRESHOLD
        """
        # Model changes require re-enrolment: skip references built with a
        # different model or a stale revision/preprocessing so an old vector
        # is never matched against new audio.
        refs = {
            uid: ref for uid, ref in self._references.items()
            if ref.model_name == self.extractor.model_name and not ref.is_stale()
        }
        if not refs:
            return None

        # Extract query embedding.
        query_embedding = self.extractor.extract(pcm_16k)

        # Score against all enrolled profiles.
        scores = []
        for user_id, ref in refs.items():
            score = cosine_similarity(query_embedding, ref.embedding)
            scores.append((user_id, score))

        # Sort by score descending.
        scores.sort(key=lambda x: x[1], reverse=True)

        best_user_id, best_score = scores[0]

        # Check absolute minimum.
        if best_score < MIN_SIMILARITY:
            logger.debug("Best score %.3f below minimum %.3f", best_score, MIN_SIMILARITY)
            return None

        # Check margin over runner-up (if multiple profiles).
        if len(scores) > 1:
            runner_up_score = scores[1][1]
            if best_score - runner_up_score < MARGIN_THRESHOLD:
                logger.debug(
                    "Best score %.3f too close to runner-up %.3f",
                    best_score, runner_up_score
                )
                return None

        logger.info("Identified user %s with score %.3f", best_user_id, best_score)
        return (best_user_id, best_score)
