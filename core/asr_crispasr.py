"""Qwen3-ASR and Cohere Transcribe 2 GGUF via an isolated CrispASR worker."""

import logging
import time
from pathlib import Path
from typing import Generator, Optional, Union

import numpy as np

from .asr import SAMPLE_RATE, AsrInput, stream_generator  # noqa: F401
from .backends import ASR, get_spec
from .crispasr_worker import CrispASRWorker

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "./data/models/qwen3-asr-1.7b-q4_k.gguf"
DEFAULT_LIB_DIR = "/opt/crispasr-python-cuda"
CPU_LIB_DIR = "/opt/crispasr-python"


class CrispASRPipelineWrapper:
    """Pipeline-compatible ASR wrapper backed by the worker process."""

    def __init__(self, worker, language=None, worker_config=None):
        self.worker = worker
        self.language = language
        self._worker_config = worker_config
        self.context = ""
        self.last_transcribe_seconds = None

    def _payload(self, turn: AsrInput):
        return {
            "audio": np.asarray(turn.pcm, dtype=np.float32),
            "language": None if turn.auto_language else self.language,
            "context": self.context if turn.context is None else turn.context,
        }

    def _restart_worker(self) -> bool:
        """Restore ASR after a native abort without killing the assistant."""
        if self.worker.alive or not self._worker_config:
            return False
        logger.warning("CrispASR ASR worker exited; starting a fresh worker")
        self.worker.close()
        self.worker = CrispASRWorker(**self._worker_config)
        return True

    def __call__(
        self,
        audio_input: Union[np.ndarray, AsrInput, Generator],
        batch_size: int = 1,
        generate_kwargs: Optional[dict] = None,
        **kwargs,
    ):
        def transcribe(audio):
            started = time.monotonic()
            payload = self._payload(audio if isinstance(audio, AsrInput) else AsrInput(audio))
            try:
                text = self.worker.call("transcribe", **payload)
            except RuntimeError:
                if not self._restart_worker():
                    raise
                try:
                    text = self.worker.call("transcribe", **payload)
                except RuntimeError:
                    # The next utterance retries with a fresh worker. Returning
                    # no text keeps one failed barge-in from killing the loop.
                    logger.exception("CrispASR ASR remained unavailable after restart")
                    text = ""
            self.last_transcribe_seconds = time.monotonic() - started
            return {"text": text}

        if isinstance(audio_input, Generator):
            return (transcribe(chunk) for chunk in audio_input if chunk is not None)
        return [transcribe(audio_input)]


class CoherePipelineWrapper(CrispASRPipelineWrapper):
    supports_context_hint = False

    def _payload(self, turn: AsrInput):
        pcm = np.asarray(turn.pcm, dtype=np.float32)
        # Language detection is unreliable below four seconds. Learn must
        # still switch languages independently of the assistant override.
        language = self.language or ("en" if pcm.size < 4 * SAMPLE_RATE else "auto")
        # Keep the complete endpointed turn and add 100 ms of silence per side.
        return {
            "audio": np.pad(pcm, SAMPLE_RATE // 10),
            "language": "auto" if turn.auto_language else language,
            "context": "",
        }


_COHERE_LANGUAGES = {
    "arabic": "ar", "chinese": "zh", "dutch": "nl", "english": "en", "french": "fr",
    "german": "de", "greek": "el", "italian": "it", "japanese": "ja", "korean": "ko",
    "polish": "pl", "portuguese": "pt", "spanish": "es", "vietnamese": "vi",
}


def _cohere_language(language):
    name = (language or "").strip().casefold()
    if name in ("", "auto"):
        return None
    code = _COHERE_LANGUAGES.get(name, name.replace("_", "-").split("-")[0])
    if code not in _COHERE_LANGUAGES.values():
        raise ValueError(f"Cohere Transcribe 2 does not support general.asr_language={language!r}")
    return code


def _load_worker(backend, model_name, language, opts, wrapper, *, cpu_only=False):
    # Native installs from scripts/fetch_crispasr_tts.py use the data directory.
    lib_dir = opts.get("lib_dir")
    if lib_dir is None:
        bundled = CPU_LIB_DIR if cpu_only else DEFAULT_LIB_DIR
        lib_dir = bundled if Path(bundled).is_dir() else f"./data/models/{Path(bundled).name}"
    worker_config = {
        "model_path": model_name,
        "lib_dir": lib_dir,
        "backend": backend,
        "num_threads": int(opts.get("num_threads", 4)),
    }
    if cpu_only:
        worker_config["cpu_only"] = True
    worker = CrispASRWorker(**worker_config)
    return wrapper(worker, language=language, worker_config=worker_config)


def load_asr_model(model_name=None, language=None, **opts):
    return _load_worker("qwen3", model_name or DEFAULT_MODEL_PATH, language, opts, CrispASRPipelineWrapper)


def load_cohere_asr_model(model_name=None, language=None, **opts):
    path = model_name or get_spec(ASR, "cohere").default_model
    return _load_worker("cohere_v2", path, _cohere_language(language), opts, CoherePipelineWrapper)


def load_cohere_nano_asr_model(model_name=None, language=None, **opts):
    return load_cohere_asr_model(model_name or get_spec(ASR, "cohere-nano").default_model, language, **opts)


def load_cohere_nano_cpu_asr_model(model_name=None, language=None, **opts):
    path = model_name or get_spec(ASR, "cohere-nano-cpu").default_model
    return _load_worker(
        "cohere_v2", path, _cohere_language(language), opts, CoherePipelineWrapper, cpu_only=True,
    )
