"""Run in the CPU Docker image, without pytest stubs or model downloads."""

import importlib
from importlib.util import find_spec
from queue import Queue

import numpy as np
import torch


def main():
    assert torch.version.cuda is None, "expected CPU-only PyTorch"
    for dependency in ("qwen_asr", "qwen_tts", "flash_attn", "llama_cpp"):
        assert find_spec(dependency) is None, f"unexpected GPU dependency: {dependency}"

    for dependency in ("librosa", "onnxruntime", "transformers"):
        importlib.import_module(dependency)

    app = importlib.import_module("app")
    assert callable(app.main)
    for name in ("core.tts_onnx", "core.tts_pocket_onnx", "core.slm"):
        importlib.import_module(name)

    audio = np.zeros(160, dtype=np.float32)
    for name in ("asr_tiny", "asr_onnx", "asr_onnx_qwen17b", "asr_parakeet_onnx"):
        backend = importlib.import_module(f"core.{name}")
        pending = Queue()
        pending.put((audio, 1.0))
        pending.put(None)
        frames = list(backend.stream_generator(pending))
        assert len(frames) == 1 and frames[0] is audio, name
    print("CPU application and speech backend imports passed")


if __name__ == "__main__":
    main()
