"""Single source of truth for model backends.

Maps `(domain, backend)` — e.g. `("asr", "qwen")`, `("llm", "none")` — to a
loader and the metadata the rest of the system needs: display name, the
Hugging Face repo to download, an approximate download size and VRAM hint,
the SLM context window, and any extra pip deps. The wizard (dropdowns +
fit badges), the download manager, and `Assistant._load_models` all read
from here so model identity lives in exactly one place.

Deliberately import-light: this module is imported during *setup mode*
(before any model is chosen and before torch/llama are wanted), so it must
not pull in torch or qwen. Loaders are therefore stored as
`"module:function"` dotted-path strings and imported lazily by
`get_loader()` only when a backend is actually loaded.

The `models:` config block selects backends:

    models:
      asr:
        backend: qwen
        model: "Qwen/Qwen3-ASR-1.7B"   # optional; defaults from the registry
      tts:
        backend: qwen
      llm:
        backend: llama                  # llama | none | laya | openai
        model: "./data/models/qwen3.5-9b-mtp/Qwen3.5-9B-UD-Q4_K_XL.gguf"  # or any absolute path
        n_context: 16384

When the block (or a domain within it) is absent, `resolve_models()` falls
back to the default Qwen stack.
"""

import importlib
import logging
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

from utils.prompts import PROMPT_CAPABILITIES

from .llm_cache_config import (
    DEFAULT_LOCAL_CONTEXT,
    validate_kv_cache_type,
    validate_prompt_cache_mib,
)

logger = logging.getLogger(__name__)

# Domains a backend can serve.
ASR = "asr"
TTS = "tts"
LLM = "llm"
DOMAINS = (ASR, TTS, LLM)


@dataclass(frozen=True)
class BackendSpec:
    """Loader pointer + display/download metadata for one (domain, backend).

    `loader` is a `"module:function"` dotted path resolved lazily by
    `get_loader()`; `None` means the backend needs no model load (the no-LLM
    bypass) or isn't implemented yet (placeholder for a later step). `extra`
    holds default keyword options forwarded to the loader.
    """

    domain: str
    backend: str
    display_name: str
    loader: Optional[str] = None
    default_model: Optional[str] = None
    hf_repo: Optional[str] = None
    hf_file: Optional[str] = None  # single-file download (e.g. a .gguf); else full snapshot
    hf_files: tuple = ()  # (repo, filename) pairs downloaded into a directory model path
    hf_allow: tuple = ()  # allow_patterns for a dir snapshot (fetch only these)
    hf_snapshots: tuple = ()  # (repo, allow_patterns, revision) snapshots cached in the HF hub
    download_size_gb: Optional[float] = None
    vram_gb: Optional[float] = None
    ram_gb: Optional[float] = None  # system RAM needed at runtime (CPU backends only)
    n_context: Optional[int] = None
    cpu_ok: bool = False  # runs acceptably without a GPU (CPU stack / no-LLM / remote)
    gpu_only: bool = False  # only available on the GPU image (needs CUDA/flash-attn/llama-cpp)
    deps: tuple = ()
    notes: str = ""
    extra: dict = field(default_factory=dict)
    gated_repo: Optional[str] = None  # HF terms + approved account/token required
    projector_file: Optional[str] = None  # matching vision weights in hf_repo

    @property
    def voice_cloning(self) -> bool:
        """Whether the TTS adapter accepts a reference WAV/transcript pair."""
        return self.domain == TTS and self.backend in {
            "qwen", "qwen-small", "qwen-gguf", "qwen-gguf-small",
            "pocket-tts-onnx", "pocket-tts-pytorch", "pocket-tts-gguf",
            "higgs-gguf", "breeze-tts-2-gguf", "audio8", "audio8-small",
        }

    @property
    def implemented(self) -> bool:
        """True when this backend is usable today.

        Either it has a loader, or it's a deliberate loaderless bypass (the
        no-LLM backend). Not-yet-implemented placeholders (Step 2/6) have
        neither and report False.
        """
        return self.loader is not None or (self.domain, self.backend) in _LOADERLESS_OK


# (domain, backend) -> BackendSpec. The wizard renders dropdowns from this;
# `resolve_models` / `get_loader` index into it.
_REGISTRY: dict[tuple[str, str], BackendSpec] = {}


def _register(spec: BackendSpec) -> None:
    _REGISTRY[(spec.domain, spec.backend)] = spec


# --- ASR --------------------------------------------------------------------
_register(
    BackendSpec(
        domain=TTS,
        backend="audio8",
        gpu_only=True,
        display_name="Audio8 TTS Realistic Air 0.6B (GPU voice clone)",
        loader="core.tts_audio8:load_tts",
        default_model="Edge0/Audio8-TTS-Realistic-Air",
        hf_snapshots=(
            ("Edge0/Audio8-TTS-Realistic-Air", (), "23c305cc013fde378edb459f538317043c993a74"),
        ),
        download_size_gb=1.5,
        vram_gb=3.0,
        deps=("transformers",),
        notes="44.1 kHz Apache-2.0 zero-shot voice clone. Requires an exact "
        "data/voices/<name>.txt transcript beside the reference WAV; sentence-fragment PCM streaming.",
        extra={"revision": "23c305cc013fde378edb459f538317043c993a74"},
    )
)

_register(
    BackendSpec(
        domain=TTS,
        backend="audio8-small",
        gpu_only=True,
        display_name="Audio8 TTS Preview 0.1B (GPU; community license)",
        loader="core.tts_audio8:load_tts",
        default_model="Edge0/Audio8-TTS-Preview-0.1b",
        hf_snapshots=(
            ("Edge0/Audio8-TTS-Preview-0.1b", (), "8c837020ab800498834038363dea06757872afda"),
        ),
        download_size_gb=1.7,
        vram_gb=2.0,
        deps=("transformers",),
        notes="44.1 kHz voice clone; exact reference transcript required. "
        "Audio8 Community License: commercial use by entities with annual revenue of "
        "$2M or more requires a separate license. English and Chinese are the primary languages. "
        "Sentence-fragment PCM streaming.",
        extra={"revision": "8c837020ab800498834038363dea06757872afda"},
    )
)

_register(
    BackendSpec(
        domain=ASR,
        backend="parakeet",
        gpu_only=True,
        display_name="NVIDIA Parakeet TDT 0.6B (GPU)",
        loader="core.asr_parakeet:load_asr_model",
        default_model="nvidia/parakeet-tdt-0.6b-v3",
        hf_repo="nvidia/parakeet-tdt-0.6b-v3",
        download_size_gb=2.5,
        vram_gb=2.5,
        deps=("nemo_toolkit",),
        notes="Multilingual FastConformer-TDT backend. Configured ASR terms use NeMo decoder phrase boosting; "
        "it does not support Qwen-style context prompting.",
    )
)
_register(
    BackendSpec(
        domain=ASR,
        backend="orukeet",
        gpu_only=True,
        display_name="Orukeet 0.6B (GPU)",
        loader="core.asr_orukeet:load_asr_model",
        default_model="oruk/orukeet",
        hf_snapshots=(
            (
                "oruk/orukeet",
                ("orukeet-v0.1.0.nemo",),
                "555136b50265a132d4cea0d35560c26fc4f657ab",
            ),
        ),
        download_size_gb=2.5,
        vram_gb=2.5,
        deps=("nemo_toolkit",),
        notes="Parakeet TDT 0.6B derivative with improved multilingual/accent "
        "benchmarks. Uses the same periodic full-buffer live transcripts as Parakeet; "
        "configured ASR terms use NeMo decoder phrase boosting rather than context prompting. CC BY-SA 4.0 "
        "weights require attribution and share-alike review.",
        extra={
            "checkpoint_file": "orukeet-v0.1.0.nemo",
            "revision": "555136b50265a132d4cea0d35560c26fc4f657ab",
        },
    )
)
_register(
    BackendSpec(
        domain=ASR,
        backend="qwen",
        gpu_only=True,
        display_name="Qwen3 1.7B PyTorch (default GPU)",
        loader="core.asr:load_asr_model",
        default_model="Qwen/Qwen3-ASR-1.7B",
        hf_repo="Qwen/Qwen3-ASR-1.7B",
        download_size_gb=3.5,
        vram_gb=4.0,
        deps=("qwen_asr", "flash_attn"),
        notes="GPU + flash-attention 2. High accuracy; biases on wakeword context.",
    )
)
# Smaller CrispASR CUDA ASR for the matching low-VRAM GGUF stack. It retains
# Qwen's multilingual/context-prompting features at a lower accuracy ceiling.
_register(
    BackendSpec(
        domain=ASR,
        backend="qwen-gguf-small",
        gpu_only=True,
        display_name="Qwen3 0.6B GGUF (GPU)",
        loader="core.asr_crispasr:load_asr_model",
        default_model="./data/models/qwen3-asr-0.6b-q4_k.gguf",
        hf_repo="cstr/qwen3-asr-0.6b-GGUF",
        hf_file="qwen3-asr-0.6b-q4_k.gguf",
        download_size_gb=0.6,
        vram_gb=1.5,
        deps=(),
        notes="Smaller CUDA CrispASR worker. Supports the same context prompting as the 1.7B "
        "GGUF model, with lower accuracy.",
    )
)
_register(
    BackendSpec(
        domain=ASR,
        backend="cohere",
        gpu_only=True,
        display_name="Cohere Transcribe 2 (2B GGUF)",
        loader="core.asr_crispasr:load_cohere_asr_model",
        default_model="./data/models/cohere-transcribe-2-q8_0.gguf",
        hf_repo="cstr/cohere-transcribe-2.0-GGUF",
        hf_file="cohere-transcribe-2-q8_0.gguf",
        download_size_gb=2.3,
        vram_gb=3,
        notes="14 languages including Chinese, Japanese and Korean. No Russian, streaming or context prompts. "
        "Set the ASR language for short commands (default: English).",
    )
)
_register(
    BackendSpec(
        domain=ASR,
        backend="cohere-nano",
        gpu_only=True,
        display_name="Cohere Transcribe 2 Nano (0.45B GGUF, GPU)",
        loader="core.asr_crispasr:load_cohere_nano_asr_model",
        default_model="./data/models/cohere-transcribe-2-nano-q8_0.gguf",
        hf_repo="cstr/cohere-transcribe-2.0-nano-GGUF",
        hf_file="cohere-transcribe-2-nano-q8_0.gguf",
        download_size_gb=0.5,
        vram_gb=1,
        notes="Smaller 14-language model, weaker on mixed-language speech. No Russian, streaming or context prompts. "
        "Set the ASR language for short commands (default: English).",
    )
)
# Both runtimes read the same local Q8_0 file.
_register(
    replace(
        _REGISTRY[ASR, "cohere-nano"],
        backend="cohere-nano-cpu",
        display_name="Cohere Transcribe 2 Nano (0.45B GGUF, CPU)",
        loader="core.asr_crispasr:load_cohere_nano_cpu_asr_model",
        cpu_ok=True,
        gpu_only=False,
        vram_gb=None,
        ram_gb=1.0,
    )
)
# Smaller GPU torch ASR (Qwen3-ASR 0.6B) — lower VRAM than the 1.7B, lower
# accuracy. Same loader/contract as the 1.7B GPU path.
_register(
    BackendSpec(
        domain=ASR,
        backend="qwen-small",
        gpu_only=True,
        display_name="Qwen3 0.6B PyTorch (GPU)",
        loader="core.asr:load_asr_model",
        default_model="Qwen/Qwen3-ASR-0.6B",
        hf_repo="Qwen/Qwen3-ASR-0.6B",
        download_size_gb=1.3,
        vram_gb=2.5,
        deps=("qwen_asr", "flash_attn"),
        notes="GPU + flash-attention 2. Smaller/faster than the 1.7B, lower accuracy.",
    )
)
# CPU-friendly Qwen3-ASR (1.7B int4 ONNX) — the validated, wakeword-reliable
# default for CPU-only stacks. Same wakeword/context biasing seam. Fetch only
# the int4 files (hf_allow)
# to skip the ~8GB fp32 decoder weights and the packaged tars. Model dir holds
# the onnx files + tokenizer; not a standard HF snapshot, so loaded from a path.
# The smaller `qwen-onnx-small` remains available for lower-RAM deployments.
_register(
    BackendSpec(
        domain=ASR,
        backend="qwen-onnx",
        cpu_ok=True,
        display_name="Qwen3 1.7B ONNX (default CPU)",
        loader="core.asr_onnx_qwen17b:load_asr_model",
        default_model="./data/models/qwen3-asr-1.7b-onnx",
        hf_repo="andrewleech/qwen3-asr-1.7b-onnx",  # snapshotted flat into default_model
        hf_allow=(
            "encoder.int4.onnx",
            "decoder_init.int4.onnx",
            "decoder_step.int4.onnx",
            "decoder_weights.int4.data",
            "embed_tokens.bin",
            "tokenizer.json",
            "config.json",
            "preprocessor_config.json",
        ),
        download_size_gb=4.5,  # 1.27 enc + 2.2 dec weights + 0.62 embeds + tokenizer
        vram_gb=0.0,
        ram_gb=4.5,  # all model data resident in system RAM (onnxruntime CPU provider)
        deps=("onnxruntime", "librosa", "tokenizers"),
        notes="CPU Qwen3-ASR 1.7B int4: the CPU-tier default. Accurate, multilingual, "
        "supports wakeword/context biasing (asr_context_hint). No torch. RTF figure "
        "measured on AMD Ryzen 9 7900 + 32GB RAM; much slower on weaker CPUs (e.g. "
        "Mac M2 Air) — prefer qwen-onnx-small there.",
    )
)
# Smaller CPU Qwen3-ASR (0.6B int8 ONNX). ~3x fewer
# params than the 1.7B (autoregressive decoder cost scales with size), so much
# faster per utterance; same Qwen3-ASR chat-template contract, so context/
# wakeword biasing still works (unlike Moonshine). Tradeoff: more prone to
# misspelling/hallucination than the 1.7B on hard audio. Model dir holds
# onnx_models/ + tokenizer.json; loaded from a path.
_register(
    BackendSpec(
        domain=ASR,
        backend="qwen-onnx-small",
        cpu_ok=True,
        display_name="Qwen3 0.6B ONNX (CPU)",
        loader="core.asr_onnx:load_asr_model",
        default_model="./data/models/qwen3-asr-0.6b-onnx",
        hf_repo="Daumee/Qwen3-ASR-0.6B-ONNX-CPU",  # snapshotted flat into default_model (a dir)
        download_size_gb=0.6,
        vram_gb=0.0,
        ram_gb=0.8,
        deps=("onnxruntime", "librosa", "tokenizers"),
        notes="CPU Qwen3-ASR 0.6B. Faster than the 1.7B "
        "but less accurate (misspelling/hallucination source). Still supports "
        "wakeword/context biasing. onnxruntime-only, no torch.",
    )
)
_register(
    BackendSpec(
        domain=ASR,
        backend="parakeet-onnx",
        cpu_ok=True,
        display_name="NVIDIA Parakeet TDT 0.6B v3 ONNX (CPU)",
        loader="core.asr_parakeet_onnx:load_asr_model",
        default_model="./data/models/parakeet-tdt-0.6b-v3-onnx",
        hf_repo="istupakov/parakeet-tdt-0.6b-v3-onnx",
        hf_allow=(
            "config.json",
            "decoder_joint-model.int8.onnx",
            "encoder-model.int8.onnx",
            "nemo128.onnx",
            "vocab.txt",
        ),
        download_size_gb=0.7,
        vram_gb=0.0,
        ram_gb=1.5,
        deps=("onnxruntime", "onnx_asr"),
        notes="CPU-only int8 ONNX export of Parakeet TDT v3 (25 European languages). "
        "Fast greedy TDT decoding through onnx-asr; no phrase/context biasing or live partials.",
    )
)
# Lightweight English CPU ASR for the Economy/Lite presets. Without wakeword
# biasing, acoustic candidates bypass transcript verification by default.
_register(
    BackendSpec(
        domain=ASR,
        backend="moonshine",
        cpu_ok=True,
        display_name="Moonshine Base (CPU)",
        loader="core.asr_tiny:load_asr_model",
        default_model="UsefulSensors/moonshine-base",
        hf_repo="UsefulSensors/moonshine-base",
        download_size_gb=0.2,
        vram_gb=0.0,
        ram_gb=1.0,  # small weights, but torch/transformers runtime overhead dominates
        deps=("transformers",),
        notes="Light CPU ASR (~62M). English-only, no wakeword biasing. More "
        "accurate than tiny; smaller/faster than the 0.6B ONNX.",
    )
)
# Smallest/fastest CPU ASR, for devices too constrained even for Moonshine Base.
_register(
    BackendSpec(
        domain=ASR,
        backend="moonshine-tiny",
        cpu_ok=True,
        display_name="Moonshine Tiny (CPU)",
        loader="core.asr_tiny:load_asr_model",
        default_model="UsefulSensors/moonshine-tiny",
        hf_repo="UsefulSensors/moonshine-tiny",
        download_size_gb=0.1,
        vram_gb=0.0,
        ram_gb=0.8,
        deps=("transformers",),
        notes="Smallest/fastest CPU ASR (~27M) for very constrained devices. "
        "English-only, no wakeword biasing.",
    )
)

# --- TTS --------------------------------------------------------------------
_register(
    BackendSpec(
        domain=TTS,
        backend="qwen",
        gpu_only=True,
        display_name="Qwen3 1.7B PyTorch (default GPU)",
        loader="core.tts:load_tts",
        default_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        hf_repo="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        download_size_gb=3.5,
        vram_gb=4.5,
        deps=("qwen_tts", "flash_attn"),
        notes="Runtime voice cloning from data/voices/<name>.{wav,txt}.",
    )
)

_register(
    BackendSpec(
        domain=TTS,
        backend="qwen-gguf-small",
        gpu_only=True,
        display_name="Qwen3 0.6B GGUF (GPU)",
        loader="core.tts_crispasr:load_tts",
        default_model="./data/models/qwen3-tts-crispasr-0.6b-gguf",
        hf_files=(
            ("cstr/qwen3-tts-0.6b-base-GGUF", "qwen3-tts-12hz-0.6b-base-q8_0.gguf"),
            ("cstr/qwen3-tts-tokenizer-12hz-GGUF", "qwen3-tts-tokenizer-12hz.gguf"),
        ),
        download_size_gb=1.1,
        vram_gb=2.5,
        deps=(),
        notes="Smaller CUDA CrispASR worker with direct PCM streaming and runtime voice cloning. "
        "Lower quality than the 1.7B models, but substantially lower VRAM.",
        extra={"gpu": True},
    )
)

# Qwen3-ASR GGUF through CrispASR's CUDA runtime. The worker-backed adapter
# keeps CrispASR's ggml isolated from other CUDA model runtimes.
_register(
    BackendSpec(
        domain=ASR,
        backend="qwen-gguf",
        gpu_only=True,
        display_name="Qwen3 1.7B GGUF (GPU)",
        loader="core.asr_crispasr:load_asr_model",
        default_model="./data/models/qwen3-asr-1.7b-q4_k.gguf",
        hf_repo="cstr/qwen3-asr-1.7b-GGUF",
        hf_file="qwen3-asr-1.7b-q4_k.gguf",
        download_size_gb=1.5,
        vram_gb=2.0,
        deps=(),
        notes="CUDA CrispASR worker. Q4_K decoder with a Q8 audio tower; supports "
        "context prompting for wakeword biasing. Benchmark before production use.",
    )
)
# Smaller GPU voice-clone TTS (Qwen3-TTS 0.6B Base) — lower VRAM than the 1.7B.
# Same loader/contract as the 1.7B GPU path.
_register(
    BackendSpec(
        domain=TTS,
        backend="qwen-small",
        gpu_only=True,
        display_name="Qwen3 0.6B PyTorch (GPU)",
        loader="core.tts:load_tts",
        default_model="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        hf_repo="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        download_size_gb=1.3,
        vram_gb=2.5,
        deps=("qwen_tts", "flash_attn"),
        notes="Runtime voice cloning from data/voices/<name>.{wav,txt}. Smaller "
        "than the 1.7B, lower VRAM.",
    )
)
# CPU-friendly TTS via ONNX Runtime (no torch), built-in named voices (no
# cloning). Snapshotted flat into a local dir; fetch only the int8 model + voices.
_register(
    BackendSpec(
        domain=TTS,
        backend="kokoro-onnx",
        cpu_ok=True,
        display_name="Kokoro 82M (CPU)",
        loader="core.tts_onnx:load_tts",
        default_model="./data/models/kokoro-82m-onnx",
        hf_repo="onnx-community/Kokoro-82M-v1.0-ONNX",
        hf_allow=("onnx/model.onnx", "voices/*"),  # fp32: clean on all 28 voices (fp16 NaN'd 11)
        download_size_gb=0.34,
        vram_gb=0.0,
        ram_gb=0.4,
        deps=("onnxruntime", "misaki", "wordninja"),
        notes="CPU TTS (fp32 ONNX) + misaki G2P. Built-in named voices, no torch.",
    )
)

# Pocket TTS is a small CPU voice-cloning model.  The maintained ONNX export
# has separate language bundles; fetch only the compact English bundle rather
# than its full ~12 GB multilingual snapshot.
_register(
    BackendSpec(
        domain=TTS,
        backend="pocket-tts-onnx",
        cpu_ok=True,
        display_name="Pocket TTS ONNX (CPU voice clone)",
        loader="core.tts_pocket_onnx:load_tts",
        default_model="./data/models/pocket-tts-onnx",
        hf_repo="KevinAHM/pocket-tts-onnx",
        hf_allow=(
            "pocket_tts_onnx.py",
            "onnx/english_2026-04/*",
        ),
        download_size_gb=0.25,
        vram_gb=0.0,
        ram_gb=0.7,
        deps=("onnxruntime", "sentencepiece", "scipy"),
        notes="CPU INT8 ONNX export. One-shot voice cloning from "
        "data/voices/<name>.wav; the accompanying transcript is validated but "
        "Pocket TTS conditions on audio only.",
    )
)

# Kyutai Pocket TTS runtime with pinned public mirror of the cloning weights.
_register(
    BackendSpec(
        domain=TTS,
        backend="pocket-tts-pytorch",
        cpu_ok=True,
        display_name="Pocket TTS PyTorch (CPU/GPU voice clone)",
        loader="core.tts_pocket:load_tts",
        default_model="lookbe/pocket-tts-6l",
        hf_snapshots=(
            (
                "lookbe/pocket-tts-6l",
                ("english/model.safetensors", "english/tokenizer.model"),
                "eda74b8dfa99876b660e95088fbf30f8af6e1f44",
            ),
        ),
        download_size_gb=0.5,
        vram_gb=1.0,
        ram_gb=1.5,
        deps=("pocket_tts", "tokenizers"),
        notes="Kyutai PyTorch CPU/GPU backend with native PCM streaming; multilingual cloning weights use a "
        "pinned third-party public mirror, no Hugging Face login required.",
    )
)

# Pocket TTS through CrispASR's CUDA GGUF runtime. Unlike the Qwen GGUF
# backends, Pocket embeds its tokenizer and Mimi codec in one model file.
_register(
    BackendSpec(
        domain=TTS,
        backend="pocket-tts-gguf",
        gpu_only=True,
        display_name="Pocket TTS Q8_0 GGUF (GPU voice clone)",
        loader="core.tts_crispasr:load_tts",
        default_model="./data/models/pocket-tts-gguf/pocket-tts-english-q8_0.gguf",
        hf_repo="cstr/pocket-tts-GGUF",
        hf_file="pocket-tts-english-q8_0.gguf",
        download_size_gb=0.13,
        vram_gb=1.0,
        deps=(),
        notes="CUDA CrispASR Pocket TTS. English-only one-shot voice cloning from "
        "data/voices/<name>.wav; the GGUF embeds its tokenizer and audio codec.",
        extra={"gpu": True, "backend": "pocket-tts"},
    )
)

_register(
    BackendSpec(
        domain=TTS,
        backend="higgs-gguf",
        gpu_only=True,
        display_name="Higgs TTS 3 Q4_K GGUF (GPU)",
        loader="core.tts_higgs:load_tts",
        default_model="./data/models/higgs-tts-v3-q4",
        hf_files=(
            ("liampetti/HiggsTTS3.gguf", "higgs-v3-tts-q4_k.gguf"),
            ("liampetti/HiggsTTS3.gguf", "higgs_tts_v3_tokenizer.json"),
        ),
        download_size_gb=2.9,
        vram_gb=6.5,
        deps=(),
        notes="CUDA Higgs TTS 3 voice clone with emotion, style, SFX, and prosody "
        "control tokens. Research/non-commercial license; requires the GPU image's isolated native "
        "runtime, Boson AI attribution, and consent for every voice reference.",
        extra={"max_actions": 256},
    )
)

_register(
    BackendSpec(
        domain=TTS,
        backend="breeze-tts-2-gguf",
        gpu_only=True,
        display_name="Breeze TTS 2 Q4_K GGUF (GPU voice clone)",
        loader="core.tts_crispasr:load_tts",
        default_model="./data/models/breeze-tts-2-q4",
        hf_files=(
            ("cstr/breeze-tts-2-GGUF", "breeze-tts-2-q4_k.gguf"),
            ("cstr/qwen3-tts-tokenizer-12hz-GGUF", "qwen3-tts-tokenizer-12hz.gguf"),
        ),
        download_size_gb=2.3,
        vram_gb=5.0,
        deps=(),
        notes="CUDA CrispASR Breeze TTS 2 voice clone with documented English "
        "audio tags for vocal actions and non-speech sounds. Research/non-commercial weights; "
        "requires the GPU image's CrispASR runtime and consent for every voice reference.",
        extra={"gpu": True, "backend": "bt2-tts"},
    )
)

_register(
    BackendSpec(
        domain=TTS,
        backend="qwen-gguf",
        gpu_only=True,
        display_name="Qwen3 1.7B GGUF (GPU)",
        loader="core.tts_crispasr:load_tts",
        default_model="./data/models/qwen3-tts-crispasr-gguf",
        hf_files=(
            ("cstr/qwen3-tts-1.7b-base-GGUF", "qwen3-tts-12hz-1.7b-base-f16.gguf"),
            ("cstr/qwen3-tts-tokenizer-12hz-GGUF", "qwen3-tts-tokenizer-12hz.gguf"),
        ),
        download_size_gb=3.6,
        vram_gb=5.0,
        deps=(),
        notes="CUDA CrispASR worker with direct PCM streaming and runtime voice cloning from "
        "data/voices/<name>.{wav,txt}. Benchmark before production use.",
        extra={"gpu": True},
    )
)

# --- LLM --------------------------------------------------------------------
_register(
    BackendSpec(
        domain=LLM,
        backend="llama",
        gpu_only=True,
        display_name="Qwen3.5 9B MTP (local)",
        loader="core.slm:load_slm",
        # A dedicated directory prevents cache collisions with the non-MTP model.
        default_model="./data/models/qwen3.5-9b-mtp/Qwen3.5-9B-UD-Q4_K_XL.gguf",
        hf_repo="unsloth/Qwen3.5-9B-MTP-GGUF",
        projector_file="mmproj-BF16.gguf",
        hf_file="Qwen3.5-9B-UD-Q4_K_XL.gguf",  # Unsloth Dynamic 2.0 — ~Q5 quality, smaller
        download_size_gb=6.0,
        vram_gb=7.5,
        n_context=DEFAULT_LOCAL_CONTEXT,
        deps=(),
        notes="Grammar-constrained agent loop. MTP speculative decoding is on by default.",
        extra={"mtp": True},
    )
)
# Alternative local SLM: Gemma 4 12B (QAT Q4). It uses the same bundled
# llama-server/OpenAI-compatible path as Qwen, without MTP speculation, and
# needs more VRAM than Qwen3.5 9B.
_register(
    BackendSpec(
        domain=LLM,
        backend="gemma",
        gpu_only=True,
        display_name="Gemma 4 12B QAT (local)",
        loader="core.slm:load_slm",
        default_model="./data/models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        hf_repo="unsloth/gemma-4-12B-it-qat-GGUF",
        projector_file="mmproj-BF16.gguf",
        hf_file="gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",  # QAT Q4 — ~Q5 quality at Q4 size
        download_size_gb=6.72,
        vram_gb=8.0,
        n_context=DEFAULT_LOCAL_CONTEXT,
        deps=(),
        extra={"mtp": False},
        notes="Grammar-constrained agent loop. Alternative full-tier SLM (Gemma 4).",
    )
)
# Ornith uses the Qwen3.5 architecture and bundled chat template, so it shares
# the local llama-server path. Its GGUF ships an MTP draft head, so speculation
# is on by default like the Qwen3.5-9B MTP model.
_register(
    BackendSpec(
        domain=LLM,
        backend="ornith",
        gpu_only=True,
        display_name="Ornith 1.5 9B Q4 (local)",
        loader="core.slm:load_slm",
        default_model="./data/models/Ornith-1.5-9B-Q4_K_M.gguf",
        hf_repo="ornith-ai/Ornith-1.5-9B-GGUF",
        projector_file="mmproj-Ornith-1.5-9B-BF16.gguf",
        hf_file="Ornith-1.5-9B-Q4_K_M.gguf",
        download_size_gb=5.8,
        vram_gb=7.5,
        n_context=DEFAULT_LOCAL_CONTEXT,
        deps=(),
        extra={"mtp": True},
        notes="Grammar-constrained agent loop. Alternative full-tier local SLM (MIT).",
    )
)
_register(
    BackendSpec(
        domain=LLM,
        backend="qwen27b",
        gpu_only=True,
        display_name="Qwen3.8 27B IQ4_XS (local)",
        loader="core.slm:load_slm",
        default_model="./data/models/Qwen3.8-27B-UD-IQ4_XS.gguf",
        hf_repo="unsloth/Qwen3.8-27B-GGUF",
        projector_file="mmproj-BF16.gguf",
        hf_file="Qwen3.8-27B-UD-IQ4_XS.gguf",
        download_size_gb=14.3,
        vram_gb=22.0,
        n_context=DEFAULT_LOCAL_CONTEXT,
        deps=(),
        extra={"mtp": True},
        notes="Qwen3.8 27B can pair with Orukeet and Pocket TTS on a 24 GB GPU. The full Qwen speech stack "
        "targets 32 GB. The GGUF ships an MTP draft head (qwen35.nextn_predict_layers = 1).",
    )
)
_QWEN4_FIRST_SHARD = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
_register(
    BackendSpec(
        domain=LLM,
        backend="qwen4",
        gpu_only=True,
        display_name="Qwen4 35B-A3B Q4 (local)",
        loader="core.slm:load_slm",
        default_model="./data/models/Qwen4-35B-A3B-GGUF",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        projector_file="mmproj-BF16.gguf",
        hf_files=(
            ("unsloth/Qwen4-35B-A3B-GGUF", _QWEN4_FIRST_SHARD),
            ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
        ),
        download_size_gb=36.2,
        # llama.cpp fits layers and experts into the VRAM left by ASR/TTS.
        # Do not use the full-offload footprint as a preflight minimum.
        n_context=DEFAULT_LOCAL_CONTEXT,
        extra={"model_file": _QWEN4_FIRST_SHARD, "mtp": True},
        notes="36.2 GB across two GGUF shards. llama.cpp fits the model to available VRAM and "
        "can offload weights to system RAM. Expect slower inference with CPU offload.",
    )
)
_register(
    BackendSpec(
        domain=LLM,
        backend="none",
        cpu_ok=True,
        display_name="None (regex-only commands)",
        loader=None,
        notes="No language model. Regex fast-path only; everything else gets a "
        "spoken 'basic commands only' fallback.",
    )
)
_register(
    BackendSpec(
        domain=LLM,
        backend="laya",
        cpu_ok=True,
        display_name="Laya semantic commands (CPU)",
        loader="core.laya:load_laya",
        default_model="./data/models/laya",
        hf_repo="convaiinnovations/laya",
        hf_allow=(
            "rl_agent_config.json",
            "model.safetensors",
            "tokenizer/*",
            "encoder/*",
        ),
        download_size_gb=0.81,
        ram_gb=2.0,
        deps=("laya",),
        notes="Local two-pass semantic command routing after regex misses. It does not generate "
        "conversation or arbitrary tool arguments.",
        extra={"confidence_threshold": 0.90},
    )
)
# Advanced remote backend — any OpenAI-compatible chat endpoint.
_register(
    BackendSpec(
        domain=LLM,
        backend="openai",
        cpu_ok=True,
        display_name="OpenAI-compatible endpoint (advanced)",
        loader="core.llm_openai:load_openai",
        deps=("openai", "httpx"),
        notes="Remote HTTP LLM (llama.cpp server / vLLM / Ollama / hosted) with optional local fallbacks.",
    )
)


# Backends that are functional even though they have no loader.
_LOADERLESS_OK = {(LLM, "none")}


def get_spec(domain: str, backend: str) -> BackendSpec:
    """Return the BackendSpec for a (domain, backend) or raise ValueError."""
    try:
        return _REGISTRY[(domain, backend)]
    except KeyError:
        known = sorted(b for (d, b) in _REGISTRY if d == domain)
        raise ValueError(
            f"Unknown {domain} backend {backend!r}; known: {', '.join(known)}"
        ) from None


def list_backends(domain: str) -> list[BackendSpec]:
    """All registered specs for a domain (for the wizard's dropdowns)."""
    order = {
        ASR: (
            "parakeet",
            "orukeet",
            "qwen-gguf",
            "qwen-gguf-small",
            "cohere",
            "cohere-nano",
            "cohere-nano-cpu",
            "qwen-onnx",
            "qwen-onnx-small",
            "parakeet-onnx",
            "qwen",
            "qwen-small",
            "moonshine",
            "moonshine-tiny",
        ),
        TTS: (
            "higgs-gguf",
            "breeze-tts-2-gguf",
            "qwen-gguf",
            "qwen-gguf-small",
            "pocket-tts-pytorch",
            "audio8",
            "audio8-small",
            "pocket-tts-gguf",
            "qwen",
            "qwen-small",
            "kokoro-onnx",
            "pocket-tts-onnx",
        ),
    }.get(domain, ())
    rank = {backend: index for index, backend in enumerate(order)}
    return sorted(
        (spec for (d, _b), spec in _REGISTRY.items() if d == domain),
        key=lambda spec: rank.get(spec.backend, len(rank)),
    )


def variant() -> str:
    """The image variant: 'gpu' (default) or 'cpu' (the slim no-torch image).

    Set by the Dockerfiles via FULLOCH_VARIANT. The CPU image has no CUDA /
    flash-attn / llama-cpp, so it can't offer `gpu_only` backends.
    """
    v = os.environ.get("FULLOCH_VARIANT", "gpu").strip().lower()
    return v if v in ("gpu", "cpu") else "gpu"


def is_offerable(spec: BackendSpec, var: Optional[str] = None) -> bool:
    """Whether the wizard should offer this backend on the running image."""
    var = var or variant()
    return spec.implemented and (not spec.gpu_only or var == "gpu")


def get_loader(domain: str, backend: str) -> Callable:
    """Resolve and import the loader callable for a (domain, backend).

    Raises ValueError if the backend is unknown or has no loader (e.g. the
    no-LLM bypass, or a not-yet-implemented placeholder). The import is lazy
    so setup mode never pulls in torch/llama.
    """
    spec = get_spec(domain, backend)
    if spec.loader is None:
        if (domain, backend) in _LOADERLESS_OK:
            raise ValueError(f"{domain} backend {backend!r} has no loader by design")
        raise ValueError(f"{domain} backend {backend!r} is not implemented yet")
    module_path, _, func_name = spec.loader.partition(":")
    module = importlib.import_module(module_path)
    return getattr(module, func_name)


def get_module(domain: str, backend: str):
    """Import and return the module implementing a (domain, backend).

    Backends in the same domain expose the same surface (e.g. every TTS
    module has `load_*`/`set_voice`/`speak_stream`/...), so `_load_models`
    pulls all the per-domain functions from this one module — swapping the
    backend swaps the implementation without touching the orchestrator.
    """
    spec = get_spec(domain, backend)
    if spec.loader is None:
        raise ValueError(f"{domain} backend {backend!r} has no module")
    module_path = spec.loader.partition(":")[0]
    return importlib.import_module(module_path)


# Defaults used when `models:` is absent. Tier presets explicitly select their
# CPU or GPU backends; an absent models block uses the GPU PyTorch Qwen stack.
_DEFAULT_BACKENDS = {ASR: "qwen", TTS: "qwen", LLM: "llama"}


TTS_MODEL_LANGUAGES = {
    "pocket-tts-onnx": {
        "english": "english_2026-04", "french": "french_24l", "german": "german", "italian": "italian",
        "portuguese": "portuguese", "spanish": "spanish",
    },
    "pocket-tts-pytorch": {
        "english": "english", "french": "french", "german": "german",
        "italian": "italian", "portuguese": "portuguese", "spanish": "spanish",
        "dutch": "dutch", "chinese": "chinese", "hindi": "hindi",
        "egyptian": "egyptian", "wolof": "wolof",
    },
}


def pocket_pytorch_snapshots(language: str) -> tuple:
    if language not in TTS_MODEL_LANGUAGES["pocket-tts-pytorch"].values():
        raise ValueError(f"Unsupported Pocket TTS language {language!r}")
    path = "alt/hindi" if language == "hindi" else language
    tokenizer = "tokenizer.json" if language in {"egyptian", "wolof"} else "tokenizer.model"
    return (("lookbe/pocket-tts-6l",
             (f"{path}/model.safetensors", f"{path}/{tokenizer}"),
             "eda74b8dfa99876b660e95088fbf30f8af6e1f44"),)


def _resolve_fallbacks(backend: str, options: dict) -> dict:
    """Resolve only the fixed, lower-priority tiers. Never inherit endpoint options."""
    if not isinstance(options, dict) or options.keys() - {"local", "laya"}:
        raise ValueError("models.llm.fallbacks must be an object with local and/or laya")
    if backend in {"laya", "none"}:
        raise ValueError("models.llm.fallbacks requires an external or local language model")
    tiers = {}
    if "local" in options:
        local = options["local"]
        if backend != "openai" or local not in ("qwen", "gemma", "ornith", "qwen27b", "qwen4"):
            raise ValueError("models.llm.fallbacks.local requires an external primary and a local preset")
        tiers["local"] = resolve_models({LLM: {"backend": "local", "local_model": local}})[LLM]
    if not isinstance(options.get("laya", False), bool):
        raise ValueError("models.llm.fallbacks.laya must be true or false")
    if options.get("laya"):
        tiers["laya"] = resolve_models({LLM: {"backend": "laya"}})[LLM]
    return tiers


def _resolve_priority(block: dict) -> dict:
    """Keep the first enabled backend as the primary for existing consumers."""
    entries = block["priority"]
    if len(block) != 1 or not isinstance(entries, list) or len(entries) > 32:
        raise ValueError("models.llm.priority must be a list of up to 32 entries, without other llm settings")
    seen = set()
    tiers = []
    has_local = False
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or {"priority", "fallbacks", "api_key", "endpoint_id", "bundled"} & entry.keys():
            raise ValueError("Invalid priority entry: use separate credentials and a flat list")
        options = entry.copy()
        key = options.pop("id", None)
        name = options.pop("name", "")
        enabled = options.pop("enabled", True)
        interval = options.pop("health_interval", 30)
        capability = options.pop("capability", "compact")
        if capability not in PROMPT_CAPABILITIES:
            raise ValueError(f"Capability must be compact or capable for {key}")
        if type(interval) is not int or not 10 <= interval <= 3600:
            raise ValueError("Health check interval must be between 10 and 3600 seconds")
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", key) or key in seen:
            raise ValueError("Each model needs a unique id (letters, numbers, underscores or hyphens)")
        seen.add(key)
        if not isinstance(name, str) or not isinstance(enabled, bool):
            raise ValueError("Invalid priority model name or enabled flag")
        backend = options.get("backend")
        if not isinstance(backend, str) or backend == "none":
            raise ValueError("Choose an AI backend, or leave priority empty for fast commands only")
        if "model" in options and not isinstance(options["model"], str):
            raise ValueError("Model must be a string")
        for option in ("generation_timeout", "connect_timeout", "read_timeout", "n_context"):
            value = options.get(option, 1)
            if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    or (option == "n_context" and not isinstance(value, int))):
                raise ValueError(f"Invalid {option} for {key}")
        if backend in ("external", "openai"):
            url = options.get("base_url")
            parsed = urlsplit(url if isinstance(url, str) else "")
            if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                    or parsed.query or parsed.fragment or parsed.port == 0 or any(c.isspace() for c in url)):
                raise ValueError(f"{key} needs an HTTP(S) API address without credentials, query or fragment")
        elif backend == "laya":
            if index != len(entries) - 1:
                raise ValueError("Laya must be the final priority entry")
            threshold = options.get("confidence_threshold", 0.9)
            if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
                raise ValueError("Laya confidence_threshold must be between 0 and 1")
        else:
            if has_local:
                raise ValueError("Only one local language model can be loaded")
            has_local = True
            if not isinstance(options.get("local_model", ""), str):
                raise ValueError("local_model must be a string")
            if options.get("local_model") == "custom" and not options.get("model", "").lower().endswith(".gguf"):
                raise ValueError("A custom local model must be a .gguf file")
        tier = resolve_models({LLM: options})[LLM]
        tiers.append(dict(tier, id=key, name=name.strip(), enabled=enabled,
                          health_interval=interval, capability=capability))
    primary = next((t for t in tiers if t["enabled"]), None)
    if primary is None:
        primary = resolve_models({LLM: {"backend": "none"}})[LLM]
    return dict(primary, priority=tiers)


def language_models(primary: dict):
    if "priority" in primary:
        yield from (t for t in primary["priority"] if t["enabled"])
    else:
        yield primary
        yield from primary.get("fallbacks", {}).values()


def selected_models(resolved: dict):
    """Include warm fallbacks in installation, compatibility and resource checks."""
    for domain in DOMAINS:
        if domain == LLM:
            for cfg in language_models(resolved[domain]):
                yield LLM, cfg
        else:
            yield domain, resolved[domain]


def resolve_models(config_models: Optional[dict], tts_language: Optional[str] = None) -> dict:
    """Resolve a `models:` config block into a fully-defaulted spec per domain.

    Returns `{domain: {"backend", "model", "n_context", "spec", "opts"}}`.
    A missing block, or a missing domain within it, falls back to the default
    GPU PyTorch Qwen stack. `model` defaults
    to the registry's `default_model`; `n_context` (LLM only) to the registry
    metadata. Unknown extra keys in a domain block are passed through as
    `opts` for the loader.
    """
    config_models = config_models or {}
    resolved: dict = {}
    for domain in DOMAINS:
        block = dict(config_models.get(domain) or {})
        if domain == LLM and "priority" in block:
            resolved[domain] = _resolve_priority(block)
            continue
        backend = block.pop("backend", None) or _DEFAULT_BACKENDS[domain]
        projector_download = None
        capability = "compact"
        if domain == LLM:
            # Public config deliberately exposes only local/external. Keep the
            # old implementation names readable so existing installs continue
            # to boot after upgrading.
            if backend == "local":
                local_model = block.pop("local_model", "qwen")
                if local_model in {"qwen", "qwen-mtp"}:
                    backend = "llama"
                elif local_model in {"gemma", "ornith", "qwen27b", "qwen4"}:
                    backend = local_model
                elif local_model == "custom":
                    backend = "llama"
                else:
                    raise ValueError(
                        f"Unknown local LLM model {local_model!r}; choose qwen, gemma, ornith, qwen27b, qwen4, or custom"
                    )
            elif backend == "external":
                backend = "openai"
            for option in ("mtp", "flash_attn", "vision", "vision_on_cpu"):
                if option in block and not isinstance(block[option], bool):
                    raise ValueError(f"models.llm.{option} must be true or false")
            if "vision_projector" in block and (
                not isinstance(block["vision_projector"], str) or not block["vision_projector"].strip()
            ):
                raise ValueError("models.llm.vision_projector must be a nonempty local path")
            if "prompt_cache_mib" in block:
                validate_prompt_cache_mib(block["prompt_cache_mib"])
            if "kv_cache_type" in block:
                validate_kv_cache_type(block["kv_cache_type"])
            if "capability" in block:
                if block["capability"] not in PROMPT_CAPABILITIES:
                    raise ValueError("models.llm.capability must be compact or capable")
                capability = block.pop("capability")
        spec = get_spec(domain, backend)
        model = block.pop("model", None) or spec.default_model
        opts = dict(spec.extra)
        n_context = block.pop("n_context", None) or spec.n_context
        opts.update(block)  # Explicit config overrides registry loader defaults.
        if domain == LLM:
            if backend == "llama" and model != spec.default_model and "mtp" not in block:
                # A custom GGUF may lack the MTP draft head; keep it opt-in there.
                opts["mtp"] = False
            vision = opts.pop("vision", backend == "openai")
            projector = opts.pop("vision_projector", None)
            vision_on_cpu = opts.pop("vision_on_cpu", False)
            if backend == "openai":
                opts["vision"] = vision
            elif vision and spec.loader == "core.slm:load_slm":
                # Only download a matching projector for a known checkpoint.
                # Split bundles already enforce the preset's exact shard names.
                if not projector and spec.projector_file and (
                    spec.hf_files or os.path.abspath(model) == os.path.abspath(spec.default_model)
                ):
                    path = Path("data/models/vision") / backend / spec.projector_file
                    projector = str(path)
                    projector_download = (spec.hf_repo, path)
                if projector:
                    opts.update(vision_projector=str(Path(projector).expanduser()), vision_on_cpu=vision_on_cpu)
        if domain == TTS and backend in TTS_MODEL_LANGUAGES:
            language = tts_language or "english"
            if language not in TTS_MODEL_LANGUAGES[backend]:
                raise ValueError(f"Unsupported TTS language {language!r} for {backend}")
            opts["language"] = TTS_MODEL_LANGUAGES[backend][language]
            if backend == "pocket-tts-pytorch" and "language_models" in opts:
                overrides = opts["language_models"]
                if not isinstance(overrides, dict):
                    raise ValueError("models.tts.language_models must be a mapping")
                for key, entry in overrides.items():
                    if (key not in TTS_MODEL_LANGUAGES[backend].values()
                            or not isinstance(entry, dict)
                            or set(entry) != {"config", "weights", "tokenizer"}
                            or not all(isinstance(path, str) and path.strip() for path in entry.values())):
                        raise ValueError(f"Invalid Pocket TTS language override {key!r}: expected config, weights and tokenizer local paths")
        resolved[domain] = {
            "backend": backend,
            "model": model,
            "n_context": n_context,
            "spec": spec,
            "opts": opts,  # registry defaults + leftover config keys forwarded to the loader
        }
        if domain == LLM:
            resolved[domain]["capability"] = capability
        if projector_download:
            resolved[domain]["projector_download"] = projector_download
        if domain == LLM and "fallbacks" in opts:
            resolved[domain]["fallbacks"] = _resolve_fallbacks(backend, opts.pop("fallbacks"))
    return resolved
