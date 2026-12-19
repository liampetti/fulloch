# Model Sources and Licenses

Fulloch downloads model assets during setup. The selected backend determines which sources are used; gated assets are marked below.

Speech recognition (ASR) controls what Fulloch can transcribe; text to speech
(TTS) controls what it can read aloud. These are separate from intent languages.
Setting a speech language does not translate text. The tables below describe
the configured language packs or published model coverage; not every language
has been independently tested in every Fulloch runtime.

## Speech Recognition

- Qwen3-ASR PyTorch: [1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) and [0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B).
- Qwen3-ASR ONNX: [1.7B](https://huggingface.co/andrewleech/qwen3-asr-1.7b-onnx) and [0.6B](https://huggingface.co/Daumee/Qwen3-ASR-0.6B-ONNX-CPU).
- Qwen3-ASR GGUF: [1.7B](https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF) and [0.6B](https://huggingface.co/cstr/qwen3-asr-0.6b-GGUF).
- Cohere Transcribe 2: [2.15B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Nano 0.45B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache-2.0). The Q8_0 conversions for [2B](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) and [Nano](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) require CrispASR v0.8.58 or newer. Both images include v0.8.61.
- Parakeet TDT 0.6B v3: [NeMo/GPU](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) and [ONNX/CPU](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) (CC BY 4.0).
- Orukeet 0.6B: [oruk/orukeet](https://huggingface.co/oruk/orukeet), using the pinned `orukeet-v0.1.0.nemo` checkpoint (CC BY-SA 4.0).
- Moonshine: [Base](https://huggingface.co/UsefulSensors/moonshine-base) and [Tiny](https://huggingface.co/UsefulSensors/moonshine-tiny).

### ASR languages

| Model in Fulloch | Runtime | Speech input languages |
| --- | --- | --- |
| Qwen3-ASR 1.7B and 0.6B | CPU: ONNX. GPU: PyTorch or GGUF. | Arabic, Cantonese, Chinese, Czech, Danish, Dutch, English, Filipino, Finnish, French, German, Greek, Hindi, Hungarian, Indonesian, Italian, Japanese, Korean, Macedonian, Malay, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Swedish, Thai, Turkish, Vietnamese. Qwen also documents [22 Chinese dialects](https://huggingface.co/Qwen/Qwen3-ASR-1.7B#released-models-description-and-download). |
| Parakeet TDT 0.6B v3 and Orukeet 0.6B | CPU: Parakeet ONNX. GPU: both via NeMo. | Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, Ukrainian. |
| Cohere Transcribe 2 and Nano | GPU; Nano also on CPU (CrispASR GGUF) | Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese. |
| Moonshine Base and Tiny | CPU | English. |

`general.asr_language` in [`data/config.example.yml`](data/config.example.yml)
is an optional language hint where the selected recognition backend supports it.

Select `cohere` (2.15 GiB download, about 3 GB VRAM) or `cohere-nano`
(0.47 GiB, about 1 GB VRAM) under Speech-to-text. For CPU-only inference
select `cohere-nano-cpu` in either image. It reuses the Nano file, defaults
to four threads and uses about 1 GiB RAM for the worker. Native Linux installs
can fetch the CPU runtime with `python scripts/fetch_crispasr_tts.py --runtime-only`.

Both models transcribe complete
turns without context prompts. The larger model handles mixed-language speech better.
For commands under four seconds, Cohere defaults to English because language
detection is less reliable on short clips. Set `general.asr_language` to a
supported name or code (for example, `French` or `fr`) to lock the language
for all assistant turns. Longer turns otherwise use automatic detection.
Learn always uses automatic detection and offers languages supported by both
speech models. Russian is unavailable with either Cohere model.

## Wakeword

- **Atticus v0.9** (default): a standalone openWakeWord classifier at
  `data/models/wakeword/atticus_v0.9.onnx` (SHA-256
  `56bc0b316c2680beac253f99d76c169686834c3e2d8ea5caff4096f48f3ee78c`).
  Both Docker images seed the model into the persistent data volume without
  overwriting an existing file. The openWakeWord runtime is
  [Apache-2.0](https://github.com/dscripka/openWakeWord/blob/main/LICENSE).
  See [wakeword verification](TECHNICAL_DETAILS.md#wakeword-verification) for
  the default ASR policies and configuration overrides.
- Alexa and Hey Jarvis: official unmodified `alexa_v0.1.onnx` and
  `hey_jarvis_v0.1.onnx` classifiers from the openWakeWord v0.5.1 release below,
  bundled in `third_party/openwakeword-models/` for native and Docker use.
  **CC BY-NC-SA 4.0 (non-commercial)**, separate from the application license.
  Selectable alongside Atticus in the wizard and Settings. They run
  locally and need no runtime model download or voice-service connection.
- Feature extractors: Fulloch images and this repository include the unmodified
  `embedding_model` and `melspectrogram` ONNX/TFLite files from
  [openWakeWord v0.5.1](https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1).
  They are pre-trained models licensed under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not
  Fulloch's MIT license, and may be used only subject to that license. Their
  attribution, source, and SHA-256 checksums are in
  [`third_party/openwakeword-models/NOTICE.md`](third_party/openwakeword-models/NOTICE.md).

## Text to Speech

- Audio8 TTS Realistic Air: [Edge0/Audio8-TTS-Realistic-Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air), a CUDA voice-cloning backend (Apache-2.0). Its pinned Transformers implementation emits complete sentence fragments rather than native live audio frames.
- Audio8 TTS Preview 0.1B: [Edge0/Audio8-TTS-Preview-0.1b](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b), a CUDA voice-cloning backend. Its [Audio8 Community License v1.0](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b/blob/8c837020ab800498834038363dea06757872afda/LICENSE) permits non-commercial use and commercial use by entities with annual revenue below US$2 million; entities at or above that threshold need a separate written commercial license. Downloading or using the model is subject to its license, including consent and attribution requirements. Like Realistic Air, this Transformers backend emits complete sentence fragments, not live audio frames.
- Qwen3-TTS PyTorch: [1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) and [0.6B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base).
- Qwen3-TTS GGUF: [1.7B](https://huggingface.co/cstr/qwen3-tts-1.7b-base-GGUF), [0.6B](https://huggingface.co/cstr/qwen3-tts-0.6b-base-GGUF), and [tokenizer](https://huggingface.co/cstr/qwen3-tts-tokenizer-12hz-GGUF).
- Kokoro: [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX).
- Pocket TTS ONNX: [KevinAHM/pocket-tts-onnx](https://huggingface.co/KevinAHM/pocket-tts-onnx), using the selected language's INT8 bundle for CPU one-shot voice cloning (English by default; CC-BY-4.0 model, Apache-2.0 wrapper code).
- Pocket TTS PyTorch: Kyutai's CPU/GPU voice-cloning runtime with native PCM streaming, using the [ungated pinned lookbe collection](https://huggingface.co/lookbe/pocket-tts-6l). Premium's default; no Hugging Face account or token required. See provenance and consent below.
- Pocket TTS GGUF: [cstr/pocket-tts-GGUF](https://huggingface.co/cstr/pocket-tts-GGUF), using the English Q8_0 voice-cloning build for GPU use through CrispASR (CC-BY-4.0).
- Higgs TTS 3: [Fulloch mirror](https://huggingface.co/liampetti/HiggsTTS3.gguf), using `higgs-v3-tts-q4_k.gguf` and `higgs_tts_v3_tokenizer.json`. The mirror preserves provenance from the [original GGUF conversion](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf) and is derived from [Boson AI's Higgs TTS 3](https://huggingface.co/bosonai/higgs-tts-3-4b).
- Breeze TTS 2: [cstr/breeze-tts-2-GGUF](https://huggingface.co/cstr/breeze-tts-2-GGUF), using `breeze-tts-2-q4_k.gguf` with the [Qwen3 TTS 12 Hz tokenizer](https://huggingface.co/cstr/qwen3-tts-tokenizer-12hz-GGUF). It runs through the GPU CrispASR `bt2-tts` backend and supports Breeze's documented English audio tags.

### TTS languages

| Model in Fulloch | Runtime | Speech output languages |
| --- | --- | --- |
| Qwen3-TTS 1.7B and 0.6B Base | GPU: PyTorch or GGUF. | Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian, Spanish. |
| Kokoro ONNX | CPU | English, with American and British voices. Fulloch uses an English text frontend. |
| Pocket TTS ONNX | CPU | English, French, German, Italian, Portuguese, Spanish. |
| Pocket TTS PyTorch | CPU or GPU | Chinese, Dutch, Egyptian Arabic, English, French, German, Hindi, Italian, Portuguese, Spanish, Wolof. |
| Pocket TTS GGUF | GPU | English, using the configured English checkpoint. |
| [Audio8 TTS Realistic Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air#supported-languages) | GPU | Arabic, Cantonese, Chinese, Dutch, English, Finnish, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese, Russian, Spanish, Swedish, Thai, Turkish, Vietnamese. |
| [Audio8 TTS Preview 0.1B](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b#supported-languages) | GPU | Primary languages: Chinese and English. Also available: French, German, Italian, Japanese, Korean, and Spanish. |
| Higgs TTS 3 GGUF | GPU | Boson AI reports [102 languages with single-digit word or character error rates](https://huggingface.co/bosonai/higgs-tts-3-4b#supported-languages). These are upstream results; the full list has not been validated on Fulloch's GGUF build. |
| Breeze TTS 2 GGUF | GPU | Chinese, English. |

<details>
<summary>Higgs TTS 3: upstream evaluated languages</summary>

**Reported word or character error rate below 5%:** Afrikaans, Arabic, Armenian,
Assamese, Asturian, Azerbaijani, Bashkir, Basque, Belarusian, Bengali, Bosnian,
Bulgarian, Catalan, Cebuano, Central Kurdish, Chinese, Croatian, Czech, Danish,
Dutch, Eastern Mari, English, Esperanto, Estonian, Finnish, French, Galician,
Georgian, German, Greek, Gujarati, Haitian Creole, Hausa, Hebrew, Hindi,
Hungarian, Indonesian, Italian, Japanese, Javanese, Kannada, Kazakh, Korean,
Kinyarwanda, Kyrgyz, Latvian, Lingala, Lithuanian, Luo, Macedonian, Malay,
Malayalam, Maltese, Māori, Marathi, Mongolian, Nepali, Norwegian, Occitan,
Persian, Polish, Portuguese, Romanian, Russian, Sepedi, Serbian, Shona, Slovak,
Slovene, Spanish, Swahili, Swedish, Tagalog, Tajik, Tamil, Telugu, Thai, Turkish,
Ukrainian, Urdu, Uyghur, Uzbek, Vietnamese, Xhosa, Zulu.

**Reported word or character error rate between 5% and 10%:** Albanian,
Chichewa/Nyanja, Eastern Punjabi, Ganda, Icelandic, Irish, Kabyle, Kabuverdianu,
Kamba, Latin, Luxembourgish, Oromo, Pashto, Sindhi, Somali, Umbundu, Welsh.

</details>

## Language Models

Both images support multiple OpenAI-compatible endpoints, Fast Commands
and CPU [Laya routing](#semantic-command-routing). The GPU image also supports
one local GGUF, including a custom model. Set the [priority order](TECHNICAL_DETAILS.md#model-cascade)
to choose which model handles requests when another is unavailable.

- Ornith 1.5 9B GGUF: [ornith-ai/Ornith-1.5-9B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF), using `Ornith-1.5-9B-Q4_K_M.gguf`. Default for Pro, Premium and Economy.
- Local Qwen 9B GGUF: [unsloth/Qwen3.5-9B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF), using the `UD-Q4_K_XL` quant. 
- Optional Gemma 4 GGUF: [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF), using the `UD-Q4_K_XL` quant.
- Qwen3.8 27B GGUF: [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), using `Qwen3.8-27B-UD-IQ4_XS.gguf`. A custom Orukeet + Pocket speech stack can target a 24 GB GPU.
- Qwen4 35B-A3B GGUF: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), using the two `UD-Q4_K_XL` shards (36.2 GB), with automatic CPU/GPU placement. 

Local image attachments are off by default. Edit the model in **Settings → AI & Model Priority**
or set `vision: true` on its entry to download and load the matching BF16
projector for a local preset. Set `vision_on_cpu: true` to keep the
local vision encoder off the GPU. Custom GGUFs need a matching local
`vision_projector`; external endpoints must support image inputs
in OpenAI-compatible chat completions.

Max defaults to Qwen4 35B-A3B Q4; Lite uses Laya and regex rather than a generative language model. See the preset table in [README.md](README.md#model-options) for the default speech backends.
Local GGUFs default to 16,384 context tokens per slot, a `q8_0` K/V cache,
and Flash Attention. `models.llm.n_context` and `models.llm.kv_cache_type`
override the context and cache defaults. See [llama.cpp decoding options](TECHNICAL_DETAILS.md#llamacpp-decoding-options)
for Flash Attention and speculative decoding.

## Semantic Command Routing

- Laya: [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya), a CPU-only local semantic command router. After a regex miss, Laya can select a supported action using locally validated values and Home Assistant aliases. It does not provide free-form conversation or generate arbitrary tool arguments.

## Higgs TTS 3 License

Higgs TTS 3 is source-available under Boson's Research and Non-Commercial License, not the Fulloch MIT license. Fulloch offers it as an optional, self-hosted TTS backend for permitted research and non-commercial use. Commercial products, hosted TTS, APIs, and services require a separate license from Boson AI.

The Higgs GGUF mirror must distribute Boson's full license and upstream `NOTICE` file. Fulloch documentation and public-facing Higgs voice output identify it as: `Built with Higgs TTS 3 licensed from Boson AI USA, Inc.` The backend/model documentation is: `Derived from Higgs TTS 3, licensed from Boson AI USA, Inc.`

Only provide a reference recording when you have that person's explicit, verifiable consent. Users remain responsible for applicable synthetic-audio disclosure and consent obligations.

## Breeze TTS 2 License

Breeze TTS 2 weights and derivative GGUFs are licensed under the BreezeBlue Research and Non-Commercial License Agreement, not the Fulloch MIT license. They may be used only for permitted research and non-commercial self-hosted use. Only provide a voice reference when you have that person's explicit, verifiable consent.

## Pocket TTS PyTorch provenance and consent

The `pocket-tts-pytorch` backend runs the [Kyutai Labs Pocket TTS runtime](https://github.com/kyutai-labs/pocket-tts) with multilingual voice-cloning weights. Kyutai's original weights are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit Kyutai Labs and link to the license and [original model](https://huggingface.co/kyutai/pocket-tts). The runtime code has its own license. Fulloch obtains weights and tokenizers from [lookbe/pocket-tts-6l](https://huggingface.co/lookbe/pocket-tts-6l), pinned to revision `eda74b8dfa99876b660e95088fbf30f8af6e1f44`; its English weights match Kyutai's `english_2026-09` and its French weights match Kyutai's six-layer French checkpoint. Other third-party files have not all been independently verified. No external model code is executed; mirror availability is not guaranteed. Some language folders contain third-party fine-tunes with their own terms; check their provenance and license before use. Users may configure local compatible files instead.

The collection identifies its Wolof weights as derived from [abdazizsall/wolof-pocket-tts](https://huggingface.co/abdazizsall/wolof-pocket-tts) under CC BY-SA 4.0; check the original model's terms. Fulloch does not include that model's Wolof-specific text normalization or number expansion. The Hindi and Egyptian fine-tunes' full provenance and terms have not been independently verified; check before deployment. See [Pocket TTS configuration](TECHNICAL_DETAILS.md#pocket-tts-configuration) for language selection, local overrides, and automatic switching.

**Consent and responsible use:** only clone your own voice or a voice for which you have the person's explicit, lawful consent. Do not impersonate people deceptively or use generated audio for fraud, misinformation, unlawful, harmful, or privacy-invasive purposes. Respect applicable laws, disclosure requirements and each reference recording's license. A model license does not grant rights to a person's voice or to individual reference recordings. The ONNX and GGUF Pocket backends are separate public conversions with their own source documentation.

The generic Hugging Face denial handler remains available if another selected asset requires access; in that case the setup screen may request a read token after the user accepts that repository's terms. The Premium Pocket PyTorch model itself does not require one.

## Higgs Creator Use Grant

Higgs TTS 3's Creator Use Grant permits digital creators to make and monetize podcasts, videos, and social posts at no charge when they credit Boson AI's Higgs Audio in the audio or accompanying text.

Suggested credit: `This audio was created with Boson AI's Higgs Audio — https://www.boson.ai/higgs-audio`

This grant concerns creator output. Before distributing model weights, the Higgs runtime, or a container containing either, review the applicable model, code, and GGML licenses independently.
