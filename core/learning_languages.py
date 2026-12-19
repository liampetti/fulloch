"""Language catalogue and per-bubble speech capabilities for Learn."""

from typing import Literal

from .backends import TTS_MODEL_LANGUAGES

Language = Literal["en", "de", "fr", "es", "it", "pt", "nl", "zh", "ja", "ko", "ru"]
LANGUAGES = {
    "en": "English", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "ru": "Russian",
}

# Only these adapters support automatic language switching during a lesson.
_PARAKEET = {"en", "de", "fr", "es", "it", "pt", "nl", "ru"}
_COHERE = {"en", "de", "fr", "es", "it", "pt", "nl", "zh", "ja", "ko"}
_ASR = {
    "qwen": set(LANGUAGES), "qwen-small": set(LANGUAGES), "orukeet": _PARAKEET, "parakeet": _PARAKEET,
    "cohere": _COHERE, "cohere-nano": _COHERE, "cohere-nano-cpu": _COHERE,
}
_QWEN_TTS = {"en", "de", "fr", "es", "it", "pt", "zh", "ja", "ko", "ru"}
SPEECH_BACKENDS = {
    "qwen": _QWEN_TTS,
    "qwen-small": _QWEN_TTS,
    "pocket-tts-pytorch": {
        code for code, name in LANGUAGES.items() if name.lower() in TTS_MODEL_LANGUAGES["pocket-tts-pytorch"]
    },
}


def voice_languages(assistant) -> list[str]:
    """Use the running models, independent of mic mute and lazy voice downloads."""
    asr = getattr(assistant, "_models", {}).get("asr", {}).get("backend")
    tts = getattr(assistant, "_tts_backend", None)
    return [code for code in LANGUAGES if code in _ASR.get(asr, ()) and code in SPEECH_BACKENDS.get(tts, ())]


def speech_options(backend, language):
    if language not in SPEECH_BACKENDS.get(backend, ()):
        return None
    if backend in {"qwen", "qwen-small"}:
        return {"language": LANGUAGES[language]}
    return {"language": language, "strict_language": True}
