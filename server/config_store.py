"""Read, validate, and atomically write `config.yml`."""

import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

from filelock import FileLock
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedBase, CommentedMap

from .config_schema import (
    GROUPS,
    field_for,
    schema_as_dicts,  # noqa: F401  (re-exported for the endpoint)
    tier_presets_as_dicts,
    wakeword_presets_as_dicts,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "./data/config.yml"
_LEGACY_LEARN_PATH = "experimental.learn_enabled"
_LEARN_PATH = "language_learning.enabled"
_PROACTIVE_LIMITS = {
    "proactive.investigate_min_hours": (1, 72),
    "proactive.max_runs_per_day": (1, 12),
    "proactive.announce_max": (0, 4),
}


def mutate_config(mutator, path: str = DEFAULT_CONFIG_PATH):
    """Atomically apply a mutation to the latest configuration document."""
    lock_path = os.path.abspath(path) + ".lock"
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with FileLock(lock_path):
        doc = _migrate_learn_setting(_load_doc(path))
        result = mutator(doc)
        _atomic_dump(doc, path)
        return result


class ConfigValidationError(ValueError):
    """One or more updates failed schema validation. `.errors` is {path: msg}."""

    def __init__(self, errors: dict):
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    y.width = 4096  # don't wrap long help-comment lines
    return y


def _load_doc(path: str, example_path: Optional[str] = None) -> CommentedMap:
    """Load the round-trip doc, seeding from the example when absent/empty.

    The seed example defaults to a `config.example.yml` sibling of `path`, so a
    brand-new config inherits the template's default values. Comments are dropped
    on write (`_strip_comments`), so the seed's docs don't persist into config.yml.
    """
    y = _yaml()
    p = Path(path)
    if p.is_file():
        with p.open() as f:
            data = y.load(f)
        if data is not None:
            return data
    ex = Path(example_path) if example_path else p.with_name("config.example.yml")
    if ex.is_file():
        with ex.open() as f:
            data = y.load(f)
        if data is not None:
            logger.info("Seeding new config from %s", example_path)
            return data
    return CommentedMap()


def _migrate_learn_setting(doc):
    """Keep old Learn opt-ins working and write them under the current key."""
    old_section, old_name = _LEGACY_LEARN_PATH.split(".")
    legacy = doc.get(old_section) if isinstance(doc, dict) else None
    if not isinstance(legacy, dict) or old_name not in legacy:
        return doc

    section, name = _LEARN_PATH.split(".")
    current = doc.get(section)
    if not isinstance(current, dict):
        current = doc[section] = CommentedMap()
    current.setdefault(name, legacy.pop(old_name))
    if not legacy:
        del doc[old_section]
    return doc


def read_config(path: str = DEFAULT_CONFIG_PATH) -> dict:
    """Current config as a plain-ish dict (ruamel CommentedMap is dict-like)."""
    p = Path(path)
    if not p.is_file():
        return {}
    with p.open() as f:
        return _migrate_learn_setting(_yaml().load(f) or {})


def _coerce(field, raw: Any) -> Optional[Any]:
    """Coerce a submitted value to the field's declared type.

    An empty string / None means "unset" → returns None (the key is removed
    on write). Raises ValueError on a type mismatch.
    """
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None
    t = field.type
    if t == "bool":
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"expected a boolean, got {raw!r}")
    if t == "int":
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"expected an integer, got {raw!r}") from None
    if t == "float":
        try:
            return float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"expected a number, got {raw!r}") from None
    if t == "enum":
        for choice in field.choices:
            if str(raw) == str(choice):
                return choice
        if raw not in field.choices:
            raise ValueError(f"must be one of {', '.join(map(str, field.choices))}")
    if t == "list":
        if isinstance(raw, list):
            items = [str(x).strip() for x in raw if str(x).strip()]
        else:
            items = [s.strip() for s in re.split(r"[\n,]", str(raw)) if s.strip()]
        return items or None
    if t == "dict":
        if isinstance(raw, dict):
            value = raw
        else:
            try:
                value = json.loads(str(raw))
            except (TypeError, ValueError, json.JSONDecodeError):
                raise ValueError("expected a JSON object") from None
        if not isinstance(value, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        ):
            raise ValueError("expected a JSON object with string keys and values")
        return value
    return str(raw)


def _set_value(doc: CommentedMap, section: str, name: str, value: Any) -> None:
    sec = doc.get(section)
    if value is None:
        if isinstance(sec, dict) and name in sec:
            del sec[name]
        return
    if not isinstance(sec, dict):
        sec = CommentedMap()
        doc[section] = sec
    sec[name] = value


def _strip_comments(node) -> None:
    """Remove ruamel comment metadata before writing `config.yml`."""
    if isinstance(node, CommentedBase):
        try:
            node.ca.comment = None
            node.ca.items.clear()
        except Exception:  # noqa: BLE001 — comment metadata is best-effort
            pass
    if isinstance(node, dict):
        for v in node.values():
            _strip_comments(v)
    elif isinstance(node, list):
        for v in node:
            _strip_comments(v)


def _atomic_dump(doc: CommentedMap, path: str) -> None:
    _strip_comments(doc)  # write a clean config (docs live in config.example.yml)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            _yaml().dump(doc, f)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def validate_updates(updates: dict) -> list:
    """Validate and coerce a batch without changing the configuration."""
    errors: dict = {}
    coerced: list = []
    for dotted, raw in updates.items():
        f = field_for(_LEARN_PATH if dotted == _LEGACY_LEARN_PATH else dotted)
        if f is None:
            errors[dotted] = "unknown config key"
            continue
        try:
            if dotted in _PROACTIVE_LIMITS and isinstance(raw, (bool, float)):
                raise ValueError("expected a whole number")
            value = _coerce(f, raw)
            if dotted in _PROACTIVE_LIMITS and value is not None:
                low, high = _PROACTIVE_LIMITS[dotted]
                if not low <= value <= high:
                    raise ValueError(f"expected a whole number from {low} to {high}")
            if dotted in {"proactive.quiet_hours", "proactive.announce_window"} and value is not None:
                from core.proactive import parse_time_window

                if parse_time_window(value) is None:
                    raise ValueError("expected a local time window, e.g. 23:00-07:00")
            if dotted in {"proactive.min_relevance", "proactive.min_confidence"} and value is not None:
                if isinstance(raw, bool) or not 0 < value <= 1:
                    raise ValueError("expected a score greater than 0 and at most 1")
            if dotted == "general.intent_languages" and value is not None:
                from utils.locale import intent_languages

                unknown = set(value) - intent_languages().keys()
                if unknown:
                    raise ValueError(f"unsupported intent languages: {', '.join(sorted(unknown))}")
                value = list(dict.fromkeys(value))
            coerced.append((f, value))
        except ValueError as e:
            errors[dotted] = str(e)
    if errors:
        raise ConfigValidationError(errors)
    return coerced


def update_config(updates: dict, path: str = DEFAULT_CONFIG_PATH) -> list:
    """Validate and atomically apply a {dotted_path: value} map."""
    coerced = validate_updates(updates)

    def apply(doc):
        for f, value in coerced:
            _set_value(doc, f.section, f.name, value)
        if any(f.path.startswith("home_assistant.music_") for f, _ in coerced):
            from tools import music_targets

            settings = doc.get("home_assistant") or {}
            restricted = music_targets.explicit_only(settings)
            if any(not re.fullmatch(r"media_player\.\w+", eid) for eid in restricted):
                raise ConfigValidationError({"home_assistant.music_explicit_only": "Expected speaker entity IDs."})
            for key in ("music_entity", "music_everywhere"):
                value = settings.get(key)
                if value and (value in restricted or music_targets._named(value, restricted)):
                    raise ConfigValidationError({f"home_assistant.{key}": "Choose a speaker without 'Only when named'."})

    mutate_config(apply, path)
    return [{"path": f.path, "apply": f.apply, "value": value} for f, value in coerced]


def write_models(models: dict, path: str = DEFAULT_CONFIG_PATH) -> None:
    """Write the structured `models:` block (tier/backends)."""
    if not isinstance(models, dict):
        raise ValueError("models must be an object")
    for domain in ("asr", "tts"):
        if domain in models and not isinstance(models[domain], dict):
            raise ValueError(f"models.{domain} must be an object")
    llm = models.get("llm")
    if not isinstance(llm, dict):
        raise ValueError("models.llm must be an object")
    backend = llm.get("backend")
    if "priority" in llm:
        # Validated by resolve_models below, also used for config.yml at boot.
        pass
    elif backend == "local":
        local_model = llm.get("local_model", "qwen")
        if local_model not in {"qwen", "gemma", "ornith", "qwen27b", "qwen4", "custom"}:
            raise ValueError("models.llm.local_model must be qwen, gemma, ornith, qwen27b, qwen4, or custom")
        if local_model == "custom":
            model = llm.get("model")
            if not isinstance(model, str) or not model.lower().endswith(".gguf"):
                raise ValueError("a custom local model must be a .gguf file")
    elif backend == "external":
        if not isinstance(llm.get("base_url"), str) or not llm["base_url"].strip():
            raise ValueError("an external LLM needs a base_url")
    elif backend not in {"llama", "gemma", "ornith", "qwen27b", "qwen4", "openai", "none", "laya"}:
        raise ValueError("models.llm.backend must be local, external, laya, or none")
    if "confidence_threshold" in llm and (
        not isinstance(llm["confidence_threshold"], (int, float))
        or isinstance(llm["confidence_threshold"], bool)
        or not math.isfinite(llm["confidence_threshold"])
        or not 0.0 <= llm["confidence_threshold"] <= 1.0
    ):
        raise ValueError("models.llm.confidence_threshold must be a number between 0 and 1")
    if "n_context" in llm and (
        not isinstance(llm["n_context"], int)
        or isinstance(llm["n_context"], bool)
        or llm["n_context"] <= 0
    ):
        raise ValueError("models.llm.n_context must be a positive integer")
    if "generation_timeout" in llm and (
        not isinstance(llm["generation_timeout"], (int, float))
        or isinstance(llm["generation_timeout"], bool)
        or llm["generation_timeout"] <= 0
    ):
        raise ValueError("models.llm.generation_timeout must be a positive number of seconds")
    for option in ("mtp", "flash_attn"):
        if option in llm and not isinstance(llm[option], bool):
            raise ValueError(f"models.llm.{option} must be true or false")
    wakeword = models.get("wakeword")
    if wakeword is not None:
        if not isinstance(wakeword, dict):
            raise ValueError("models.wakeword must be an object")
        if wakeword.get("backend", "asr") not in {"asr", "openwakeword"}:
            raise ValueError("models.wakeword.backend must be asr or openwakeword")
        if wakeword.get("backend") == "openwakeword":
            if not isinstance(wakeword.get("model"), str) or not wakeword["model"].strip():
                raise ValueError("openwakeword requires models.wakeword.model")
            for key, low, high in (
                ("threshold", 0.0, 1.0),
                ("smoothing_frames", 1, 100),
                ("cooldown_ms", 0, 60000),
            ):
                value = wakeword.get(key)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not low <= value <= high
                ):
                    raise ValueError(f"models.wakeword.{key} must be between {low} and {high}")
            if "verify_asr" in wakeword and not isinstance(wakeword["verify_asr"], bool):
                raise ValueError("models.wakeword.verify_asr must be true or false")
    from core.backends import is_offerable, resolve_models, selected_models

    resolved = resolve_models(models)
    for domain, cfg in selected_models(resolved):
        if domain in models and not is_offerable(cfg["spec"]):
            raise ValueError(f"models.{domain}: this backend is not available in the running image")
    block = CommentedMap()
    for domain in ("asr", "tts", "llm", "wakeword"):
        if domain in models:
            inner = CommentedMap()
            for k, v in models[domain].items():
                inner[k] = v
            block[domain] = inner
    mutate_config(lambda doc: doc.__setitem__("models", block), path)


def set_llm_model_name(name: str, path: str = DEFAULT_CONFIG_PATH, *, endpoint_id: str | None = None) -> None:
    """Persist only `models.llm.model`, preserving the rest of the block.

    Used by the live model switch (POST /llm/model) so the chosen model survives
    a restart without rewriting backend / base_url. Raises KeyError if
    there's no structured `models.llm` block to patch.
    """
    def apply(doc):
        models = doc.get("models")
        if models is None or "llm" not in models:
            raise KeyError("models.llm not configured")
        llm = models["llm"]
        if "priority" in llm or endpoint_id:
            # Settings may have been reordered on disk pending a restart.
            target = endpoint_id or "legacy-api"
            llm = next((entry for entry in llm.get("priority", []) if entry["id"] == target), {})
            if llm.get("backend") not in ("external", "openai"):
                raise KeyError("The running endpoint is no longer configured")
        llm["model"] = name

    mutate_config(apply, path)


def _backends_view() -> dict:
    """Per-domain backend options for the wizard dropdowns.

    `offerable` reflects the running image variant (the CPU image can't offer
    GPU-only backends), so the wizard renders only what this image can run.
    """
    from core.backends import DOMAINS, is_offerable, list_backends
    from core.wakeword_policy import ACOUSTIC_ONLY_ASR

    out: dict = {}
    for domain in DOMAINS:
        out[domain] = [
            {
                "backend": s.backend,
                "display_name": s.display_name,
                "implemented": s.implemented,
                "offerable": is_offerable(s),
                "cpu_ok": s.cpu_ok,
                "gpu_only": s.gpu_only,
                "vram_gb": s.vram_gb,
                "download_size_gb": s.download_size_gb,
                "notes": s.notes,
                "verify_asr_wakeword": s.backend not in ACOUSTIC_ONLY_ASR,
                "voice_cloning": s.voice_cloning,
                "gated_repo": s.gated_repo,
            }
            for s in list_backends(domain)
        ]
    return out


def _tiers_view() -> list:
    """Tier presets tagged with `offerable` for the running image variant."""
    from core.backends import is_offerable, resolve_models

    tiers = tier_presets_as_dicts()
    for tier in tiers:
        resolved = resolve_models(tier["models"])
        tier["offerable"] = all(is_offerable(resolved[domain]["spec"]) for domain in resolved)
    return tiers


def settings_view(path: str = DEFAULT_CONFIG_PATH) -> dict:
    """Schema + current values + presets — everything the console UI needs."""
    cfg = read_config(path)
    fields = []
    legacy_names = {
        "personality": "higgs_personality",
        "personality_custom": "higgs_personality_custom",
    }
    for spec in schema_as_dicts():
        section = cfg.get(spec["section"])
        present = isinstance(section, dict) and spec["name"] in section
        value = section.get(spec["name"]) if present else None
        if (
            not present
            and isinstance(section, dict)
            and (legacy := legacy_names.get(spec["name"])) in section
        ):
            value = section[legacy]
        fields.append({**spec, "value": value, "set": present})
    from core.backends import TTS_MODEL_LANGUAGES, resolve_models, variant
    from utils.locale import intent_languages

    # Keep the settings console's unconfigured selections aligned with the
    # runtime. Backend dropdown ordering is a presentation choice; it doesn't
    # determine the actual defaults.
    default_backends = {
        domain: resolved["backend"]
        for domain, resolved in resolve_models(None).items()
    }

    return {
        "groups": list(GROUPS),
        "intent_languages": intent_languages(),
        "tts_model_languages": {backend: list(languages) for backend, languages in TTS_MODEL_LANGUAGES.items()},
        "fields": fields,
        "models": cfg.get("models"),
        "default_backends": default_backends,
        "variant": variant(),
        "backends": _backends_view(),
        "wakeword_presets": wakeword_presets_as_dicts(),
        "tier_presets": _tiers_view(),
    }
