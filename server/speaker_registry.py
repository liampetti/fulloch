"""Shared runtime speaker registry for household voice recognition.

One lazily-loaded extractor backs a single :class:`~core.voice_id.VoiceIdentifier`
**matching** view that holds only the references of profiles that are
enabled, enrolled **and** have explicitly allowed shared-microphone use
(``allow_shared_mic``). This is what turn-worker recognition scores
against, and it is rebuilt from the profile store on every pass — revoking
consent, disabling a profile or deleting it excludes that person from
matching on the very next turn, with no restart.

The enrolment wizard keeps its own identifier (it must see every stored
reference for close-match checks); this registry is the recognition-side
view only.

References are owner-only JSON at ``data/people/<user_id>/voice.json`` — the
same files the wizard writes. Nothing here ever holds audio: recognition
scores a bounded PCM snapshot the turn worker passes in, and only the
resulting user id / score crosses back. Model loading stays lazy and CPU
bound; a missing model degrades to "no match", never a failed turn.
"""

import logging
import os
import threading
from typing import Optional

import numpy as np

from core.voice_id import VoiceExtractor, VoiceIdentifier, VoiceReference, load_reference

logger = logging.getLogger(__name__)

VOICE_REF_NAME = "voice.json"


def voice_model_name() -> str:
    """The configured speaker-embedding model (same knob the wizard uses)."""
    return os.environ.get("FULLOCH_VOICE_MODEL", "speechbrain").strip().lower() or "speechbrain"


class SpeakerRegistry:
    """Thread-safe view of who may be recognised, backed by the profile store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._extractor: Optional[VoiceExtractor] = None
        self._matching: Optional[VoiceIdentifier] = None

    # -- lazy model ------------------------------------------------------------

    def _ensure(self) -> None:
        """Create the extractor + matching view on first use (model loads lazily)."""
        with self._lock:
            if self._extractor is None:
                self._extractor = VoiceExtractor(model_name=voice_model_name())
                self._matching = VoiceIdentifier(self._extractor)

    # -- store sync ---------------------------------------------------------------

    def _stored_references(self) -> dict[str, VoiceReference]:
        """Consented, enabled references currently stored on disk."""
        from .household import people_dir
        from .profile_store import list_profiles

        refs: dict[str, VoiceReference] = {}
        for profile in list_profiles():
            if not profile.enabled or not profile.voice_ref:
                continue
            if not profile.allow_shared_mic:
                continue
            ref = load_reference(people_dir() / profile.user_id / VOICE_REF_NAME)
            if ref is None or ref.user_id != profile.user_id:
                continue
            refs[profile.user_id] = ref
        return refs

    def refresh_matching(self) -> None:
        """Rebuild the recognition view (consented, enabled, current model)."""
        self._ensure()
        model = self._extractor.model_name
        with self._lock:
            self._matching.set_references({
                uid: ref for uid, ref in self._stored_references().items()
                # Stale or foreign-model references must never match new audio.
                if ref.model_name == model and not ref.is_stale()
            })

    def identifiable(self) -> bool:
        """True when at least one consented reference could match (no model load).

        The turn worker calls this to decide whether a shared-microphone turn
        is worth any recognition work — with nobody enrolled the answer is
        False and the model is never imported, warmed up or loaded.
        """
        # Cheap enough to answer from the store alone: a profile is only
        # identifiable when it is enabled, consented and has a voice_ref.
        # Reference staleness/model checks happen at match time.
        from .profile_store import list_profiles

        return any(
            p.enabled and p.allow_shared_mic and p.voice_ref
            for p in list_profiles()
        )

    def identify(self, pcm_16k: np.ndarray) -> Optional[tuple[str, float]]:
        """Score one bounded PCM snapshot against the consented references.

        Returns ``(user_id, similarity)`` or None (no match / nobody
        identifiable). Model or scoring failures degrade to None — recognition
        is a convenience and must never fail a turn.
        """
        try:
            self.refresh_matching()
            if self._matching is None:
                return None
            return self._matching.identify(pcm_16k)
        except Exception as e:
            logger.warning("Speaker recognition unavailable: %s", e)
            return None


_registry: Optional[SpeakerRegistry] = None
_registry_lock = threading.Lock()


def get_registry() -> SpeakerRegistry:
    """The process-wide registry (created on first use)."""
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = SpeakerRegistry()
        return _registry


def reset_registry() -> None:
    """Drop the singleton (tests: fresh store views per case)."""
    global _registry
    with _registry_lock:
        _registry = None
