"""Voice ID enrolment wizard: localised prompts, clip quality, in-memory drafts.

The wizard records three enrolment phrases plus one trial phrase
("Where did I leave my blue jacket?") that is scored but never stored in
the reference. Raw clips live only in this process (:class:`DraftStore`):
they are decoded to 16 kHz mono PCM, dropped on commit, cancel, lock or
TTL expiry, and never written to disk. The only persisted artefact is the
final reference embedding (``routes_voice``), stored owner-only outside
vaults, ``data/voices``, setup backups and logs.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from core.voice_id import (
    MARGIN_THRESHOLD,
    MODEL_REVISIONS,
    PREPROCESS_VERSION,
    VoiceReference,
)

logger = logging.getLogger(__name__)

# --- Prompts ---------------------------------------------------------------
# Fixed phrases from the plan; the trial phrase is excluded from the
# reference. Localisations are server-side (the dashboard has no client
# string catalog); unknown languages fall back to English.

ENROL_PROMPTS = (
    "The sun came through the window while I was making breakfast.",
    "After lunch I'll walk to the shop and pick up some fresh fruit.",
    "Could you check the weather before we head out tomorrow morning?",
)
TRIAL_PHRASE = "Where did I leave my blue jacket?"

PROMPT_TRANSLATIONS: dict[str, tuple[tuple[str, str, str], str]] = {
    "es": (
        ("El sol entró por la ventana mientras preparaba el desayuno.",
         "Después de almorzar caminaré a la tienda a comprar fruta fresca.",
         "¿Podrías revisar el clima antes de salir mañana por la mañana?"),
        "¿Dónde dejé mi chaqueta azul?",
    ),
    "fr": (
        ("Le soleil est entré par la fenêtre pendant que je préparais le petit déjeuner.",
         "Après le déjeuner, je marcherai jusqu'au magasin pour acheter des fruits frais.",
         "Pourrais-tu vérifier la météo avant que nous partions demain matin ?"),
        "Où ai-je laissé ma veste bleue ?",
    ),
    "de": (
        ("Die Sonne fiel durch das Fenster, während ich das Frühstück machte.",
         "Nach dem Mittagessen gehe ich zum Laden und hole frisches Obst.",
         "Könntest du das Wetter prüfen, bevor wir morgen früh losfahren?"),
        "Wo habe ich meine blaue Jacke gelassen?",
    ),
    "it": (
        ("Il sole è entrato dalla finestra mentre preparavo la colazione.",
         "Dopo pranzo camminerò fino al negozio a prendere della frutta fresca.",
         "Potresti controllare il meteo prima di uscire domani mattina?"),
        "Dove ho lasciato la mia giacca blu?",
    ),
    "nl": (
        ("De zon scheen door het raam terwijl ik het ontbijt maakte.",
         "Na de lunch loop ik naar de winkel om verse fruit te halen.",
         "Kun je de weersverwachting checken voordat we morgen ochtend vertrekken?"),
        "Waar heb ik mijn blauwe jas gelaten?",
    ),
    "pt": (
        ("O sol entrou pela janela enquanto eu preparava o café da manhã.",
         "Depois do almoço vou caminhar até à loja buscar frutas frescas.",
         "Pode verificar o tempo antes de sairmos amanhã de manhã?"),
        "Onde deixei o meu casaco azul?",
    ),
    "pl": (
        ("Podczas robienia śniadania słońce wpadało przez okno.",
         "Po lunchu pójdę na piechotę do sklepu po świeże owoce.",
         "Czy sprawdzisz pogodę, zanim wyjdziemy jutro rano?"),
        "Gdzie moja niebieska kurtka może być?",
    ),
    "tr": (
        ("Kahvaltı hazırlarken güneş pencereden içeri sızdı.",
         "Öğle yemeğinden sonra markete yürüyeceğim ve taze meyve alacağım.",
         "Yarın sabah çıkmadan önce hava durumunu kontrol edebilir misin?"),
        "Mavi ceketimi nereye bıraktım?",
    ),
    "ru": (
        ("Во время завтрака солнце светило через окно.",
         "После обеда я пойду в магазин за свежими фруктами.",
         "Можешь проверить погоду, прежде чем мы выедем завтра утром?"),
        "Где я оставил свою синюю куртку?",
    ),
    "ja": (
        ("朝食を作っている間に、太陽の光が窓から差し込んだ。",
         "昼食のあと、商店まで歩いて新鮮な果物を買います。",
         "明日の朝出発する前に、天気を確認してくれますか？"),
        "青いジャケットをどこに置いたっけ？",
    ),
    "zh": (
        ("我做早餐的时候，阳光照进了窗户。",
         "午饭后我会走到商店去买一些新鲜水果。",
         "我们明天早上出发前，你能看一下天气吗？"),
        "我把蓝色外套落在哪儿了？",
    ),
    "hi": (
        ("नाश्ता बनाते समय खिड़की से धूप आ रही थी।",
         "दोपहर के खाने के बाद मैं दुकान से ताज़े फल लूँगा।",
         "क्या तुम कल सुबह निकलने से पहले मौसम देख लोगे?"),
        "मैंने नीली जैकेट कहाँ छोड़ दी थी?",
    ),
}


def prompts_for(language: str) -> dict:
    """Resolve the prompt set for a browser language tag.

    Accepts full locale codes (``pt-BR``, ``zh-CN``, ``de-CH`` …) and
    normalises to the base language; anything outside the catalog falls
    back to English.
    """
    base = (language or "").strip().split("-")[0].lower()
    entry = PROMPT_TRANSLATIONS.get(base)
    if entry is None:
        return {"language": "en", "prompts": list(ENROL_PROMPTS), "trial": TRIAL_PHRASE}
    prompts, trial = entry
    return {"language": base, "prompts": list(prompts), "trial": trial}


# --- Clip quality ----------------------------------------------------------
# Generous but meaningful gates: a clip must be long enough to carry a
# speaker signature, audible above room noise, and not distorted. Only the
# weak clip is re-asked (plan: "ask for just the weak clip again").

MIN_CLIP_SECONDS = 2.0
MAX_CLIP_SECONDS = 12.0
MIN_RMS = 0.004               # near-silence guard on the -1..1 scale
CLIP_LEVEL = 0.99             # |sample| at/above this counts as clipping
MAX_CLIPPED_RATIO = 0.005     # fraction of clipped samples tolerated
CONSISTENCY_COSINE = 0.5      # accepted clips this far from each other are
                              # inconsistent (wrong speaker or heavy noise)

# Draft limits (plan: limit sample size, duration, attempts, lifetime).
MAX_CLIP_BYTES = 4 * 1024 * 1024   # 12 s of 16-bit 16 kHz mono is ~384 KB
DRAFT_TTL_SECONDS = 10 * 60        # idle drafts are purged
MAX_SAMPLE_ATTEMPTS = 15           # uploads per draft, however they fail

QUALITY_MESSAGES = {
    "too_short": "That clip was too short — speak for a few more seconds.",
    "too_long": "That clip was too long — keep it under 12 seconds.",
    "too_quiet": "Too quiet — speak a little louder, closer to the microphone.",
    "clipped": "The recording was distorted — move a little further from the microphone.",
    "inconsistent": "That clip sounded different from the others — please record it again.",
}


def clip_metrics(pcm: np.ndarray) -> dict:
    """Duration, RMS, peak and clipping fraction of a 16 kHz mono clip."""
    if pcm.size == 0:
        return {"duration_s": 0.0, "rms": 0.0, "peak": 0.0, "clipped_ratio": 0.0}
    values = pcm.astype(np.float64)
    return {
        "duration_s": round(pcm.size / 16000.0, 2),
        "rms": round(float(np.sqrt(np.mean(values ** 2))), 5),
        "peak": round(float(np.max(np.abs(values))), 4),
        "clipped_ratio": round(float(np.mean(np.abs(values) >= CLIP_LEVEL)), 5),
    }


def clip_quality_reasons(metrics: dict) -> list:
    """Reasons a clip fails the quality gates; empty when it is usable."""
    reasons = []
    if metrics["duration_s"] < MIN_CLIP_SECONDS:
        reasons.append("too_short")
    elif metrics["duration_s"] > MAX_CLIP_SECONDS:
        reasons.append("too_long")
    if metrics["rms"] < MIN_RMS:
        reasons.append("too_quiet")
    if metrics["clipped_ratio"] > MAX_CLIPPED_RATIO:
        reasons.append("clipped")
    return reasons


def consistency_weak_indices(draft: "Draft") -> list:
    """Indices of accepted clips that sound unlike the rest of the set.

    With fewer than two accepted clips there is nothing to compare yet.
    A clip is weak when a *majority* of its pairwise cosines fall below
    :data:`CONSISTENCY_COSINE`: one dissimilar partner is not enough to
    condemn a good clip (the outlier drags every pair down), but when
    most of a clip's neighbours disagree it is the odd one out — a wrong
    speaker, heavy noise or a clipped take.
    """
    indices = sorted(draft.embeddings)
    if len(indices) < 2:
        return []
    weak = []
    for i in indices:
        sims = [
            float(np.dot(draft.embeddings[i], draft.embeddings[j]))
            for j in indices if j != i
        ]
        low = sum(1 for s in sims if s < CONSISTENCY_COSINE)
        if low * 2 > len(sims):
            weak.append(i)
    return weak


def draft_reference(draft: "Draft") -> np.ndarray:
    """Mean of the accepted clip embeddings, L2-normalised."""
    avg = np.mean(list(draft.embeddings.values()), axis=0)
    norm = np.linalg.norm(avg)
    return avg / norm if norm > 0 else avg


def close_match(
    trial_embedding: np.ndarray,
    draft_embedding: np.ndarray,
    other_references: dict,
    own_user_id: str,
    model_name: str,
) -> bool:
    """True when another enrolled profile sounds as much like this trial.

    Flagged without ever naming the other profile (plan). Compares the
    trial against every *other* stored reference built with the same model
    and flags when the best of them is within the margin of the trial's
    score against the draft reference.
    """
    own = float(np.dot(trial_embedding, draft_embedding))
    best_other = -2.0
    for user_id, ref in other_references.items():
        if user_id == own_user_id or ref.model_name != model_name:
            continue
        best_other = max(best_other, float(np.dot(trial_embedding, ref.embedding)))
    if best_other < 0:
        return False
    return best_other >= own - MARGIN_THRESHOLD


def build_reference(
    draft: "Draft",
    *,
    model_name: str,
    model_revision: str = "",
    preprocess_version: int = PREPROCESS_VERSION,
) -> VoiceReference:
    """Assemble the stored reference from a finished draft.

    Metadata (model revision, preprocessing version, per-clip quality and
    the trial score) is recorded so a later model or preprocessing change
    can be detected and the person re-enrolled. No audio is included.
    """
    quality = {
        "clips": {str(i): draft.quality[i] for i in sorted(draft.quality)},
        "trial_similarity": round(draft.trial["similarity"], 4) if draft.trial else None,
    }
    return VoiceReference(
        user_id=draft.user_id,
        embedding=draft_reference(draft),
        model_name=model_name,
        created_at=datetime.now(timezone.utc).isoformat(),
        model_revision=model_revision or MODEL_REVISIONS.get(model_name, ""),
        preprocess_version=preprocess_version,
        quality=quality,
    )


# --- Draft store -----------------------------------------------------------

@dataclass
class Draft:
    """One in-progress enrolment, bound to a profile session.

    ``clips`` holds decoded 16 kHz mono PCM (raw upload bytes are dropped
    immediately after decoding), ``embeddings`` the matching normalised
    vectors and ``quality`` the per-clip metrics. Nothing here is ever
    persisted.
    """
    session_id: str
    user_id: str
    created_at: float
    last_activity: float
    attempts: int = 0
    clips: dict = field(default_factory=dict)
    embeddings: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    trial: Optional[dict] = None  # {similarity, passed, close_match}

    def accepted_count(self) -> int:
        return len(self.clips)

    def is_complete(self) -> bool:
        return len(self.clips) >= len(ENROL_PROMPTS)

    def touch(self) -> None:
        self.last_activity = time.time()

    def expired(self, now: float, ttl: float) -> bool:
        return (now - self.last_activity) > ttl


class DraftStore:
    """In-memory, session-bound enrolment drafts with TTL and attempt limits.

    Deliberately not persisted: a restart (or a lock) simply abandons
    in-progress enrolments; the previous stored reference is untouched.
    """

    def __init__(self, ttl_seconds: float = DRAFT_TTL_SECONDS, max_attempts: int = MAX_SAMPLE_ATTEMPTS):
        self.ttl_seconds = ttl_seconds
        self.max_attempts = max_attempts
        self._lock = threading.Lock()
        self._drafts: dict[str, Draft] = {}

    def purge_expired(self, now: Optional[float] = None) -> int:
        now = now if now is not None else time.time()
        with self._lock:
            expired = [sid for sid, d in self._drafts.items() if d.expired(now, self.ttl_seconds)]
            for sid in expired:
                del self._drafts[sid]
        return len(expired)

    def start(self, session_id: str, user_id: str) -> Draft:
        """Return the session's draft, creating (or resetting) it when absent."""
        with self._lock:
            self._purge_expired_locked()
            draft = self._drafts.get(session_id)
            if draft is None or draft.user_id != user_id:
                now = time.time()
                draft = Draft(session_id=session_id, user_id=user_id, created_at=now, last_activity=now)
                self._drafts[session_id] = draft
            return draft

    def get(self, session_id: str) -> Optional[Draft]:
        with self._lock:
            self._purge_expired_locked()
            return self._drafts.get(session_id)

    def purge_session(self, session_id: str) -> bool:
        with self._lock:
            return self._drafts.pop(session_id, None) is not None

    def purge_user(self, user_id: str) -> int:
        with self._lock:
            victims = [sid for sid, d in self._drafts.items() if d.user_id == user_id]
            for sid in victims:
                del self._drafts[sid]
        return len(victims)

    def _purge_expired_locked(self) -> None:
        now = time.time()
        expired = [sid for sid, d in self._drafts.items() if d.expired(now, self.ttl_seconds)]
        for sid in expired:
            del self._drafts[sid]


# Module-level store shared by the wizard routes; the lock route purges by
# session and PIN reset/profile deletion purges by user.
DRAFTS = DraftStore()


def purge_drafts_for_session(session_id: str) -> None:
    """Drop any in-progress enrolment draft (profile lock)."""
    DRAFTS.purge_session(session_id)


def purge_drafts_for_user(user_id: str) -> None:
    """Drop every draft for a profile (PIN reset, profile deletion)."""
    DRAFTS.purge_user(user_id)
