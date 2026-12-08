"""Tool-free generation and speech for a language-learning chat."""

import re
import time
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from utils.intent_catch import requested_output_language
from utils.prompts import get_beginner_tutor_prompt, get_roleplay_tutor_prompt
from utils.response_language import detect_response_language

from .text_utils import spoken_for_tts
from .tts_sinks import safe_sink

Language = Literal["en", "de", "fr"]
LANGUAGES = {"en": "English", "de": "German", "fr": "French"}
BEGINNER_INTRO = {
    "en": "Listen and repeat.",
    "de": "Hör zu und sprich nach.",
    "fr": "Écoute et répète.",
}
BEGINNER_PHRASES = {
    "en": ("Good morning!", "Good evening!", "Nice to meet you.", "Thank you.", "See you soon.", "Have a nice day."),
    "de": ("Guten Tag!", "Guten Morgen!", "Guten Abend!", "Schön, dich kennenzulernen.", "Vielen Dank.", "Bis bald."),
    "fr": ("Bonjour à tous !", "Bonne soirée !", "Salut les amis !", "Ravi de te rencontrer.", "Merci beaucoup.", "À bientôt."),
}
# Only apply these spellings to voice transcripts, and only when the full answer matches.
VOICE_ALIASES = {"de": {"hello": "hallo"}, "en": {"hallo": "hello"}}
BEGINNER_REPEATS = 5
BEGINNER_QUESTIONS = 3
BEGINNER_REINFORCEMENT = {
    "en": "Well done—repeat this next phrase.",
    "de": "Gut gemacht – sprich den nächsten Satz nach.",
    "fr": "Bravo, répète la phrase suivante.",
}
BEGINNER_QUESTION_CUE = {
    "en": "Well done! Answer using a phrase you practised.",
    "de": "Gut gemacht! Antworte mit einem Satz, den du geübt hast.",
    "fr": "Bravo ! Réponds avec une phrase que tu as répétée.",
}
BEGINNER_TRY_QUESTION = {
    "en": "Try answering with a phrase you practised.",
    "de": "Antworte mit einem Satz, den du geübt hast.",
    "fr": "Essaie de répondre avec une phrase que tu as répétée.",
}
BEGINNER_RECALL_QUESTIONS = {
    "en": "What was the {ordinal} phrase you just practised?",
    "de": "Wie lautete der {ordinal} Satz, den du gerade geübt hast?",
    "fr": "Quelle était la {ordinal} phrase que tu viens de répéter ?",
}
BEGINNER_ORDINALS = {
    "en": ("first", "second", "third"),
    "de": ("erste", "zweite", "dritte"),
    "fr": ("première", "deuxième", "troisième"),
}
ROLEPLAY_OPENINGS = {
    "intermediate": {
        "en": "Let’s pretend we’re in a café and I’m your waiter. What would you like to drink?",
        "de": "Stell dir vor, wir sind im Café und ich bediene dich. Was möchtest du trinken?",
        "fr": "Imagine que nous sommes dans un café et que je te sers. Qu’est-ce que tu veux boire ?",
    },
    "advanced": {
        "en": "I’m sorry, your reservation isn’t in our system and the restaurant is full. What can I do for you?",
        "de": "Es tut mir leid, Ihre Reservierung steht nicht im System und wir sind ausgebucht. Wie kann ich Ihnen helfen?",
        "fr": "Désolé, votre réservation n’apparaît pas et le restaurant est complet. Comment puis-je vous aider ?",
    },
}
PRIMARY_LANGUAGE_REQUEST = re.compile(
    r"\b(?:in (?:my|the) (?:primary|native) language|in meiner (?:mutter|haupt)sprache"
    r"|dans ma langue (?:maternelle|principale))\b",
    re.IGNORECASE,
)
QUOTED_EXAMPLE = re.compile(
    r"""["“]([^"”\n]+)["”]|„([^“\n]+)“|«([^»\n]+)»|‘([^’\n]+)’|(?<!\w)'([^'\n]+)'(?!\w)|\(([^()\n]+)\)"""
)


class LearningSettings(BaseModel):
    primary: Language
    target: Language
    level: Literal["beginner", "intermediate", "advanced"] = "beginner"
    correction: Literal["important", "requested"] = "important"


class TutorReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["prompt", "success", "clarification", "retry", "topic_change", "translation"]
    guidance: str = Field(max_length=600)
    guidance_language: Language | None = Field(default=None, exclude=True)
    practice: str = Field(max_length=1200)

    @property
    def opens_task(self) -> bool:
        return self.outcome in {"prompt", "success", "topic_change"}

    def bubbles(self, target: Language) -> list[tuple[str, Language]]:
        messages = []
        if self.guidance_language:
            messages.append((self.guidance, self.guidance_language))
        if self.practice:
            messages.append((self.practice, target))
        return messages


def _phrase_words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def _without_inline_examples(text: str, foreign: Language, *examples: str) -> str:
    """Discard inline repeats of the other bubble and clearly foreign asides."""
    known = {_phrase_words(example) for example in examples if example}

    def keep_or_omit(match: re.Match) -> str:
        quoted = next(group for group in match.groups() if group is not None)
        if _phrase_words(quoted) in known or detect_response_language(quoted, fallback="") == foreign:
            return ""
        return match.group()

    cleaned = QUOTED_EXAMPLE.sub(keep_or_omit, text)
    for example in examples:
        phrase = example.rstrip(" .!?…")
        if phrase:
            cleaned = re.sub(rf"(?<!\w){re.escape(phrase)}[.!?…]*\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([.,])", r"\1", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _generate_tutor_reply(model, system, events, text, cancel, *, beginner=False, explanation=False):
    from .slm import generate_slm

    history = []
    for event in events[-12:]:
        role, content = event["role"], event["content"][:1200]
        if history and history[-1]["role"] == role:
            history[-1]["content"] += "\n" + content
        else:
            history.append({"role": role, "content": content})
    schema = TutorReply.model_json_schema(mode="serialization")
    visible_field = "guidance" if beginner or explanation else "practice"
    schema["properties"][visible_field].update(minLength=1, maxLength=150 if beginner else 280)
    if beginner:
        schema["properties"]["practice"]["maxLength"] = 100
    raw = generate_slm(
        model, system_prompt=system,
        history=history, user_prompt=text,
        response_schema=schema, max_new_tokens=384, temperature=0.25,
        read_timeout=25, generation_timeout=25, cancel_check=cancel,
    )
    reply = TutorReply.model_validate_json(raw)
    reply.guidance = reply.guidance.strip()
    reply.practice = reply.practice.strip()
    return reply


def _beginner_reply(model, state, events, text, cancel, *, voice):
    settings, task = state["settings"], state["task"]
    primary, target = settings["primary"], settings["target"]
    repeated = state.get("repeated_phrases", [])
    questioning = state.get("task_kind") == "question"
    answered = state.get("questions_answered", 0)
    expected_answer = repeated[answered] if questioning else task
    task_words = _phrase_words(task)
    answer_words = _phrase_words(expected_answer)
    learner_words = _phrase_words(text)
    aliases = VOICE_ALIASES.get(target, {}) if voice else {}
    recognised_words = " ".join(aliases.get(word, word) for word in learner_words.split())
    exact_answer = bool(answer_words and answer_words in (learner_words, recognised_words))
    next_question = answered + 1 if questioning else 0
    next_is_question = next_question < BEGINNER_QUESTIONS if questioning else len(repeated) == BEGINNER_REPEATS - 1
    next_answer = repeated[next_question] if next_is_question else None
    system = get_beginner_tutor_prompt(
        task, primary=LANGUAGES[primary], target=LANGUAGES[target], correction=settings["correction"], repeated=repeated,
        question_answer=expected_answer if questioning else None, next_answer=next_answer,
        exact_answer=exact_answer, voice=voice,
    )

    reply = _generate_tutor_reply(model, system, events, text, cancel, beginner=True)
    reply.guidance_language = primary
    if exact_answer:
        if reply.outcome != "success":
            reply.practice = ""
        reply.outcome = "success"
    elif questioning and reply.outcome == "success" and learner_words == task_words:
        reply.outcome = "retry"
        reply.guidance = BEGINNER_TRY_QUESTION[primary]
    if reply.outcome == "prompt":
        raise ValueError("Invalid tutor response")
    if not reply.opens_task:
        if reply.outcome != "translation":
            reply.practice = task
        return reply

    reply.practice = reply.practice.split(" (", 1)[0].rstrip()
    practice_words = _phrase_words(reply.practice)
    if reply.outcome == "success" and next_answer is not None:
        # Keep the intended answer implicit even if the model fails to supply a usable question.
        if (not reply.practice.endswith("?") or reply.practice.count("?") != 1 or not practice_words
                or practice_words == task_words
                or f" {_phrase_words(next_answer)} " in f" {practice_words} "
                or (len(reply.practice) >= 16 and detect_response_language(reply.practice) != target)):
            reply.practice = BEGINNER_RECALL_QUESTIONS[target].format(ordinal=BEGINNER_ORDINALS[target][next_question])
        reply.guidance = BEGINNER_QUESTION_CUE[primary]
        state["task_kind"] = "question"
        state["repeated_phrases"] = repeated if questioning else [*repeated, task]
        state["questions_answered"] = next_question
    else:
        seen = {_phrase_words(phrase) for phrase in [*repeated, task]}
        usable_phrase = len(practice_words.split()) >= 2 and practice_words not in seen
        if reply.outcome == "success":
            if not usable_phrase or (questioning and "?" in reply.practice):
                reply.practice = next(phrase for phrase in BEGINNER_PHRASES[target] if _phrase_words(phrase) not in seen)
            reply.guidance = BEGINNER_REINFORCEMENT[primary]
        elif not usable_phrase:
            raise ValueError("A topic change needs guidance and a new phrase")
        state["task_kind"] = "repeat"
        state["questions_answered"] = 0
        if questioning:
            state["repeated_phrases"] = []
        elif reply.outcome == "success":
            state["repeated_phrases"] = [*repeated, task]
    return reply


def tutor_reply(assistant, state, events, text, cancel, *, voice=False):
    """Generate a reply and stage any beginner round changes for the turn's save."""
    model = assistant.slm_model
    if not assistant.llm_enabled or model is None:
        raise RuntimeError("Language practice needs an available AI model.")
    settings, task = state["settings"], state["task"]
    level = settings["level"]
    primary_code, target_code = settings["primary"], settings["target"]
    if not task and level == "beginner":
        state["task_kind"] = "repeat"
        return TutorReply(
            outcome="prompt", guidance=BEGINNER_INTRO[primary_code],
            guidance_language=primary_code, practice=BEGINNER_PHRASES[target_code][0],
        )
    if not task:
        return TutorReply(outcome="prompt", guidance="", practice=ROLEPLAY_OPENINGS[level][target_code])
    if level == "beginner":
        reply = _beginner_reply(model, state, events, text, cancel, voice=voice)
    else:
        requested = primary_code if PRIMARY_LANGUAGE_REQUEST.search(text) else requested_output_language(text)
        explanation_language = requested if requested in LANGUAGES and requested != target_code else None
        explanation = LANGUAGES[explanation_language] if explanation_language else None
        system = get_roleplay_tutor_prompt(
            task, primary=LANGUAGES[primary_code], target=LANGUAGES[target_code],
            correction=settings["correction"], level=level, explanation=explanation, voice=voice,
        )
        if explanation:
            text = PRIMARY_LANGUAGE_REQUEST.sub(f"in {explanation}", text)
        reply = _generate_tutor_reply(model, system, events, text, cancel, explanation=bool(explanation_language))
        if explanation_language:
            reply.outcome = "clarification"
            reply.guidance_language = explanation_language
            reply.practice = ""
        elif reply.outcome == "translation":
            reply.guidance_language = primary_code
        else:
            reply.guidance_language = None
        if reply.outcome == "prompt":
            raise ValueError("Invalid tutor response")

    help_language = reply.guidance_language or primary_code
    if help_language != target_code and (level != "beginner" or reply.opens_task or reply.outcome == "translation"):
        reply.practice = _without_inline_examples(reply.practice, help_language, reply.guidance)
    if reply.guidance_language and reply.guidance_language != target_code:
        reply.guidance = _without_inline_examples(reply.guidance, target_code, reply.practice, task)
    if reply.guidance_language and not reply.guidance:
        raise ValueError("Tutor response needs guidance")
    if (level == "beginner" or not reply.guidance_language or reply.outcome == "translation") and not reply.practice:
        raise ValueError("Tutor response needs a learning-language reply")
    return reply


def tutor_speech(assistant, satellite, parts, session):
    """Speak each bubble in its own language on the owning browser's voice stream."""
    backend = assistant._tts_backend
    if backend not in {"qwen", "pocket-tts-pytorch"}:
        return False
    sink = safe_sink(satellite.tts_sink)
    satellite.last_spoken_text = " ".join(text.lower() for text, _ in parts)
    all_spoken = True
    with satellite.tts_stream_lock:
        for text, language in parts:
            if session.cancelled:
                return False
            started = None

            def first_audio():
                nonlocal started
                started = time.monotonic()

            voice = ({"language": LANGUAGES[language]} if backend == "qwen"
                     else {"language": language, "strict_language": True})
            playback_end = assistant._tts_module.speak_stream(
                spoken_for_tts(text, language), assistant.voice_clone_prompt,
                session=session, sink=sink, tts_active_event=satellite.tts_active,
                on_first_audio=first_audio, **voice,
            )
            if started is None:
                all_spoken = False
            elif not session.cancelled and playback_end is not None:
                satellite.last_turn_end = max(started, satellite.last_turn_end) + max(0, playback_end - started)
    return all_spoken
