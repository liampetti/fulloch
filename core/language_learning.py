"""Tool-free generation and speech for a language-learning chat."""

import re
import time
import unicodedata
from difflib import get_close_matches
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from utils.intent_catch import requested_output_language
from utils.prompts import get_beginner_tutor_prompt, get_roleplay_tutor_prompt
from utils.response_language import detect_response_language

from .learning_languages import LANGUAGES, SPEECH_BACKENDS, Language, speech_options
from .learning_phrasebook import PHRASEBOOK
from .learning_stickers import SCENARIOS
from .text_utils import spoken_for_tts

BEGINNER_OPENING = {
    "en": "Good morning!", "de": "Guten Tag!", "fr": "Bonjour à tous !", "es": "¡Buenos días!",
    "it": "Ciao a tutti!", "pt": "Bom dia!", "nl": "Hallo allemaal!",
    "zh": "早上好！", "ja": "おはようございます！", "ko": "안녕하세요!", "ru": "Доброе утро!",
}
BEGINNER_REPEAT = {
    "en": "Meaning: {meaning} Listen and repeat.",
    "de": "Bedeutung: {meaning} Hör zu und sprich nach.",
    "fr": "Sens : {meaning} Écoute et répète.",
    "es": "Significado: {meaning} Escucha y repite.",
    "it": "Significato: {meaning} Ascolta e ripeti.",
    "pt": "Significado: {meaning} Escute e repita.",
    "nl": "Betekenis: {meaning} Luister en herhaal.",
    "zh": "意思是：{meaning}听一听，跟着读。",
    "ja": "意味：{meaning}聞いて、繰り返してください。",
    "ko": "뜻: {meaning} 듣고 따라 해 보세요.",
    "ru": "Значение: {meaning} Послушай и повтори.",
}
BEGINNER_REVIEW = {
    "en": "Let's review. Listen and repeat.",
    "de": "Zur Wiederholung: Hör zu und sprich nach.",
    "fr": "Révisons. Écoute et répète.",
    "es": "Vamos a repasar. Escucha y repite.",
    "it": "Ripassiamo. Ascolta e ripeti.",
    "pt": "Vamos revisar. Escute e repita.",
    "nl": "Even oefenen. Luister en herhaal.",
    "zh": "我们来复习吧。听一听，跟着读。",
    "ja": "復習しましょう。聞いて、繰り返してください。",
    "ko": "복습해 볼까요? 듣고 따라 해 보세요.",
    "ru": "Давай вспомним. Послушай и повтори.",
}
BEGINNER_REVEAL = {
    "en": "No worries. Here's the answer. We'll come back to it.",
    "de": "Kein Problem. Hier ist die Antwort. Wir üben sie später noch einmal.",
    "fr": "Pas de souci. Voici la réponse. On y reviendra.",
    "es": "No pasa nada. Esta es la respuesta. Volveremos a practicarla.",
    "it": "Non preoccuparti. Ecco la risposta. La riprenderemo più avanti.",
    "pt": "Tudo bem. Aqui está a resposta. Vamos praticar de novo mais tarde.",
    "nl": "Geen zorgen. Hier is het antwoord. We oefenen het later nog eens.",
    "zh": "没关系。这是答案。我们以后再练习。",
    "ja": "大丈夫です。答えはこちらです。また後で練習しましょう。",
    "ko": "괜찮아요. 정답을 알려 드릴게요. 나중에 다시 연습해요.",
    "ru": "Ничего страшного. Вот ответ. Мы ещё к нему вернёмся.",
}
ROUND_FINISHED = {
    "en": "Well done! Round {count} complete.",
    "de": "Gut gemacht! Runde {count} geschafft.",
    "fr": "Bravo ! Série {count} terminée.",
    "es": "¡Muy bien! Has completado la ronda {count}.",
    "it": "Ottimo! Hai completato il turno {count}.",
    "pt": "Muito bem! Você completou a rodada {count}.",
    "nl": "Goed gedaan! Ronde {count} is klaar.",
    "zh": "做得好！第{count}轮完成了。",
    "ja": "よくできました！第{count}ラウンドが終わりました。",
    "ko": "잘했어요! {count}라운드를 마쳤어요.",
    "ru": "Отлично! Раунд {count} завершён.",
}
# Only apply these spellings to voice transcripts, and only when the full answer matches.
VOICE_ALIASES = {"de": {"hello": "hallo"}, "en": {"hallo": "hello"}}
# A round is a progress milestone, not a lesson script. Keep the pool of
# untested phrases small enough to use as speech recognition hints.
BEGINNER_QUESTIONS = 5
MAX_PENDING_PHRASES = 8
MAX_ATTEMPTS = 3
BEGINNER_TRY_QUESTION = {
    "en": "Try answering with a phrase you practised.",
    "de": "Antworte mit einem Satz, den du geübt hast.",
    "fr": "Essaie de répondre avec une phrase que tu as répétée.",
    "es": "Intenta responder con una frase que hayas practicado.",
    "it": "Prova a rispondere con una frase che hai ripetuto.",
    "pt": "Tente responder com uma frase que você praticou.",
    "nl": "Probeer te antwoorden met een zin die je hebt geoefend.",
    "zh": "试着用练习过的句子回答。",
    "ja": "練習した表現を使って答えてみましょう。",
    "ko": "연습한 표현으로 대답해 보세요.",
    "ru": "Попробуй ответить одной из фраз, которые мы повторяли.",
}
BEGINNER_RECALL_QUESTIONS = {
    "en": "How do you say “{meaning}”?",
    "de": "Wie sagst du „{meaning}“?",
    "fr": "Comment dit-on « {meaning} » ?",
    "es": "¿Cómo se dice «{meaning}»?",
    "it": "Come si dice «{meaning}»?",
    "pt": "Como se diz “{meaning}”?",
    "nl": "Hoe zeg je ‘{meaning}’?",
    "zh": "“{meaning}”怎么说？",
    "ja": "「{meaning}」は何と言いますか？",
    "ko": "“{meaning}”은 어떻게 말해요?",
    "ru": "Как сказать «{meaning}»?",
}
ROLEPLAY_RECOVERY = {
    "en": "You can say: “Could you help me?” Let's try a new scene. You're in a shop. What do you need?",
    "de": "Du kannst sagen: „Kannst du mir helfen?“ Probieren wir etwas Neues. Du bist im Laden. Was brauchst du?",
    "fr": "Tu peux dire : « Tu peux m’aider ? » Changeons de scène. Tu es dans un magasin. Que cherches-tu ?",
    "es": "Puedes decir: «¿Puedes ayudarme?». Cambiemos de escena. Estás en una tienda. ¿Qué necesitas?",
    "it": "Puoi dire: «Puoi aiutarmi?». Cambiamo scena. Sei in un negozio. Cosa ti serve?",
    "pt": "Você pode dizer: “Pode me ajudar?” Vamos mudar de cena. Você está numa loja. O que procura?",
    "nl": "Je kunt zeggen: ‘Kun je me helpen?’ Nu sta je in een winkel. Wat heb je nodig?",
    "zh": "你可以说：“你能帮我吗？”我们换个场景。你在商店里。你需要什么？",
    "ja": "「手伝ってくれますか？」と言えます。場面を変えましょう。ここはお店です。何をお探しですか？",
    "ko": "“도와주실 수 있나요?”라고 해 보세요. 이번에는 가게에 있어요. 무엇을 찾으세요?",
    "ru": "Можно сказать: «Можешь мне помочь?» Сменим обстановку. Ты в магазине. Что тебе нужно?",
}
ROLEPLAY_OPENINGS = {
    "intermediate": {
        "en": "Let’s pretend we’re in a café and I’m your waiter. What would you like to drink?",
        "de": "Stell dir vor, wir sind im Café und ich bediene dich. Was möchtest du trinken?",
        "fr": "Imagine que nous sommes dans un café et que je te sers. Qu’est-ce que tu veux boire ?",
        "es": "Imagina que estamos en una cafetería y soy tu camarero. ¿Qué quieres tomar?",
        "it": "Immagina di essere al bar. Sono il cameriere. Cosa vuoi bere?",
        "pt": "Imagine que estamos numa cafeteria e eu sou o garçom. O que você quer beber?",
        "nl": "Stel je voor dat we in een café zijn en ik je bedien. Wat wil je drinken?",
        "zh": "假设我们在咖啡馆，我是服务员。你想喝点什么？",
        "ja": "ここはカフェで、私は店員です。お飲み物は何になさいますか？",
        "ko": "여기는 카페이고 저는 직원이에요. 무엇을 마시겠어요?",
        "ru": "Представь, что мы в кафе, а я официант. Что будешь пить?",
    },
    "advanced": {
        "en": "I’m sorry, your reservation isn’t in our system and the restaurant is full. What can I do for you?",
        "de": "Es tut mir leid, Ihre Reservierung steht nicht im System und wir sind ausgebucht. Wie kann ich Ihnen helfen?",
        "fr": "Désolé, votre réservation n’apparaît pas et le restaurant est complet. Comment puis-je vous aider ?",
        "es": "Lo siento, su reserva no aparece y el restaurante está lleno. ¿En qué puedo ayudarle?",
        "it": "Mi dispiace, non trovo la sua prenotazione e il ristorante è al completo. Come posso aiutarla?",
        "pt": "Sinto muito, sua reserva não aparece no sistema e o restaurante está lotado. Como posso ajudar?",
        "nl": "Het spijt me, uw reservering staat niet in het systeem en we zitten vol. Wat kan ik voor u doen?",
        "zh": "很抱歉，系统里没有您的预订记录，而且餐厅已经满座了。请问我能为您做些什么？",
        "ja": "申し訳ございません。ご予約が確認できず、ただいま満席です。どういたしましょうか？",
        "ko": "죄송하지만 예약 내역이 없고 지금은 자리가 다 찼습니다. 어떻게 도와드릴까요?",
        "ru": "Извините, вашей брони нет в системе, а свободных столиков не осталось. Чем могу помочь?",
    },
}
SCENE_OPENINGS = {
    "cafe": ROLEPLAY_OPENINGS["intermediate"],
    "bakery": {
        "en": "Welcome to the bakery! What would you like to take home?",
        "de": "Willkommen in der Bäckerei! Was darf es sein?",
        "fr": "Bienvenue à la boulangerie ! Qu’est-ce que je vous sers ?",
        "es": "¡Bienvenido a la panadería! ¿Qué le pongo?",
        "it": "Buongiorno, siamo in panetteria. Cosa le do?",
        "pt": "Boas-vindas à nossa padaria! O que vai levar?",
        "nl": "Welkom bij de bakker! Wat mag het zijn?",
        "zh": "欢迎光临面包店！您想买点什么？",
        "ja": "いらっしゃいませ。どのパンになさいますか？",
        "ko": "저희 빵집에 오신 걸 환영합니다! 어떤 빵을 드릴까요?",
        "ru": "Добро пожаловать в пекарню! Что вам предложить?",
    },
    "train": {
        "en": "Welcome to the station. Where would you like to travel by train?",
        "de": "Willkommen am Bahnhof. Wohin möchten Sie mit dem Zug fahren?",
        "fr": "Bienvenue à la gare. Où souhaitez-vous aller en train ?",
        "es": "Bienvenido a la estación. ¿Adónde quiere viajar en tren?",
        "it": "Benvenuto in stazione. Dove vuole andare in treno?",
        "pt": "Boas-vindas à estação. Para onde quer viajar de trem?",
        "nl": "Welkom op het station. Waar wilt u met de trein naartoe?",
        "zh": "欢迎来到火车站。您想坐火车去哪里？",
        "ja": "ここは駅の切符売り場です。どちらまでですか？",
        "ko": "여기는 기차역 매표소입니다. 어디까지 가세요?",
        "ru": "Добро пожаловать на вокзал. Куда вы хотите поехать на поезде?",
    },
    "hotel": {
        "en": "Welcome to our hotel. What name is the reservation under?",
        "de": "Willkommen in unserem Hotel. Auf welchen Namen haben Sie gebucht?",
        "fr": "Bienvenue à notre hôtel. À quel nom avez-vous réservé ?",
        "es": "Bienvenido a nuestro hotel. ¿A qué nombre está la reserva?",
        "it": "Benvenuto nel nostro hotel. A che nome è la prenotazione?",
        "pt": "Boas-vindas ao nosso hotel. Em nome de quem está a reserva?",
        "nl": "Welkom in ons hotel. Op welke naam hebt u gereserveerd?",
        "zh": "欢迎入住本酒店。请问您是用什么名字预订的？",
        "ja": "当ホテルへようこそ。ご予約のお名前を伺えますか？",
        "ko": "저희 호텔에 오신 걸 환영합니다. 어떤 이름으로 예약하셨나요?",
        "ru": "Добро пожаловать в наш отель. На чьё имя забронирован номер?",
    },
    "shopping": {
        "en": "Welcome to our shop! What are you looking for today?",
        "de": "Willkommen in unserem Laden! Was suchen Sie heute?",
        "fr": "Bienvenue dans notre magasin ! Que cherchez-vous aujourd’hui ?",
        "es": "¡Bienvenido a nuestra tienda! ¿Qué busca hoy?",
        "it": "Benvenuto nel nostro negozio! Cosa cerca oggi?",
        "pt": "Boas-vindas à nossa loja! O que procura hoje?",
        "nl": "Welkom in onze winkel! Waar bent u vandaag naar op zoek?",
        "zh": "欢迎光临本店！您今天想买点什么？",
        "ja": "いらっしゃいませ。今日は何をお探しですか？",
        "ko": "저희 매장에 오신 걸 환영합니다! 오늘은 무엇을 찾으세요?",
        "ru": "Добро пожаловать в наш магазин! Что вы сегодня ищете?",
    },
    "directions": {
        "en": "You look a little lost. Where are you trying to go?",
        "de": "Sie sehen etwas verloren aus. Wohin möchten Sie denn?",
        "fr": "Vous avez l’air un peu perdu. Où voulez-vous aller ?",
        "es": "Parece que se ha perdido. ¿Adónde quiere ir?",
        "it": "Mi sembra che abbia perso la strada. Dove vuole andare?",
        "pt": "Parece que você se perdeu. Aonde quer ir?",
        "nl": "Volgens mij bent u verdwaald. Waar wilt u naartoe?",
        "zh": "您好像迷路了。您想去哪里？",
        "ja": "道に迷われたようですね。どちらに行きたいですか？",
        "ko": "길을 잃으신 것 같네요. 어디로 가시려고 해요?",
        "ru": "Кажется, вы заблудились. Куда вам нужно попасть?",
    },
    "restaurant": ROLEPLAY_OPENINGS["advanced"],
    "airport": {
        "en": "Welcome to the airport check-in desk. Which flight are you taking?",
        "de": "Willkommen am Check-in-Schalter. Welchen Flug nehmen Sie?",
        "fr": "Bienvenue au comptoir d’enregistrement. Quel vol prenez-vous ?",
        "es": "Bienvenido al mostrador de facturación. ¿Qué vuelo va a tomar?",
        "it": "Benvenuto al banco del check-in. Quale volo deve prendere?",
        "pt": "Boas-vindas ao balcão de check-in. Qual é o seu voo?",
        "nl": "Welkom bij de incheckbalie. Welke vlucht neemt u?",
        "zh": "欢迎来到机场值机柜台。请问您乘坐哪个航班？",
        "ja": "こちらは空港のチェックインカウンターです。どの便にご搭乗ですか？",
        "ko": "여기는 공항 탑승 수속 창구입니다. 어느 항공편을 이용하시나요?",
        "ru": "Добро пожаловать на стойку регистрации. Каким рейсом вы летите?",
    },
}
PRIMARY_LANGUAGE_REQUEST = re.compile(
    r"\b(?:in (?:my|the) (?:primary|native) language|in meiner (?:mutter|haupt)sprache"
    r"|dans ma langue (?:maternelle|principale)|en mi (?:lengua materna|idioma (?:nativo|principal))"
    r"|nella mia (?:madrelingua|lingua madre)|(?:na|em) minha língua materna|in mijn moedertaal"
    r"|на (?:моём |моем )?родном языке)\b|用(?:我的)?母语|母語で|모국어로",
    re.IGNORECASE,
)
# Learn-only requests, including languages not installed as assistant intent packs.
EXPLANATION_REQUESTS = {
    "es": r"\ben español\b", "it": r"\bin italiano\b", "pt": r"\bem português\b",
    "nl": r"\bin het Nederlands\b", "zh": r"用中文|用汉语", "ja": r"日本語で",
    "ko": r"\b(?:in|into|to) Korean\b|한국어로",
    "ru": r"\b(?:(?:in|into|to) Russian|на русском|по-русски)\b",
}


def _explanation_request(text, primary):
    if PRIMARY_LANGUAGE_REQUEST.search(text):
        return primary
    requested = requested_output_language(text)
    if requested:
        return requested.split("-")[0]
    return next((code for code, pattern in EXPLANATION_REQUESTS.items() if re.search(pattern, text, re.I)), None)


_PUNCTUATION = " .!?…。！？¿¡"
_CJK = r"\u3400-\u9fff\u3040-\u30ff\uac00-\ud7a3"
_CJK_SCRIPTS = {"zh": r"[\u3400-\u9fff]", "ja": r"[\u3040-\u30ff]", "ko": r"[가-힣]"}
QUOTED_EXAMPLE = re.compile(
    r"""["“]([^"”\n]+)["”]|„([^“\n]+)“|«([^»\n]+)»|‘([^’\n]+)’|(?<!\w)'([^'\n]+)'(?!\w)|\(([^()\n]+)\)"""
    r"|「([^」\n]+)」|『([^』\n]+)』|（([^（）\n]+)）"
)


class LearningSettings(BaseModel):
    primary: Language
    target: Language
    level: Literal["beginner", "intermediate", "advanced"] = "beginner"
    correction: Literal["important", "requested"] = "important"
    scenario: str | None = None

    @field_validator("scenario")
    @classmethod
    def validate_scenario(cls, value):
        if value is not None and value not in SCENARIOS:
            raise ValueError("Unknown scenario")
        return value


class TutorReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["prompt", "success", "clarification", "retry", "topic_change", "translation"]
    guidance: str = Field(max_length=600)
    guidance_language: Language | None = Field(default=None, exclude=True)
    practice: str = Field(max_length=1200)
    _answer: str = PrivateAttr(default="")
    _practice_language: Language | None = PrivateAttr(default=None)

    @property
    def opens_task(self) -> bool:
        return self.outcome in {"prompt", "success", "topic_change"}

    def bubbles(self, target: Language) -> list[tuple[str, Language]]:
        messages = []
        if self._answer and self.guidance_language:
            # Keep the revealed phrase out of the primary-language voice and
            # out of practice, which becomes the next task on save.
            messages.append((BEGINNER_REVEAL[self.guidance_language], self.guidance_language))
            messages.append((self._answer, target))
        if self.guidance_language and self.guidance:
            messages.append((self.guidance, self.guidance_language))
        if self.practice:
            messages.append((self.practice, self._practice_language or target))
        return messages


class BeginnerReply(TutorReply):
    # Older or JSON-only clients may omit the plan. The local fallback can
    # still deliver a grounded exercise without a second generation.
    exercise: Literal["teach", "review", "recall", "dialogue", "complete"] | None = None
    answer: str = Field(default="", max_length=100)
    meaning: str = Field(default="", max_length=150)


def _phrase_words(text: str) -> str:
    # Fold Latin accents, not meaningful marks such as kana voicing or Russian
    # й. Keep Hangul syllables composed and tolerate variable ASR segmentation.
    folded = unicodedata.normalize("NFKC", text.casefold()).replace("ё", "е")
    folded = "".join(
        unicodedata.normalize("NFD", c)[0] if "LATIN" in unicodedata.name(c, "") and c != "ñ" else c
        for c in folded
    )
    words = " ".join(re.findall(r"[^\W_]+", folded))
    return re.sub(rf"(?<=[{_CJK}]) (?=[{_CJK}])", "", words)


BEGINNER_PHRASES = {
    language: {
        _phrase_words(row[language]): row for row in PHRASEBOOK
        if language in _CJK_SCRIPTS or len(_phrase_words(row[language]).split()) >= 2
    }
    for language in LANGUAGES
}


def _one_edit(a: str, b: str) -> bool:
    """One insertion, deletion, substitution or adjacent transposition."""
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))
    if len(a) != len(b):
        return a[i:] == b[i + 1:]
    return a[i + 1:] == b[i + 1:] or (
        a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]
    )


def _matches_answer(expected, heard, target, voice):
    if expected == heard:
        return bool(expected)
    if not voice:
        return False
    words, transcript = expected.split(), heard.split()
    if not words or len(words) != len(transcript):
        return False
    aliases = VOICE_ALIASES.get(target, {})
    # Don't turn tiny function words or arbitrary single-word guesses into
    # a pass. A legacy one-word exercise still gets its explicit aliases.
    return all(
        word == spoken or word == aliases.get(spoken)
        or (len(words) > 1 and min(len(word), len(spoken)) >= 3 and _one_edit(word, spoken))
        for word, spoken in zip(words, transcript, strict=True)
    )


def learning_phrases(state):
    """Only bias toward the current round's answers, never the tutor's questions."""
    if state["settings"]["level"] != "beginner":
        return ()
    phrases = list(state.get("repeated_phrases", []))
    if state.get("task_kind") != "question" and state["task"]:
        phrases.append(state["task"])
    return tuple(phrase.strip(_PUNCTUATION) for phrase in phrases if phrase)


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
        phrase = example.rstrip(_PUNCTUATION)
        if phrase:
            cleaned = re.sub(rf"(?<!\w){re.escape(phrase)}[.!?…。！？]*\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([.,])", r"\1", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _lesson_context(model, system, events, text):
    """Fit recent lesson dialogue to the active client, without an extra token-count request."""
    context = getattr(model, "context_tokens", None)
    if type(context) is not int or context <= 0:
        context = 4096
    output = min(1024, max(384, context // 12))
    # Same UTF-8 estimate as turn_history.fit_prompt_history. Walk backwards
    # once instead of repeatedly trimming a potentially long saved lesson.
    remaining = (context - output - max(256, context // 10) - 40) * 3
    remaining -= len(system.encode()) + len(text.encode())
    recent = []
    for event in reversed(events):
        if event.get("source") != "learn" or event.get("role") not in {"user", "assistant"}:
            continue
        remaining -= len(event["content"].encode()) + 24
        if remaining < 0:
            break
        recent.append(event)
    history = []
    for event in reversed(recent):
        role, content = event["role"], event["content"]
        if history and history[-1]["role"] == role:
            history[-1]["content"] += "\n" + content
        else:
            history.append({"role": role, "content": content})
    return history, output


def _beginner_schema(schema, available, review, *, matched, questioning, local):
    """Guide constrained decoders to choose a real answer before generating its cue."""
    fields = schema["properties"]
    outcomes = fields["outcome"]["enum"]
    outcomes.remove("prompt")
    if matched:
        fields["outcome"]["enum"] = ["success"]
    elif not questioning:
        outcomes.remove("success")
    fields["practice"]["maxLength"] = 100
    fields["guidance"]["maxLength"] = 150
    order = ["outcome", "exercise", "answer", "practice", "meaning", "guidance"]

    def plan(activities, answers):
        properties = {name: fields[name] for name in order}
        properties["exercise"] = {"type": "string", "enum": activities}
        properties["answer"] = {"type": "string", "enum": answers}
        if matched and activities == teaching:
            properties["practice"] = {**fields["practice"], "minLength": 2}
        return {**schema, "properties": properties, "required": order}

    teaching = ["teach", "review"] if review else ["teach"]
    retrieval = ["dialogue", "complete", "recall"]
    if not available:
        return plan(teaching, [""])
    if not local:
        # OpenAI structured outputs require an object at the root.
        return plan(teaching + retrieval, ["", *available])
    return {"anyOf": [plan(teaching, [""]), plan(retrieval, available)]}


def _generate_tutor_reply(model, system, events, text, cancel, *, available=None, review=(), matched=False,
                          questioning=False, explanation=False):
    from .slm import generate_slm

    history, output = _lesson_context(model, system, events, text)
    beginner = available is not None
    response = BeginnerReply if beginner else TutorReply
    schema = response.model_json_schema(mode="serialization")
    if beginner:
        schema = _beginner_schema(schema, available, review, matched=matched, questioning=questioning,
                                  local=getattr(model, "_fulloch_local_server", False))
    else:
        schema["properties"]["guidance" if explanation else "practice"].update(minLength=1, maxLength=280)
    raw = generate_slm(
        model, system_prompt=system,
        history=history, user_prompt=text,
        response_schema=schema, max_new_tokens=output, temperature=0.55,
        cancel_check=cancel,
    )
    reply = response.model_validate_json(raw)
    reply.guidance = reply.guidance.strip()
    reply.practice = reply.practice.strip()
    return reply


def _third_retry(state, reply):
    """Help and translation aren't attempts. Only saved turns commit this counter."""
    if reply.opens_task:
        state["fails"] = 0
    elif reply.outcome == "retry":
        state["fails"] = state.get("fails", 0) + 1
        if state["fails"] >= MAX_ATTEMPTS:
            state["fails"] = 0
            # Open another task without awarding credit for the missed one.
            reply.outcome = "prompt"
            return True
    return False


def _uses_target_script(text, target):
    if target == "ja":
        # Japanese may combine kana and kanji, but a Chinese sentence with
        # no kana is not a usable Japanese exercise.
        return bool(re.search(_CJK_SCRIPTS["ja"], text)) and not re.search(r"[a-zа-яё가-힣]", text, re.I)
    letters = [c for c in text if c.isalpha()]
    if target in _CJK_SCRIPTS:
        return bool(letters) and all(re.fullmatch(_CJK_SCRIPTS[target], c) for c in letters)
    script = "CYRILLIC" if target == "ru" else "LATIN"
    return bool(letters) and all(script in unicodedata.name(c, "") for c in letters)


def _short_phrase(phrase, target):
    if len(phrase) > 100 or not _uses_target_script(phrase, target):
        return False
    if target in _CJK_SCRIPTS:
        # No whitespace word boundaries in Chinese or Japanese. A short
        # Korean sentence can also consist of a single inflected word.
        return 2 <= len(_phrase_words(phrase)) <= 16
    # Keep contractions together, ignoring e.g. the spaced French question mark.
    words = re.findall(r"\w+(?:['’-]\w+)*", phrase)
    return 2 <= len(words) <= 8 and detect_response_language(phrase, fallback=target) == target


def _suggested_phrase(state, reply, excluded):
    primary, target = state["settings"]["primary"], state["settings"]["target"]
    book = BEGINNER_PHRASES[target]
    # Small models sometimes copy the app's instructions from a previous
    # bubble into the new phrase. They must not become part of the answer.
    instruction = BEGINNER_REPEAT[primary].split("{meaning}")[1].strip()
    phrase = reply.practice.removesuffix(instruction).strip()
    key = _phrase_words(phrase)
    if key not in excluded:
        if key in book and len(phrase) <= 100:
            return phrase, book[key][primary]
        if _short_phrase(phrase, target):
            # Coaching may contain encouragement or instructions; never
            # turn that into a translation on a later recall.
            meaning = reply.meaning.strip() if "meaning" in reply.model_fields_set else reply.guidance
            if primary != target:
                meaning = _without_inline_examples(meaning, target, phrase)
            if (meaning and len(meaning) <= 150 and instruction not in meaning
                    and _uses_target_script(meaning, primary)
                    and (primary == target or _phrase_words(meaning) != key)):
                return phrase, meaning
    return None


def _fallback_phrase(state, excluded):
    primary, target = state["settings"]["primary"], state["settings"]["target"]
    book = BEGINNER_PHRASES[target]
    # Rotate the fallback pool even when the model repeatedly suggests the
    # same greeting. Only the current and previous round are excluded.
    keys = list(book)
    start = state.get("rounds", 0) * BEGINNER_QUESTIONS % len(keys)
    choices = keys[start:] + keys[:start]
    # A long run of introductions may have used the entire built-in pool
    # across two rounds. Allow an older phrase, never one still in play.
    if not book.keys() - excluded:
        excluded = {_phrase_words(p) for p in [*state.get("repeated_phrases", []), state["task"]]}
    choices = [key for key in choices if key not in excluded]
    if state.get("topic") and state.get("repeated_phrases"):
        # A substitution exercise beats an unrelated greeting when the
        # model runs out of new ideas (e.g. vary a recently practised order).
        last = _phrase_words(state["repeated_phrases"][-1])
        choices = get_close_matches(last, choices, n=1, cutoff=0.5) or choices
    row = book[choices[0]]
    return row[target], row[primary]


def _repeat_phrase(state, reply, *, changing_topic=False):
    """Choose a review, a model suggestion, or a built-in phrase with its meaning."""
    primary, target = state["settings"]["primary"], state["settings"]["target"]
    meanings = state.setdefault("meanings", {})
    queue = state.setdefault("struggled", [])
    repeated = state.get("repeated_phrases", [])
    seen = {_phrase_words(p) for p in [*repeated, state["task"]]}
    reviews = [p for p in queue if _phrase_words(p) not in seen and p != reply._answer]
    if reviews and not changing_topic and reply.exercise in {None, "review"}:
        review = next((p for p in reviews if _phrase_words(p) == _phrase_words(reply.practice)), reviews[0])
        queue.remove(review)
        phrase = review
        row = BEGINNER_PHRASES[target].get(_phrase_words(review))
        meaning = row[primary] if row else meanings.get(review, "")
    else:
        if not changing_topic:
            seen.update(_phrase_words(p) for p in state.get("previous_phrases", []))
        suggestion = _suggested_phrase(state, reply, seen)
        if not suggestion and reply.exercise == "teach" and not changing_topic:
            # Prefer practising a real phrase from the current scene to
            # breaking character with an unrelated stock greeting.
            pending = repeated[state.get("questions_answered", 0):]
            if pending:
                _set_retrieval(state, reply, pending[0], use_model_cue=False)
                return
        phrase, meaning = suggestion or _fallback_phrase(state, seen)
    if meaning and meaning[-1] not in _PUNCTUATION:
        meaning += "。" if primary in {"zh", "ja"} else "."
    meanings[phrase] = meaning
    state["meanings"] = {p: meanings[p] for p in [*queue, *repeated, phrase] if p in meanings}
    reply.practice = phrase
    reply.guidance = BEGINNER_REPEAT[primary].format(meaning=meaning) if meaning else BEGINNER_REVIEW[primary]
    state["task_kind"] = "repeat"
    state.setdefault("questions_answered", 0)


def _recall_cue(state, reply, answer):
    """Use the meaning already taught, never the position of a phrase in a list."""
    primary, target = state["settings"]["primary"], state["settings"]["target"]
    row = BEGINNER_PHRASES[target].get(_phrase_words(answer), {})
    meaning = state.get("meanings", {}).get(answer) or row.get(primary)
    if primary != target and meaning and _phrase_words(meaning) != _phrase_words(answer):
        # The same French greeting covers two different answers, e.g.
        # buenos días and buenas tardes. Give enough context to choose.
        if primary == "fr" and meaning == "Bonjour !":
            meaning = "Bonjour le matin" if row.get("en") == "Good morning!" else "Bonjour l’après-midi"
        reply.guidance = ""
        reply.practice = BEGINNER_RECALL_QUESTIONS[primary].format(meaning=meaning.strip(_PUNCTUATION))
        reply._practice_language = state["task_language"] = primary
    else:
        # Same-language practice or an older review with no saved translation:
        # give a partial phrase, distinguishing e.g. こんにちは from こんばんは.
        words = answer.split()
        if target in _CJK_SCRIPTS or len(words) == 1:
            phrase = answer.strip(_PUNCTUATION)
            others = [p for p in state.get("repeated_phrases", []) if p != answer]
            size = 1
            while size < len(phrase) - 1 and any(p.startswith(phrase[:size]) for p in others):
                size += 1
            reply.practice = phrase[:size] + ("…？" if target in {"zh", "ja"} else "…?")
        else:
            reply.practice = "… " + " ".join(words[1:]).rstrip(_PUNCTUATION) + "?"


def _set_retrieval(state, reply, answer, *, use_model_cue):
    """Bind a model-authored task to a real, completed phrase for grading and review."""
    primary, target = state["settings"]["primary"], state["settings"]["target"]
    state["task_kind"] = "question"
    cue = reply.practice
    words = _phrase_words(cue)
    key = _phrase_words(answer)
    # An order repeated with a question mark is not a dialogue cue. It can
    # even be a *different* practised order than the one selected for grading.
    def contains(line, phrase):
        return phrase in line if target in _CJK_SCRIPTS else f" {phrase} " in f" {line} "

    practised = [_phrase_words(p) for p in state["repeated_phrases"]]
    leaked = any(contains(words, p) for p in practised)
    if reply.exercise == "dialogue":
        leaked |= any(contains(p, words) for p in practised)
        # A practised question is the learner's opening line. Small models
        # sometimes supply its reply and ask the learner to answer that instead.
        if answer.rstrip().endswith(("?", "？")):
            use_model_cue = False
    too_long = len(words) > 12 if target in _CJK_SCRIPTS else len(words.split()) > 8
    if reply.exercise == "complete":
        pieces = re.split(r"…|\.{3}|_{2,}", cue)
        if len(pieces) == 2:
            start, end = map(_phrase_words, pieces)
            use_model_cue = (use_model_cue and key.startswith(start) and key.endswith(end)
                             and len(start) + len(end) < len(key))
        else:
            use_model_cue = False
    # A dialogue line or a sentence with a gap need not end in a question mark.
    if (not use_model_cue or not words or leaked or too_long or words == _phrase_words(state["task"])
            or len(cue) > 100 or not _uses_target_script(cue, target)
            or (len(cue) >= 16 and detect_response_language(cue, fallback=target) != target)
            or (reply.meaning and _phrase_words(reply.meaning) != _phrase_words(state.get("meanings", {}).get(answer, "")))):
        reply.guidance = BEGINNER_TRY_QUESTION[primary]
        _recall_cue(state, reply, answer)
        return
    if not reply.guidance or key in _phrase_words(reply.guidance) or reply.exercise is None:
        reply.guidance = BEGINNER_TRY_QUESTION[primary]


def _next_exercise(state, reply, questioning):
    """Commit the previous result, then apply the proposed activity independently."""
    primary = state["settings"]["primary"]
    state.pop("task_language", None)
    reply.practice = re.split(r" \(|（", reply.practice, maxsplit=1)[0].rstrip()
    if reply.outcome == "topic_change":
        state["previous_phrases"] = [*state.get("repeated_phrases", []), state["task"]]
        state.update(repeated_phrases=[], questions_answered=0)
        _repeat_phrase(state, reply, changing_topic=True)
        return

    # The prefix holds finished retrievals; the tail contains eligible phrases.
    # Keeping the current answer at this boundary also supports existing saves.
    phrases = state.setdefault("repeated_phrases", [])
    answered = state.get("questions_answered", 0)
    if questioning:
        answered += 1
    elif reply.outcome == "success":
        phrases.append(state["task"])
    finished = answered == BEGINNER_QUESTIONS
    if finished:
        state["previous_phrases"] = phrases[:answered]
        del phrases[:answered]
        state["rounds"] = state.get("rounds", 0) + 1
        answered = 0
    state["questions_answered"] = answered
    available = phrases[answered:]
    planned = reply.exercise is not None
    retrieve = reply.exercise in {"recall", "dialogue", "complete"}
    if not planned:
        # Compatibility for a reply without a plan. Only use its practice
        # field as a question if it actually looks like a short question.
        retrieve = len(phrases) >= BEGINNER_QUESTIONS
    if available and (retrieve or len(available) >= MAX_PENDING_PHRASES):
        requested = _phrase_words(reply.answer)
        selected = next((p for p in available if _phrase_words(p) == requested), None)
        if selected:
            phrases.remove(selected)
            phrases.insert(answered, selected)
        legacy_cue = (not planned and reply.practice.endswith(("?", "？"))
                      and len(reply.practice.split()) <= 8)
        _set_retrieval(state, reply, phrases[answered], use_model_cue=bool(selected and retrieve) or legacy_cue)
    else:
        if retrieve or (not planned and finished and re.search("[?？]", reply.practice)):
            # No eligible answer. Never teach a fabricated quiz cue as a phrase.
            reply.practice = ""
        _repeat_phrase(state, reply)
    if finished:
        reply.guidance = (ROUND_FINISHED[primary].format(count=state["rounds"]) + " " + reply.guidance).strip()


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
    exact_answer = _matches_answer(answer_words, learner_words, target, voice)
    available = repeated[answered + 1:] if questioning else []
    if not questioning and exact_answer:
        available = [*repeated[answered:], task]
    review = state.get("struggled", [])[:BEGINNER_QUESTIONS]
    system = get_beginner_tutor_prompt(
        task, primary=LANGUAGES[primary], target=LANGUAGES[target], correction=settings["correction"],
        available=available, review=review,
        topic=state.get("topic"), practised=repeated,
        question_answer=expected_answer if questioning else None,
        exact_answer=exact_answer, voice=voice,
    )

    reply = _generate_tutor_reply(model, system, events, text, cancel, available=available, review=review,
                                  matched=exact_answer, questioning=questioning)
    reply.guidance_language = primary
    if exact_answer:
        if reply.outcome != "success":
            reply.practice = ""
            reply.exercise = None
            reply.answer = ""
        reply.outcome = "success"
    elif not questioning and reply.outcome == "success":
        # A JSON-only client may grade the wrong utterance. A repetition
        # needs a match before this phrase can become a future quiz answer.
        reply.outcome = "retry"
        reply.guidance = BEGINNER_REVIEW[primary]
    elif questioning and learner_words == task_words:
        reply.outcome = "retry"
        reply.guidance = BEGINNER_TRY_QUESTION[primary]
    if reply.outcome == "prompt":
        raise ValueError("Invalid tutor response")
    if _third_retry(state, reply):
        reply._answer = expected_answer
        reply.practice = ""
        reply.exercise = None
        reply.answer = ""
        queue = state.setdefault("struggled", [])
        if expected_answer not in queue:
            queue.append(expected_answer)
    if not reply.opens_task:
        if reply.outcome != "translation":
            reply.practice = task
            reply._practice_language = state.get("task_language")
            if questioning and reply.outcome == "retry" and not reply._practice_language:
                # Rephrase a confusing question (including legacy ordinal
                # prompts) while retaining its answer and attempt count.
                _recall_cue(state, reply, expected_answer)
                state["task"] = reply.practice
        return reply

    if reply.outcome == "topic_change":
        state["topic"] = text[:240]
    _next_exercise(state, reply, questioning)
    return reply


def tutor_reply(assistant, state, events, text, cancel, *, voice=False):
    """Generate a reply and stage any beginner round changes for the turn's save."""
    model = getattr(assistant, "active_model", assistant.slm_model)
    if not assistant.llm_enabled or model is None:
        raise RuntimeError("Language practice needs an available AI model.")
    settings, task = state["settings"], state["task"]
    level = settings["level"]
    primary_code, target_code = settings["primary"], settings["target"]
    if not task and level == "beginner":
        reply = BeginnerReply(
            outcome="prompt", guidance="", guidance_language=primary_code, practice=BEGINNER_OPENING[target_code],
        )
        _repeat_phrase(state, reply)
        return reply
    if not task:
        scene = settings.get("scenario") or ("cafe" if level == "intermediate" else "restaurant")
        state["scenario"] = scene
        return TutorReply(outcome="prompt", guidance="", practice=SCENE_OPENINGS[scene][target_code])
    if level == "beginner":
        reply = _beginner_reply(model, state, events, text, cancel, voice=voice)
    else:
        requested = _explanation_request(text, primary_code)
        explanation_language = requested if requested in LANGUAGES and requested != target_code else None
        explanation = LANGUAGES[explanation_language] if explanation_language else None
        system = get_roleplay_tutor_prompt(
            task, primary=LANGUAGES[primary_code], target=LANGUAGES[target_code],
            correction=settings["correction"], level=level, explanation=explanation, voice=voice,
            last_attempt=state.get("fails", 0) >= MAX_ATTEMPTS - 1,
        )
        if explanation:
            text = PRIMARY_LANGUAGE_REQUEST.sub(f"in {explanation}", text)
        elif state.get("scenario"):
            system += (
                f"\nStay in the {SCENARIOS[state['scenario']]} scene. If the learner asks to "
                "leave this scene, switch with outcome topic_change."
            )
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
        if reply.outcome == "topic_change":
            state.pop("scenario", None)
        if _third_retry(state, reply):
            last_question = re.split(r"[.?!]\s+|[。！？](?=.)", task)[-1]
            if not re.search("[?？]", reply.practice) or _phrase_words(last_question) in _phrase_words(reply.practice):
                reply.practice = ROLEPLAY_RECOVERY[target_code]
                state["scenario"] = "shopping"
                if reply.practice == task:
                    reply.practice = ROLEPLAY_OPENINGS[level][target_code]
                    state.pop("scenario", None)

    help_language = reply.guidance_language or primary_code
    if reply._practice_language:
        # A primary-language recall cue deliberately quotes the meaning. It
        # must also keep its voice and wording on a retry after resuming.
        return reply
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
    if backend not in SPEECH_BACKENDS:
        return False
    # Each bubble starts a stream, but all belong to the same reply. Use FIFO
    # backpressure: safe_sink treats a start on a full queue as an interruption
    # and would discard the previous bubble's remaining PCM and end marker.
    sink = satellite.tts_sink
    satellite.last_spoken_text = " ".join(text.lower() for text, _ in parts)
    # Voice weight downloads run in the background, so a first lesson can
    # start before every bubble's language is cached. Wait briefly for the
    # missing language(s) instead of letting strict synthesis silently skip
    # the second bubble.
    if backend == "pocket-tts-pytorch" and not session.cancelled:
        prepare = getattr(assistant._tts_module, "wait_for_speech_languages", None)
        if prepare is not None:
            prepare({language for _, language in parts}, timeout=4.0)
    all_spoken = True
    with satellite.tts_stream_lock:
        for text, language in parts:
            if session.cancelled:
                return False
            started = None

            def first_audio():
                nonlocal started
                started = time.monotonic()

            voice = speech_options(backend, language)
            if voice is None:
                all_spoken = False
                continue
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
