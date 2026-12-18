"""Parallel beginner phrases. Each row can be read in either direction."""

PHRASEBOOK = (
    {
        "en": "Good afternoon!", "de": "Guten Tag!", "fr": "Bonjour !", "es": "¡Buenas tardes!",
        "it": "Buon pomeriggio!", "pt": "Boa tarde!", "nl": "Goedemiddag!",
        "zh": "下午好！", "ja": "こんにちは！", "ko": "안녕하세요!", "ru": "Добрый день!",
    },
    {
        "en": "Good morning!", "de": "Guten Morgen!", "fr": "Bonjour !", "es": "¡Buenos días!",
        "it": "Buongiorno!", "pt": "Bom dia!", "nl": "Goedemorgen!",
        "zh": "早上好！", "ja": "おはようございます！", "ko": "좋은 아침이에요!", "ru": "Доброе утро!",
    },
    {
        "en": "Hello everyone!", "de": "Hallo zusammen!", "fr": "Bonjour à tous !", "es": "¡Hola a todos!",
        "it": "Ciao a tutti!", "pt": "Olá a todos!", "nl": "Hallo allemaal!",
        "zh": "大家好！", "ja": "皆さん、こんにちは！", "ko": "여러분, 안녕하세요!", "ru": "Всем привет!",
    },
    {
        "en": "Good evening!", "de": "Guten Abend!", "fr": "Bonsoir !", "es": "¡Buenas noches!",
        "it": "Buonasera!", "pt": "Boa noite!", "nl": "Goedenavond!",
        "zh": "晚上好！", "ja": "こんばんは！", "ko": "좋은 저녁이에요!", "ru": "Добрый вечер!",
    },
    {
        "en": "Nice to meet you.", "de": "Schön, dich kennenzulernen.", "fr": "Ravi de te rencontrer.",
        "es": "Mucho gusto.", "it": "Piacere di conoscerti.", "pt": "Prazer em conhecer você.",
        "nl": "Leuk je te ontmoeten.", "zh": "很高兴认识你。", "ja": "はじめまして。",
        "ko": "만나서 반가워요.", "ru": "Приятно познакомиться.",
    },
    {
        "en": "Thank you very much.", "de": "Vielen Dank.", "fr": "Merci beaucoup.", "es": "Muchas gracias.",
        "it": "Grazie mille.", "pt": "Muito obrigado.", "nl": "Heel erg bedankt.",
        "zh": "非常感谢。", "ja": "ありがとうございます。", "ko": "정말 감사합니다.", "ru": "Большое спасибо.",
    },
    {
        "en": "See you soon.", "de": "Bis bald.", "fr": "À bientôt.", "es": "Hasta pronto.",
        "it": "A presto.", "pt": "Até logo.", "nl": "Tot snel.",
        "zh": "回头见。", "ja": "また会いましょう。", "ko": "곧 다시 만나요.", "ru": "До скорой встречи.",
    },
    {
        "en": "Have a nice day.", "de": "Einen schönen Tag noch.", "fr": "Bonne journée !",
        "es": "Que tengas un buen día.", "it": "Buona giornata.", "pt": "Tenha um bom dia.",
        "nl": "Fijne dag nog.", "zh": "祝你今天愉快。", "ja": "よい一日を。",
        "ko": "좋은 하루 보내세요.", "ru": "Хорошего дня!",
    },
    {
        "en": "See you tomorrow.", "de": "Bis morgen.", "fr": "À demain.", "es": "Hasta mañana.",
        "it": "A domani.", "pt": "Até amanhã.", "nl": "Tot morgen.",
        "zh": "明天见。", "ja": "また明日。", "ko": "내일 봐요.", "ru": "До завтра.",
    },
    {
        "en": "How are you?", "de": "Wie geht es dir?", "fr": "Comment ça va ?", "es": "¿Cómo estás?",
        "it": "Come stai?", "pt": "Como você está?", "nl": "Hoe gaat het met je?",
        "zh": "你好吗？", "ja": "お元気ですか？", "ko": "잘 지내세요?", "ru": "Как дела?",
    },
    {
        "en": "I'm fine.", "de": "Mir geht es gut.", "fr": "Je vais bien.", "es": "Estoy bien.",
        "it": "Sto bene.", "pt": "Estou bem.", "nl": "Het gaat goed met mij.",
        "zh": "我很好。", "ja": "元気です。", "ko": "잘 지내요.", "ru": "У меня всё хорошо.",
    },
    {
        "en": "My name is Anna.", "de": "Ich heiße Anna.", "fr": "Je m'appelle Anna.", "es": "Me llamo Ana.",
        "it": "Mi chiamo Anna.", "pt": "Meu nome é Ana.", "nl": "Ik heet Anna.",
        "zh": "我叫安娜。", "ja": "アンナです。", "ko": "제 이름은 안나예요.", "ru": "Меня зовут Анна.",
    },
    {
        "en": "I live here.", "de": "Ich wohne hier.", "fr": "J'habite ici.", "es": "Vivo aquí.",
        "it": "Abito qui.", "pt": "Eu moro aqui.", "nl": "Ik woon hier.",
        "zh": "我住在这里。", "ja": "ここに住んでいます。", "ko": "여기 살아요.", "ru": "Я живу здесь.",
    },
    {
        "en": "Where is the station?", "de": "Wo ist der Bahnhof?", "fr": "Où est la gare ?",
        "es": "¿Dónde está la estación?", "it": "Dov'è la stazione?", "pt": "Onde fica a estação?",
        "nl": "Waar is het station?", "zh": "火车站在哪里？", "ja": "駅はどこですか？",
        "ko": "기차역이 어디예요?", "ru": "Где вокзал?",
    },
    {
        "en": "One coffee, please.", "de": "Einen Kaffee, bitte.", "fr": "Un café, s'il vous plaît.",
        "es": "Un café, por favor.", "it": "Un caffè, per favore.", "pt": "Um café, por favor.",
        "nl": "Een koffie, alstublieft.", "zh": "请给我一杯咖啡。", "ja": "コーヒーを一杯ください。",
        "ko": "커피 한 잔 주세요.", "ru": "Один кофе, пожалуйста.",
    },
    {
        "en": "I'm hungry.", "de": "Ich habe Hunger.", "fr": "J'ai faim.", "es": "Tengo hambre.",
        "it": "Ho fame.", "pt": "Estou com fome.", "nl": "Ik heb honger.",
        "zh": "我饿了。", "ja": "お腹がすきました。", "ko": "배가 고파요.", "ru": "Я хочу есть.",
    },
    {
        "en": "I don't understand.", "de": "Ich verstehe nicht.", "fr": "Je ne comprends pas.",
        "es": "No entiendo.", "it": "Non capisco.", "pt": "Não entendo.", "nl": "Ik begrijp het niet.",
        "zh": "我不明白。", "ja": "分かりません。", "ko": "이해가 안 돼요.", "ru": "Я не понимаю.",
    },
    {
        "en": "Can you help me?", "de": "Kannst du mir helfen?", "fr": "Tu peux m'aider ?",
        "es": "¿Puedes ayudarme?", "it": "Puoi aiutarmi?", "pt": "Pode me ajudar?",
        "nl": "Kun je me helpen?", "zh": "你能帮我吗？", "ja": "手伝ってくれますか？",
        "ko": "도와주실 수 있나요?", "ru": "Можешь мне помочь?",
    },
    {
        "en": "How much is it?", "de": "Wie viel kostet das?", "fr": "Ça coûte combien ?",
        "es": "¿Cuánto cuesta?", "it": "Quanto costa?", "pt": "Quanto custa?", "nl": "Hoeveel kost het?",
        "zh": "这个多少钱？", "ja": "これはいくらですか？", "ko": "이거 얼마예요?", "ru": "Сколько это стоит?",
    },
    {
        "en": "No problem.", "de": "Kein Problem.", "fr": "Pas de problème.", "es": "No hay problema.",
        "it": "Nessun problema.", "pt": "Sem problema.", "nl": "Geen probleem.",
        "zh": "没问题。", "ja": "問題ありません。", "ko": "문제없어요.", "ru": "Без проблем.",
    },
    {
        "en": "One tea, please.", "de": "Einen Tee, bitte.", "fr": "Un thé, s'il vous plaît.",
        "es": "Un té, por favor.", "it": "Un tè, per favore.", "pt": "Um chá, por favor.",
        "nl": "Een thee, alstublieft.", "zh": "请给我一杯茶。", "ja": "お茶を一杯ください。",
        "ko": "차 한 잔 주세요.", "ru": "Один чай, пожалуйста.",
    },
    {
        "en": "Some water, please.", "de": "Wasser, bitte.", "fr": "De l'eau, s'il vous plaît.",
        "es": "Agua, por favor.", "it": "Dell'acqua, per favore.", "pt": "Água, por favor.",
        "nl": "Water, alstublieft.", "zh": "请给我一些水。", "ja": "お水をください。",
        "ko": "물 좀 주세요.", "ru": "Воды, пожалуйста.",
    },
    {
        "en": "The bill, please.", "de": "Die Rechnung, bitte.", "fr": "L'addition, s'il vous plaît.",
        "es": "La cuenta, por favor.", "it": "Il conto, per favore.", "pt": "A conta, por favor.",
        "nl": "De rekening, alstublieft.", "zh": "请结账。", "ja": "お会計をお願いします。",
        "ko": "계산해 주세요.", "ru": "Счёт, пожалуйста.",
    },
)
