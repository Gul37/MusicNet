"""Қазақша (және орысша) іздеу сұранысын CLAP түсінетін ағылшынша сипаттамаға аудару — музыкалық сөздік.

CLAP ағылшынша мәтіндерде оқытылған. Іздеу сұраныстары қысқа әрі музыкалық сөздерден тұрады («домбырамен айтылған
мұңды баяу ән»), сондықтан жалпы аудармашы модельдің орнына сөздік қолданылады: жылдам, интернетсіз, ал қазақ
музыкасына тән сөздер (домбыра, қобыз, күй, терме) дұрыс аударылады (жеңіл opus-mt-mul-en оларды бұрмалайды).

Қазақ тілі жалғамалы: «домбыра» мәтінде «домбырамен», «домбыраның» болып келеді. Сондықтан сөз түбір бойынша
танылады: сөз сөздіктегі түбірден басталса (түбір кемінде 4 әріп; қысқа түбірлерге жалғау ұзындығы шектеулі),
сол түбірдің аудармасы алынады. Алдымен көп сөзді тіркестер («әйел дауысы», «бесік жыры») тексеріледі.

Нәтиже санаттар бойынша құрастырылады: «<көңіл-күй, темп> <жанр> with <аспаптар> and <вокал>».
"""
from __future__ import annotations

import re

# санат → {түбір: ағылшынша}
MOOD = {
    "мұң": "sad", "қайғы": "sad", "көңілсіз": "sad", "көңілді": "happy cheerful", "шаттық": "joyful", "шат": "joyful",
    "қуаныш": "happy", "тыныш": "calm", "жайлы": "gentle relaxing", "сабырлы": "calm", "байсалды": "calm",
    "романтик": "romantic", "махаббат": "love", "ғашық": "love", "сүйіспеншілік": "love", "қуатты": "energetic",
    "күшті": "powerful", "энергия": "energetic", "серпінді": "energetic upbeat", "ашулы": "angry aggressive",
    "қараңғы": "dark", "үрей": "scary", "қорқынышты": "scary", "арман": "dreamy", "сағыныш": "nostalgic longing",
    "нәзік": "tender soft", "салтанатты": "solemn epic", "эпикалық": "epic", "күлкілі": "funny", "ойнақы": "playful",
    "лирикалық": "lyrical", "драмалық": "dramatic", "шабыт": "inspiring", "мейірім": "warm", "жылы": "warm", "түн": "night-time", "кеш": "evening", "қазақ": "kazakh",
    "сұлу": "beautiful", "әдемі": "beautiful", "әсерлі": "emotional", "сезім": "emotional", "мазасыз": "tense",
    # орысша
    "грустн": "sad", "печальн": "sad", "весел": "happy cheerful", "радост": "joyful", "спокойн": "calm",
    "романтичн": "romantic", "энергичн": "energetic", "мрачн": "dark", "нежн": "tender soft", "лиричн": "lyrical",
}
TEMPO = {
    "баяу": "slow", "жылдам": "fast", "шапшаң": "fast", "орташа": "medium tempo", "ақырын": "quiet soft",
    "қатты": "loud", "медленн": "slow", "быстр": "fast", "громк": "loud", "тих": "quiet",
}
GENRE = {
    "рок": "rock", "рэп": "rap", "хипхоп": "hip hop", "поп": "pop", "эстрада": "pop", "джаз": "jazz", "блюз": "blues",
    "классика": "classical", "классикалық": "classical", "электрон": "electronic", "диско": "disco",
    "метал": "heavy metal", "регги": "reggae", "кантри": "country", "халық": "folk", "дәстүрлі": "traditional folk",
    "этно": "ethnic", "опера": "opera", "хаус": "house", "техно": "techno", "лофи": "lo-fi", "эмбиент": "ambient",
    "саундтрек": "cinematic soundtrack", "кино": "cinematic soundtrack", "фильм": "cinematic soundtrack",
    "марш": "march", "вальс": "waltz", "жыр": "epic folk song", "күй": "kazakh instrumental folk piece",
    "терме": "traditional folk recitative song", "айтыс": "improvised folk song duel", "той": "festive wedding party",
    "мереке": "festive", "ретро": "retro", "ескі": "old retro", "заманауи": "modern", "ән": "song", "әуен": "melody",
    "музыка": "music", "би": "dance", "биле": "dance",
    # орысша
    "народн": "folk", "классическ": "classical", "электронн": "electronic", "танц": "dance", "песн": "song",
    "музык": "music",
}
INSTRUMENT = {
    "домбыра": "dombra, a two-string plucked folk lute", "қобыз": "kobyz, a bowed string folk instrument",
    "сыбызғы": "sybyzgy, a folk flute", "жетіген": "zither-like plucked strings", "шаңқобыз": "jaw harp",
    "дауылпаз": "frame drum", "фортепиано": "piano", "пианино": "piano", "рояль": "piano", "гитара": "guitar",
    "электрогитара": "distorted electric guitar", "акустикалық": "acoustic guitar", "скрипка": "violin",
    "виолончель": "cello", "бас": "bass", "барабан": "drums", "перкуссия": "percussion", "синтезатор": "synthesizer",
    "оркестр": "orchestra", "ішекті": "strings", "үрмелі": "wind instruments", "флейта": "flute",
    "саксофон": "saxophone", "сырнай": "accordion", "аккордеон": "accordion", "гармонь": "accordion",
    "орган": "organ", "арфа": "harp", "труба": "trumpet",
    # орысша
    "домбр": "dombra, a two-string plucked folk lute", "гитар": "guitar", "скрипк": "violin", "барабан": "drums",
}
VOCAL = {
    "әйел": "female vocals", "қыз": "female vocals", "еркек": "male vocals", "ер": "male vocals",
    "бала": "child vocals", "хор": "choir", "вокал": "vocals", "әнші": "singer", "айтыл": "sung vocals",
    "вокалсыз": "instrumental, no vocals", "сөзсіз": "instrumental, no vocals", "аспаптық": "instrumental, no vocals",
    "айқай": "screaming vocals", "сыбыр": "whispered vocals", "дауыс": "vocals",
    "женск": "female vocals", "мужск": "male vocals", "инструментальн": "instrumental, no vocals",
}
# Көп сөзді тіркестер (алдымен тексеріледі): тіркес → (санат, аударма)
PHRASES = {
    "әйел дауысы": ("vocal", "female vocals"), "ер дауысы": ("vocal", "male vocals"),
    "бесік жыры": ("genre", "lullaby"), "халық әні": ("genre", "traditional folk song"),
    "хип хоп": ("genre", "hip hop"), "сөзі жоқ": ("vocal", "instrumental, no vocals"),
    "вокалы жоқ": ("vocal", "instrumental, no vocals"), "би әуені": ("genre", "dance music"),
    "қазақ әні": ("genre", "kazakh song"), "қазақтың әні": ("genre", "kazakh song"),
}
CATS = {"mood": MOOD, "tempo": TEMPO, "genre": GENRE, "instrument": INSTRUMENT, "vocal": VOCAL}
# Мағынасыз көмекші сөздер: «танылмады» тізіміне қосылмайды
STOP = {"мен", "бен", "пен", "және", "мен", "үшін", "сияқты", "тәрізді", "ғана", "өте", "аздап", "бар", "жоқ", "бір",
        "де", "да", "та", "те", "ма", "ме", "па", "пе", "керек", "маған", "тыңдайтын", "тыңдау", "ойналған",
        "орындалған", "с", "и", "в", "на", "для", "очень", "песня", "a", "the", "with"}
_ENTRIES = sorted(((stem, cat, en) for cat, d in CATS.items() for stem, en in d.items()), key=lambda x: -len(x[0]))


def _match(word: str):
    """Сөзді түбір бойынша табу: ең ұзын сәйкес түбір. Қысқа түбірлерге (≤ 3 әріп) жалғау ұзындығы шектеулі."""
    for stem, cat, en in _ENTRIES:
        if word == stem:
            return cat, en
        if word.startswith(stem):
            extra = len(word) - len(stem)
            if len(stem) >= 4 or (len(stem) == 3 and extra <= 4) or (len(stem) == 2 and extra <= 2):
                return cat, en
    return None


def translate(text: str) -> dict:
    """Қазақша/орысша сұраныс → {"prompt": ағылшынша, "matched": [(сөз, аударма)], "unknown": [сөздер]}.
    Латын әрпімен жазылған сөздер (ағылшынша) өзгеріссіз қалады."""
    t = " " + re.sub(r"[^\w\s-]", " ", text.lower().replace("ё", "е")).replace("-", " ") + " "
    found = {c: [] for c in CATS}
    matched, latin = [], []
    for ph, (cat, en) in PHRASES.items():
        if f" {ph} " in t:
            found[cat].append(en)
            matched.append((ph, en))
            t = t.replace(f" {ph} ", " ")
    unknown = []
    for w in t.split():
        if re.fullmatch(r"[a-z0-9&]+", w):
            latin.append(w)
            continue
        m = _match(w)
        if m:
            cat, en = m
            if en not in found[cat]:
                found[cat].append(en)
            matched.append((w, en))
        elif w not in STOP and len(w) > 1:
            unknown.append(w)
    if any(v != "vocals" for v in found["vocal"]):              # «әйел дауысы» → «vocals» қайталанбасын
        found["vocal"] = [v for v in found["vocal"] if v != "vocals"]
    if latin and not matched:                                    # тек ағылшынша жазылса — өзгеріссіз
        return {"prompt": " ".join(latin), "matched": [], "unknown": unknown}
    # «ән», «әуен», «музыка» тек басқа жанр болмаса ғана негізгі сөз ретінде қолданылады
    generic = [g for g in found["genre"] if g in ("song", "melody", "music")]
    genres = [g for g in found["genre"] if g not in ("song", "melody", "music")]
    head = " ".join(genres) + (" " + generic[0] if generic and genres else "") if genres else (generic[0] if generic else "music")
    adj = " ".join(found["mood"] + found["tempo"])
    withs = found["instrument"] + found["vocal"]
    prompt = " ".join(x for x in (adj, head) if x)
    if withs:
        prompt += " with " + (", ".join(withs[:-1]) + " and " + withs[-1] if len(withs) > 1 else withs[0])
    if latin:
        prompt += ", " + " ".join(latin)
    ok = bool(matched or latin)
    return {"prompt": prompt.strip() if ok else "", "matched": matched, "unknown": unknown}


def has_cyrillic(text: str) -> bool:
    return bool(re.search(r"[а-яәіңғүұқөһё]", text.lower()))


# ───────────────────────── NLLB: еркін сөйлемдерге нейрондық аударма ─────────────────────────
# Жергілікті көшірме (curl арқылы жүктелген, 2,4 ГБ — git-ке жүктелмейді); жоқ болса — Hugging Face-тен
_LOCAL_NLLB = __import__("pathlib").Path(__file__).resolve().parent.parent / "models_nllb"
NLLB_NAME = str(_LOCAL_NLLB)
NLLB_BYTES = 2_460_000_000      # pytorch_model.bin толық көлемі (≈ 2,46 ГБ); жартылай жүктелсе — қолданылмайды


def nllb_available() -> bool:
    """NLLB тек толық жүктелген жергілікті көшірмеден іске қосылады: сайт интернеттен 2,5 ГБ жүктеп тұрып қалмауы үшін."""
    f = _LOCAL_NLLB / "pytorch_model.bin"
    return f.exists() and f.stat().st_size >= NLLB_BYTES and (_LOCAL_NLLB / "sentencepiece.bpe.model").exists()
COVERAGE = 0.6          # сөздік сөйлем сөздерінің кемінде 60 %-ын танымаса — NLLB қосылады


class Translator:
    """NLLB-200 (Costa-jussà et al., 2022): 200 тілде оқытылған Transformer кодер-декодер, 600 M параметр.
    CPU-да жылдам әрі аз жад алуы үшін Linear қабаттары int8-ке сығылады (динамикалық квантизация)."""

    def __init__(self, name: str = NLLB_NAME):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
        self.model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

    def __call__(self, text: str) -> str:
        import torch
        src = "kaz_Cyrl" if re.search(r"[әіңғүұқөһ]", text.lower()) else "rus_Cyrl"
        self.tok.src_lang = src
        with torch.no_grad():
            out = self.model.generate(**self.tok([text], return_tensors="pt"), max_new_tokens=48, num_beams=3,
                                      forced_bos_token_id=self.tok.convert_tokens_to_ids("eng_Latn"))
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


def coverage(r: dict) -> float:
    """Сөздік танған сөздердің үлесі (көмекші сөздер есептелмейді)."""
    n_ok, n_bad = len(r["matched"]), len(r["unknown"])
    return n_ok / max(n_ok + n_bad, 1)


_GENERIC = {"song", "melody", "music", "vocals", "a", "an", "the", "with", "and", "no", "of", "on", "folk", "piece"}


def _lost(en: str, nmt: str) -> bool:
    """Сөздік тапқан мағына («sad», «dombra, a two-string…») NLLB аудармасында жоқ па.
    Бір мазмұнды сөзі болса да кездессе — бар деп есептеледі («happy cheerful» → «happy» жеткілікті)."""
    words = [w for w in re.findall(r"[a-z]+", en.split(",")[0].lower()) if w not in _GENERIC]
    have = set(re.findall(r"[a-z]+", nmt.lower()))
    return bool(words) and not any(w in have or any(h.startswith(w[:5]) for h in have if len(w) >= 5) for w in words)


def smart_translate(text: str, translator=None) -> dict:
    """Алдымен сөздік; сөйлемнің көп бөлігі танылмаса — NLLB бүкіл сөйлемді аударады. Сөздік сенімді тапқан
    музыкалық сөздердің (көңіл-күй, темп, жанр, аспап, вокал) ішінен NLLB түсіріп тастағандары аудармаға қайта
    қосылады: мыс. «…мұңлы әуен» → NLLB «music from a window on a rainy day» → «…, sad».
    Нәтиже: {"prompt", "method": "dictionary" | "nllb", "restored": [...], ...}."""
    r = translate(text)
    r["method"] = "dictionary"
    if translator is None or coverage(r) >= COVERAGE:
        return r
    nmt = translator(text)
    extra = [en for en in dict.fromkeys(en for _, en in r["matched"]) if _lost(en, nmt)]
    r.update({"prompt": nmt.rstrip(".") + (", " + ", ".join(extra) if extra else ""), "method": "nllb", "nllb": nmt,
              "restored": extra})
    return r
    nmt = translator(text)
    special = [en for _, en in r["matched"] if any(k in en for k in ("dombra", "kobyz", "sybyzgy", "kazakh", "zither",
                                                                      "jaw harp", "frame drum", "lullaby"))]
    extra = [s for s in dict.fromkeys(special) if s.split(",")[0].lower() not in nmt.lower()]
    r.update({"prompt": nmt + (" — " + "; ".join(extra) if extra else ""), "method": "nllb", "nllb": nmt})
    return r


# Ағылшынша музыкалық сипаттама сөздері: «rock», «sad piano» — сипаттама, ал «the weeknd» — орындаушы аты
_EN_WORDS = ({w for d in CATS.values() for en in d.values() for w in re.findall(r"[a-z]+", en)}
             | {w for _, en in PHRASES.values() for w in re.findall(r"[a-z]+", en)}
             | set("music song songs melody chill lofi beat beats vocal vocals singer singing sung instrumental "
                   "upbeat melancholic relaxing relaxed soft quiet loud acoustic electric guitar guitars drum drums "
                   "piano strings orchestral classical hip hop rap pop rock metal jazz blues edm dance dancing "
                   "ambient synth synths female male girl boy voice voices kazakh dombra kobyz sad happy calm "
                   "romantic energetic dark slow fast heavy bass sleep sleeping study workout party night "
                   "morning summer rain by of and in for an to like some".split()))


def is_description(text: str) -> bool:
    """Сұраныс музыкалық сипаттама ма (көңіл-күй, аспап, жанр…) — әйтпесе орындаушы не ән атауы деп есептеледі."""
    if has_cyrillic(text):
        r = translate(text)
        return bool(r["matched"]) and coverage(r) >= COVERAGE
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and all(w in _EN_WORDS or w in STOP for w in words)
