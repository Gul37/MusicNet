"""Кластардың, аспаптардың атаулары мен сипаттамалары үш тілде: қазақша, орысша, ағылшынша.

Әр мән (kk, ru, en) кортежі ретінде сақталады, тілін `pick()` таңдайды.
"""
from __future__ import annotations

LANG_INDEX = {"kk": 0, "ru": 1, "en": 2}


def pick(values: tuple, lang: str) -> str:
    return values[LANG_INDEX.get(lang, 0)]


# ───────── GTZAN жанрлары және демо дыбыс кластары ─────────
NAMES = {
    "blues": ("Блюз", "Блюз", "Blues"),
    "classical": ("Классика", "Классика", "Classical"),
    "country": ("Кантри", "Кантри", "Country"),
    "disco": ("Диско", "Диско", "Disco"),
    "hiphop": ("Хип-хоп", "Хип-хоп", "Hip-hop"),
    "jazz": ("Джаз", "Джаз", "Jazz"),
    "metal": ("Метал", "Метал", "Metal"),
    "pop": ("Поп", "Поп", "Pop"),
    "reggae": ("Регги", "Регги", "Reggae"),
    "rock": ("Рок", "Рок", "Rock"),
    "pluck": ("Шертпелі (pluck)", "Щипковый (pluck)", "Pluck"),
    "bass": ("Бас", "Бас", "Bass"),
    "drums": ("Барабандар", "Ударные", "Drums"),
    "pad": ("Пад", "Пэд", "Pad"),
    "lead": ("Лид", "Лид", "Lead"),
}

INFO = {
    "blues": (
        "Блюз: баяу не орташа темп, гитара мен вокал басым. Спектрограммада айқын гармоникалар мен бірқалыпты ырғақ көрінеді.",
        "Блюз: медленный или средний темп, преобладают гитара и вокал. На спектрограмме видны чёткие гармоники и ровный ритм.",
        "Blues: slow to medium tempo, guitar and vocals up front. The spectrogram shows clear harmonics and a steady rhythm.",
    ),
    "classical": (
        "Классика: оркестр немесе фортепиано, барабан жоқтың қасы. Созылған көлденең гармоникалар көп, тік соққы сызықтары сирек, дыбыс деңгейі кең ауқымда өзгереді.",
        "Классика: оркестр или фортепиано, ударных почти нет. Много протяжённых горизонтальных гармоник, вертикальных линий ударов мало, громкость меняется в широком диапазоне.",
        "Classical: orchestra or piano, almost no drums. Long horizontal harmonics, few vertical hit lines and a wide dynamic range.",
    ),
    "country": (
        "Кантри: акустикалық гитара, вокал, қарапайым тұрақты ырғақ. Рок пен блюзге жақын стиль.",
        "Кантри: акустическая гитара, вокал, простой ровный ритм. Стиль близок к року и блюзу.",
        "Country: acoustic guitar, vocals and a simple steady beat. Close relative of rock and blues.",
    ),
    "disco": (
        "Диско: тұрақты 4/4 бас-барабан (~110–130 BPM). Тік сызықтар бірдей аралықпен қайталанады, жоғары жиілікте хэттер көрінеді.",
        "Диско: ровная бочка 4/4 (~110–130 BPM). Вертикальные линии повторяются через равные промежутки, на высоких частотах видны хэты.",
        "Disco: four-on-the-floor kick (~110–130 BPM). Evenly spaced vertical lines, hi-hats visible in the high band.",
    ),
    "hiphop": (
        "Хип-хоп: қуатты бас пен кик, речитатив. Энергия төменгі жиіліктерде шоғырланған, соққылар анық.",
        "Хип-хоп: мощный бас и бочка, речитатив. Энергия сосредоточена на низких частотах, удары чёткие.",
        "Hip-hop: heavy bass and kick, rapped vocals. Energy sits in the low end and the hits are sharp.",
    ),
    "jazz": (
        "Джаз: саксофон, фортепиано, контрабас, свинг ырғағы. Гармониялары бай, барабан жиі щеткамен жұмсақ ойналады.",
        "Джаз: саксофон, фортепиано, контрабас, свинг. Богатые гармонии, ударные часто мягкие, щётками.",
        "Jazz: saxophone, piano, double bass and a swing feel. Rich harmony, drums often played softly with brushes.",
    ),
    "metal": (
        "Метал: дисторсиялы гитаралар бүкіл жиілік бойын тығыз «шумен» толтырады, барабан жылдам. Спектрограмма жоғарыдан төменге дейін ашық түсті.",
        "Метал: гитары с дисторшном плотно заполняют весь спектр, ударные быстрые. Спектрограмма яркая сверху донизу.",
        "Metal: distorted guitars fill the whole spectrum with dense noise, fast drums. The spectrogram is bright from top to bottom.",
    ),
    "pop": (
        "Поп: вокал басым, таза өңделген дыбыс, тұрақты ырғақ. Энергия орта жиіліктерде.",
        "Поп: на первом плане вокал, чистое сведение, ровный ритм. Энергия в средних частотах.",
        "Pop: vocals up front, clean production, steady beat. Energy concentrated in the mids.",
    ),
    "reggae": (
        "Регги: әлсіз үлестерге екпін түсетін офф-бит ырғақ, айқын бас, баяу темп.",
        "Регги: офф-бит с акцентом на слабые доли, выразительный бас, медленный темп.",
        "Reggae: off-beat accents, prominent bass and a relaxed tempo.",
    ),
    "rock": (
        "Рок: электргитара, бас, барабан. Метал мен кантриге жақын стиль.",
        "Рок: электрогитара, бас, ударные. Стиль близок к металу и кантри.",
        "Rock: electric guitar, bass and drums. Neighbours metal and country.",
    ),
    "pluck": (
        "Шертілген немесе пернелі аспап (фортепиано, гитара тәрізді): тез басталып, баяу сөнетін гармоникалар.",
        "Щипковый или клавишный инструмент (как фортепиано, гитара): гармоники быстро возникают и медленно затухают.",
        "Plucked or keyed instrument (piano, guitar-like): harmonics start fast and fade slowly.",
    ),
    "bass": (
        "Бас: төменгі жиілік (40–150 Гц), баяу өзгеретін энергия.",
        "Бас: низкие частоты (40–150 Гц), энергия меняется медленно.",
        "Bass: low frequencies (40–150 Hz) with slowly changing energy.",
    ),
    "drums": (
        "Барабандар: кең жолақты шу импульстері (хэт, снейр) және төмен кик.",
        "Ударные: широкополосные шумовые импульсы (хэт, малый) и низкая бочка.",
        "Drums: broadband noise bursts (hats, snare) and a low kick.",
    ),
    "pad": (
        "Пад/синтезатор: ұзақ созылатын, баяу басталатын аккорд, тығыз гармоникалар.",
        "Пэд/синтезатор: долгий аккорд с медленной атакой и плотными гармониками.",
        "Pad/synth: a long chord with a slow attack and dense harmonics.",
    ),
    "lead": (
        "Лид/сирена: вибратомен өзгеріп тұратын жалғыз жоғары дыбыс.",
        "Лид: одиночный высокий звук с вибрато.",
        "Lead: a single high voice with vibrato.",
    ),
}

CLASS_GROUP_INFO = {
    "pluck": (
        "Шертпелі: дыбыс бірден басталып, баяу сөнеді. Спектрограммада сөнетін гармоникалар көрінеді.",
        "Щипковый: звук начинается сразу и медленно затухает. На спектрограмме видны затухающие гармоники.",
        "Pluck: the sound starts instantly and decays slowly. Fading harmonics are visible on the spectrogram.",
    ),
    "bass": (
        "Бас: энергия 40–150 Гц аралығында, спектрограмманың ең төменгі бөлігінде.",
        "Бас: энергия в диапазоне 40–150 Гц, в самой нижней части спектрограммы.",
        "Bass: energy between 40 and 150 Hz, at the very bottom of the spectrogram.",
    ),
    "drums": (
        "Барабандар: тік сызықтар, яғни кең жиілікті қысқа соққылар және ырғақ.",
        "Ударные: вертикальные линии — короткие широкополосные удары и ритм.",
        "Drums: vertical lines, i.e. short broadband hits and a rhythm.",
    ),
    "pad": (
        "Пад: баяу басталып, ұзақ созылатын тығыз аккорд. Көлденең сызықтар үзілмейді.",
        "Пэд: плотный аккорд с медленной атакой. Горизонтальные линии не прерываются.",
        "Pad: a dense chord with a slow attack. Horizontal lines run without breaks.",
    ),
    "lead": (
        "Лид: жоғарыдағы жалғыз әуен, вибратомен толқынды сызық береді.",
        "Лид: одиночная мелодия сверху, вибрато даёт волнистую линию.",
        "Lead: a single melody on top; vibrato draws a wavy line.",
    ),
}


def class_name(c: str, lang: str = "kk") -> str:
    return pick(NAMES[c], lang) if c in NAMES else c


def class_info(c: str, lang: str = "kk") -> str:
    return pick(INFO[c], lang) if c in INFO else ""


def class_group_info(c: str, lang: str = "kk") -> str:
    return pick(CLASS_GROUP_INFO[c], lang) if c in CLASS_GROUP_INFO else ""


# ───────── Квиз: оркестр аспаптары (Philharmonia Orchestra үлгілері) ─────────
QUIZ_GROUPS = {
    "bowed": ("Ішекті-ысқышты", "Смычковые струнные", "Bowed strings"),
    "plucked": ("Ішекті-шертпелі", "Щипковые струнные", "Plucked strings"),
    "woodwind": ("Ағаш үрмелі", "Деревянные духовые", "Woodwinds"),
    "brass": ("Мыс үрмелі", "Медные духовые", "Brass"),
    "percussion": ("Соқпалы", "Ударные", "Percussion"),
}

# папка → (атаулар, топ коды, AudioSet белгісі немесе None, сипаттамалар)
QUIZ_INSTRUMENTS = {
    "violin": (("Скрипка", "Скрипка", "Violin"), "bowed", "Violin, fiddle", (
        "Ішекті-ысқышты аспаптардың ең жоғары дауыстысы. Спектрограммада бай гармоникалар мен вибратоның толқынды сызықтары көрінеді.",
        "Самый высокий из смычковых. На спектрограмме видны богатые гармоники и волнистые линии вибрато.",
        "The highest of the bowed strings. Rich harmonics and wavy vibrato lines on the spectrogram.")),
    "cello": (("Виолончель", "Виолончель", "Cello"), "bowed", "Cello", (
        "Скрипкадан төмен, жылы әрі қою дыбыс. Гармоникалары тығыз, негізгі жиілігі төмен.",
        "Ниже скрипки, тёплый и густой звук. Плотные гармоники, низкая основная частота.",
        "Lower than the violin with a warm, thick tone. Dense harmonics and a low fundamental.")),
    "double_bass": (("Контрабас", "Контрабас", "Double bass"), "bowed", "Double bass", (
        "Ішекті аспаптардың ең төменгісі. Энергия төменгі жиіліктерде шоғырланған.",
        "Самый низкий из струнных. Энергия сосредоточена на низких частотах.",
        "The lowest of the strings. Energy sits in the low frequencies.")),
    "guitar": (("Гитара", "Гитара", "Guitar"), "plucked", "Acoustic guitar", (
        "Шертіп ойналады: дыбыс бірден басталып, бірте-бірте сөнеді (спектрограммада «сөнетін» сызықтар).",
        "Играют щипком: звук возникает сразу и постепенно затухает (на спектрограмме «гаснущие» линии).",
        "Played by plucking: the note starts instantly and fades away (decaying lines on the spectrogram).")),
    "mandolin": (("Мандолина", "Мандолина", "Mandolin"), "plucked", "Mandolin", (
        "Қос ішекті, жоғары әрі тез сөнетін дыбыс. Жиі тремоломен ойналады.",
        "Парные струны, высокий и быстро затухающий звук. Часто играют тремоло.",
        "Paired strings with a high, quickly decaying tone. Often played with tremolo.")),
    "banjo": (("Банджо", "Банджо", "Banjo"), "plucked", "Banjo", (
        "Барабан тәрізді корпусы бар. Дыбысы жарқын, қысқа әрі «сыңғырлаған».",
        "Корпус как у барабана. Звук яркий, короткий и звенящий.",
        "Has a drum-like body. Bright, short, ringing tone.")),
    "flute": (("Флейта", "Флейта", "Flute"), "woodwind", "Flute", (
        "Таза, жұмсақ дыбыс. Гармоникалары аз, ауаның сыбдыры естіледі.",
        "Чистый мягкий звук. Мало гармоник, слышен шум дыхания.",
        "Pure, soft tone. Few harmonics, you can hear the breath.")),
    "clarinet": (("Кларнет", "Кларнет", "Clarinet"), "woodwind", "Clarinet", (
        "Тақ гармоникалар басым, жұмсақ әрі «қуыс» тембр.",
        "Преобладают нечётные гармоники, мягкий «полый» тембр.",
        "Odd harmonics dominate, giving a soft, hollow tone.")),
    "saxophone": (("Саксофон", "Саксофон", "Saxophone"), "woodwind", "Saxophone", (
        "Корпусы металл болса да, қамыспен ойналатын ағаш үрмелі аспап. Тембрі ашық, адам дауысына ұқсас.",
        "Корпус металлический, но это деревянный духовой с тростью. Тембр открытый, похож на голос.",
        "Metal body, but a reed woodwind. Open tone that resembles a human voice.")),
    "oboe": (("Гобой", "Гобой", "Oboe"), "woodwind", None, (
        "Қос қамысты аспап. Тембрі өткір, мұрыннан шыққан дыбысқа ұқсас.",
        "Инструмент с двойной тростью. Тембр резкий, немного «носовой».",
        "Double-reed instrument with a sharp, slightly nasal tone.")),
    "trumpet": (("Керней (труба)", "Труба", "Trumpet"), "brass", "Trumpet", (
        "Жоғары, жарқын әрі қуатты дыбыс. Жоғары гармоникалары күшті.",
        "Высокий, яркий и мощный звук. Сильные верхние гармоники.",
        "High, bright and powerful. Strong upper harmonics.")),
    "trombone": (("Тромбон", "Тромбон", "Trombone"), "brass", "Trombone", (
        "Кернейден төмен. Дыбыс биіктігі кулисаны жылжыту арқылы өзгереді.",
        "Ниже трубы. Высота меняется движением кулисы.",
        "Lower than the trumpet. Pitch changes by moving the slide.")),
    "french_horn": (("Валторна", "Валторна", "French horn"), "brass", "French horn", (
        "Жұмсақ, дөңгелек әрі алыстан естілгендей мыс дыбыс.",
        "Мягкий, округлый медный звук, будто издалека.",
        "Soft, round brass sound that seems to come from afar.")),
    "tuba": (("Туба", "Туба", "Tuba"), "brass", None, (
        "Мыс үрмелі аспаптардың ең төменгісі.",
        "Самый низкий из медных духовых.",
        "The lowest of the brass family.")),
    "snare_drum": (("Малый барабан", "Малый барабан", "Snare drum"), "percussion", "Snare drum", (
        "Құрғақ, өткір соққы. Барлық жиілікті қамтитын қысқа шу.",
        "Сухой резкий удар. Короткий шум во всём диапазоне частот.",
        "Dry, sharp hit. A short burst of noise across all frequencies.")),
    "bass_drum": (("Үлкен барабан", "Большой барабан", "Bass drum"), "percussion", "Bass drum", (
        "Терең, төмен жиілікті соққы.",
        "Глубокий низкочастотный удар.",
        "Deep, low-frequency hit.")),
    "cymbals": (("Тарелкалар", "Тарелки", "Cymbals"), "percussion", "Cymbal", (
        "Ұзақ сыңғырлайтын, жоғары жиілікті шу.",
        "Долго звенящий высокочастотный шум.",
        "Long, ringing high-frequency noise.")),
    "tambourine": (("Бубен", "Бубен", "Tambourine"), "percussion", "Tambourine", (
        "Сылдырмақтары бар, жоғары жиілікті сылдыр.",
        "Высокочастотный звон тарелочек.",
        "High-frequency jingle of the zils.")),
}


def quiz_instrument(folder: str, lang: str = "kk") -> tuple[str, str, str | None, str]:
    """Қайтарады: (атауы, тобы, AudioSet белгісі, сипаттамасы)."""
    names, group, label, desc = QUIZ_INSTRUMENTS[folder]
    return pick(names, lang), pick(QUIZ_GROUPS[group], lang), label, pick(desc, lang)


# ───────── AudioSet аспаптары (src/instruments.py ішіндегі тізім) ─────────
INSTRUMENT_GROUPS = {
    "voice": ("Дауыс", "Голос", "Voice"),
    "plucked": ("Шертпелі ішекті", "Щипковые струнные", "Plucked strings"),
    "keys": ("Пернелі", "Клавишные", "Keyboards"),
    "percussion": ("Соқпалы", "Ударные", "Percussion"),
    "ensemble": ("Ансамбль", "Ансамбль", "Ensemble"),
    "bowed": ("Ысқышпен ойналатын", "Смычковые", "Bowed strings"),
    "wind": ("Үрмелі", "Духовые", "Winds"),
}

INSTRUMENT_NAMES = {
    "Singing": ("Вокал (ән)", "Вокал (пение)", "Singing"),
    "Male singing": ("Ер дауысы", "Мужской вокал", "Male vocals"),
    "Female singing": ("Әйел дауысы", "Женский вокал", "Female vocals"),
    "Rapping": ("Рэп", "Рэп", "Rap"),
    "Choir": ("Хор", "Хор", "Choir"),
    "Guitar": ("Гитара", "Гитара", "Guitar"),
    "Electric guitar": ("Электргитара", "Электрогитара", "Electric guitar"),
    "Acoustic guitar": ("Акустикалық гитара", "Акустическая гитара", "Acoustic guitar"),
    "Bass guitar": ("Бас-гитара", "Бас-гитара", "Bass guitar"),
    "Steel guitar, slide guitar": ("Слайд-гитара", "Слайд-гитара", "Slide guitar"),
    "Banjo": ("Банджо", "Банджо", "Banjo"),
    "Mandolin": ("Мандолина", "Мандолина", "Mandolin"),
    "Ukulele": ("Укулеле", "Укулеле", "Ukulele"),
    "Sitar": ("Ситар", "Ситар", "Sitar"),
    "Zither": ("Цитра", "Цитра", "Zither"),
    "Harp": ("Арфа", "Арфа", "Harp"),
    "Piano": ("Фортепиано", "Фортепиано", "Piano"),
    "Electric piano": ("Электрпиано", "Электропиано", "Electric piano"),
    "Organ": ("Орган", "Орган", "Organ"),
    "Hammond organ": ("Хаммонд органы", "Орган Хаммонда", "Hammond organ"),
    "Synthesizer": ("Синтезатор", "Синтезатор", "Synthesizer"),
    "Harpsichord": ("Клавесин", "Клавесин", "Harpsichord"),
    "Accordion": ("Аккордеон", "Аккордеон", "Accordion"),
    "Drum kit": ("Барабан қондырғысы", "Ударная установка", "Drum kit"),
    "Drum machine": ("Драм-машина", "Драм-машина", "Drum machine"),
    "Snare drum": ("Малый барабан (снейр)", "Малый барабан", "Snare drum"),
    "Bass drum": ("Бас-барабан", "Бас-барабан", "Bass drum"),
    "Hi-hat": ("Хай-хэт", "Хай-хэт", "Hi-hat"),
    "Cymbal": ("Тарелка", "Тарелка", "Cymbal"),
    "Tambourine": ("Бубен", "Бубен", "Tambourine"),
    "Tabla": ("Табла", "Табла", "Tabla"),
    "Timpani": ("Литавра", "Литавры", "Timpani"),
    "Marimba, xylophone": ("Ксилофон / маримба", "Ксилофон / маримба", "Marimba / xylophone"),
    "Vibraphone": ("Вибрафон", "Вибрафон", "Vibraphone"),
    "Glockenspiel": ("Колокольчиктер", "Колокольчики", "Glockenspiel"),
    "Orchestra": ("Оркестр", "Оркестр", "Orchestra"),
    "String section": ("Ішекті аспаптар тобы", "Струнная группа", "String section"),
    "Violin, fiddle": ("Скрипка", "Скрипка", "Violin"),
    "Cello": ("Виолончель", "Виолончель", "Cello"),
    "Double bass": ("Контрабас", "Контрабас", "Double bass"),
    "Trumpet": ("Керней (труба)", "Труба", "Trumpet"),
    "Trombone": ("Тромбон", "Тромбон", "Trombone"),
    "French horn": ("Валторна", "Валторна", "French horn"),
    "Saxophone": ("Саксофон", "Саксофон", "Saxophone"),
    "Flute": ("Флейта", "Флейта", "Flute"),
    "Clarinet": ("Кларнет", "Кларнет", "Clarinet"),
    "Harmonica": ("Губная гармоника", "Губная гармоника", "Harmonica"),
    "Bagpipes": ("Волынка", "Волынка", "Bagpipes"),
}

INSTRUMENT_LEVELS = {
    "clear": ("анық", "чётко", "clear"),
    "likely": ("ықтимал", "вероятно", "likely"),
    "weak": ("әлсіз белгі", "слабый след", "faint"),
}


def instrument_name(label: str, lang: str = "kk") -> str:
    return pick(INSTRUMENT_NAMES[label], lang) if label in INSTRUMENT_NAMES else label


def instrument_group(code: str, lang: str = "kk") -> str:
    return pick(INSTRUMENT_GROUPS[code], lang) if code in INSTRUMENT_GROUPS else code


def instrument_level(code: str, lang: str = "kk") -> str:
    return pick(INSTRUMENT_LEVELS[code], lang) if code in INSTRUMENT_LEVELS else code
