"""Орындаушы не ән атауы бойынша іздеу және «осы орындаушыға дыбысы ұқсас әндер» (CLAP векторлары).

CLAP дыбысты сипаттайды (көңіл-күй, аспап, темп), ал нақты орындаушыны білмейді. Сондықтан атау бойынша іздеу
файл атауларымен жүреді, ал ұқсас әндер — табылған әндердің CLAP дыбыс векторларының орташасына (центроидына)
ең жақын басқа әндер. Яғни екінші бөлік — терең оқыту моделі арқылы әннен әнге ұқсастық іздеу.

Атаулар әртүрлі жазылады: «Ninety_One», «Зұбаныш Жексенұлы» / «Zubanys_Zeksenuly», «2Rar» / «2RAR». Сондықтан
сұраныс та, атау да бір «қаңқа» түріне келтіріледі: кирилл → латын, ш/sh → s, ж/zh/j → z, қ/q → k, ы/y → i,
қос әріптер біреуге, 0–99 сандары сөзге («91» → «ninety one»). Содан кейін сөздер жуықтап салыстырылады.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

_CYR = {
    "а": "a", "ә": "a", "б": "b", "в": "v", "г": "g", "ғ": "g", "д": "d", "е": "e", "ё": "e", "ж": "z", "з": "z",
    "и": "i", "й": "i", "і": "i", "к": "k", "қ": "k", "л": "l", "м": "m", "н": "n", "ң": "n", "о": "o", "ө": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "u", "ү": "u", "ф": "f", "х": "h", "һ": "h", "ц": "s",
    "ч": "s", "ш": "s", "щ": "s", "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "iu", "я": "ia",
}
_LAT = [("sch", "s"), ("sh", "s"), ("zh", "z"), ("ch", "s"), ("kh", "h"), ("ts", "s"), ("ph", "f"), ("ck", "k"),
        ("j", "z"), ("q", "k"), ("x", "h"), ("w", "u"), ("y", "i"), ("ä", "a"), ("ö", "o"), ("ü", "u"), ("ı", "i")]
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
# Атаудағы мағынасыз бөліктер (сайт атаулары, «feat»)
_NOISE = {"feat", "ft", "featuring", "www", "lightaudio", "ru", "com", "net", "mp3", "official", "audio", "video",
          "prod", "mus", "muz", "mp", "kz"}


def _num(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])


def display_name(stem: str) -> str:
    """Файл атауын оқылатын түрге келтіру: «Ninety_One_Su_A» → «Ninety One Su A»."""
    s = re.sub(r"\((?:www\.)?[\w-]+\.(?:ru|com|net|kz)\)", "", stem)
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip(" -")


def tokens(text: str) -> list[str]:
    """Мәтін → салыстыруға арналған «қаңқа» сөздер тізімі."""
    s = text.lower()
    s = "".join(_CYR.get(ch, ch) for ch in s)
    # «2rar» → «two rar», «91» → «ninety one» (жазылуы әртүрлі сандар бірдей болсын); 100-ден үлкені өзгермейді
    s = re.sub(r"\d+", lambda m: f" {_num(int(m.group())) if int(m.group()) < 100 else m.group()} ", s)
    s = re.sub(r"c(?=[eiy])", "s", s)                                 # «beyonce» → «beyonse» (Бейонсе)
    for a, b in _LAT:
        s = s.replace(a, b)
    s = s.replace("c", "k")
    out = []
    for w in re.split(r"[^a-z0-9]+", s):
        if not w or w in _NOISE:
            continue
        out.append(re.sub(r"(.)\1+", r"\1", w))                       # қос әріптер: «akimmmich» → «akimich»
    return out


def _skeleton(w: str) -> str:
    """Дауыссыздар ғана: «britni» / «britnei» → «brtn», «spirs» / «spears» → «sprs» (кирилшемен жазылған есімдер)."""
    return re.sub(r"[aeiou]", "", w)


def _word_score(q: str, name_toks: list[str]) -> float:
    best = 0.0
    for n in name_toks:
        if q == n:
            return 1.0
        if len(q) >= 4 and n.startswith(q):
            best = max(best, 0.92)
        elif len(q) >= 3 and len(n) >= 3:
            r = SequenceMatcher(None, q, n).ratio()
            if r >= (0.9 if min(len(q), len(n)) <= 6 else 0.85):   # «dimas» ≠ «dima» (0,89)
                best = max(best, r)
            sq = _skeleton(q)
            if len(sq) >= 4 and sq == _skeleton(n):
                best = max(best, 0.88)
    return best


def match_score(query_toks: list[str], name_toks: list[str]) -> float:
    """Сұраныстың әр сөзі атаудың қай сөзіне ең жақын — соның орташасы; бір сөз мүлде сәйкес келмесе — 0.
    Бос орынсыз жазылса да («ninetyone») табылады."""
    if not query_toks or not name_toks:
        return 0.0
    qj = "".join(query_toks)
    # сөз басынан бастап («рианна» «ariana» ішінен табылмасын)
    if len(qj) >= 4 and any("".join(name_toks[i:]).startswith(qj) for i in range(len(name_toks))):
        return 1.0
    scores = [_word_score(q, name_toks) for q in query_toks]
    word = 0.0 if min(scores) < 0.75 else float(np.mean(scores))
    # бүкіл тіркес жуықтап: «ledi gaga» ≈ «lady gaga» (жеке сөздері тым қысқа)
    m, joined = len(query_toks), 0.0
    if len(qj) >= 6:
        for i in range(max(len(name_toks) - m + 1, 1)):
            r = SequenceMatcher(None, qj, "".join(name_toks[i:i + m])).ratio()
            joined = max(joined, r if r >= 0.85 else 0.0)
    return max(word, joined)


def find_by_name(index: dict, query: str, threshold: float = 0.84, k: int = 12) -> list[tuple[int, float]]:
    """Кітапханадан атауы сұранысқа сай әндер: [(индекс, ұпай)], ұпай бойынша кемімелі."""
    q = tokens(query)
    if not q or sum(len(w) for w in q) < 2:
        return []
    keys = index.get("_name_tokens")
    if keys is None:
        keys = index["_name_tokens"] = [tokens(n) for n in index["names"]]
    hits = [(i, match_score(q, t)) for i, t in enumerate(keys)]
    hits = [h for h in hits if h[1] >= threshold]
    return sorted(hits, key=lambda h: -h[1])[:k]


def similar_to(index: dict, ids: list[int], k: int = 6) -> list[tuple[int, float]]:
    """Табылған әндердің CLAP векторларының орташасына ең жақын басқа әндер: [(индекс, косинус)]."""
    E = index["emb"]
    c = E[ids].mean(0)
    c = c / (np.linalg.norm(c) + 1e-9)
    s = E @ c
    s[ids] = -np.inf
    order = np.argsort(-s)[:k]
    return [(int(i), float(s[i])) for i in order]
