"""Deezer каталогымен салыстыру: әндерді қолмен жүктемей, ашық Deezer API-дің 30 секундтық үзінділерін пайдалану.

1) search(q) — https://api.deezer.com/search (кілт қажет емес): атауы, орындаушысы, мұқабасы, 30 с үзінді сілтемесі.
2) release_dates(ids) — әр тректің шыққан күні (/track/{id}). Бір әуенді бірнеше ән қайталаса, ертерек шыққаны
   түпнұсқа болуы ықтимал — бұл «кім кімнен көшірді?» деген сұраққа көмектеседі.
3) compare(y, items) — жүктелген әнді үзінділермен салыстыру: сол жазба ма (дыбыс саусақ ізі) және әуені ұқсас па
   (хрома + OTI + Qmax, src/matching.py). Үзінділер дискіде сақталмайды: уақытша папкада өңделіп, бірден өшіріледі.

Шектеу: үзінді 30 секунд қана, ал әннің ұқсас бөлігі үзіндіге түспеуі мүмкін — «табылмады» әлі «ұқсамайды» емес.
"""
from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import matching as m

API = "https://api.deezer.com"
UA = {"User-Agent": "MusicNet-coursework/1.0"}
TIMEOUT = 8


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def _json(url: str) -> dict:
    d = json.loads(_get(url).decode("utf-8"))
    if isinstance(d, dict) and d.get("error"):
        raise RuntimeError(f"Deezer API: {d['error'].get('message', d['error'])}")
    return d


def search(q: str, limit: int = 25) -> list[dict]:
    """Мәтін бойынша іздеу (орындаушы не ән атауы). Тек 30 с үзіндісі бар тректер қайтарылады."""
    q = q.strip()
    if not q:
        return []
    d = _json(f"{API}/search?" + urllib.parse.urlencode({"q": q, "limit": min(max(limit, 1), 100)}))
    out = []
    for t in d.get("data", []):
        if not t.get("preview"):
            continue
        out.append({"id": int(t["id"]), "title": t.get("title", ""), "artist": (t.get("artist") or {}).get("name", ""),
                    "album": (t.get("album") or {}).get("title", ""), "cover": (t.get("album") or {}).get("cover_medium", ""),
                    "preview": t["preview"], "link": t.get("link", ""), "duration": int(t.get("duration") or 0)})
    return out


def release_dates(ids: list[int], workers: int = 6) -> dict[int, str]:
    """{трек id: 'YYYY-MM-DD'}; қате болса — бос жол."""
    def one(i):
        try:
            return i, _json(f"{API}/track/{i}").get("release_date", "") or ""
        except Exception:
            return i, ""
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, ids))


def fetch_previews(items: list[dict], workers: int = 6) -> list[bytes | None]:
    def one(it):
        for _ in range(2):                              # желі бір сәт үзілсе — бір рет қайталау
            try:
                return _get(it["preview"])
            except Exception:
                pass
        return None
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, items))


def compare(y: np.ndarray, sr: int, items: list[dict], audio: list[bytes | None] | None = None) -> list[dict]:
    """Жүктелген ән (y, sr) ↔ Deezer үзінділері. Әр трек үшін: hits (саусақ ізі), score (Qmax, кадр), verdict.
    verdict: «same» — сол жазба; «melody» — әуені ұқсас (Qmax ≥ MELODY_THRESHOLD ≈ 11 с қатар); «weak» — әлсіз."""
    import librosa
    if audio is None:
        audio = fetch_previews(items)
    y22 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=m.SR) if sr != m.SR else y.astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        files, keep = [], []
        for k, (it, b) in enumerate(zip(items, audio)):
            if b:
                p = Path(d) / f"{k:03d}{'.wav' if b[:4] == b'RIFF' else '.mp3'}"
                p.write_bytes(b)
                files.append(p); keep.append(k)
        if not files:
            return []
        lib = m.build_from_files(files, log=lambda *_: None)
    pos = {name: int(name) for name in lib.names}                 # файл атауы = items индексі
    ids = m.identify(lib, y22, top=len(lib.names))
    same = {r["track"] for r in m.accepted(ids)}
    hits = {r["track"]: r["hits"] for r in ids}
    mel = m.melody(lib, y22, top=len(lib.names), candidates=list(range(len(lib.names))))
    rows = []
    for r in mel:
        tr = r["track"]
        it = items[pos[lib.names[tr]]]
        verdict = "same" if tr in same else ("melody" if r["score"] >= m.MELODY_THRESHOLD else "weak")
        rows.append({**it, "score": r["score"], "span_sec": r["span_sec"], "query_sec": r["query_sec"],
                     "ref_sec": r["ref_sec"], "transpose": r["transpose"], "hits": int(hits.get(tr, 0)), "verdict": verdict})
    order = {"same": 0, "melody": 1, "weak": 2}
    rows.sort(key=lambda r: (order[r["verdict"]], -r["hits"] if r["verdict"] == "same" else -r["score"]))
    return rows




# ───────────────────────── автоматты тексеру (файл атауы бойынша) ─────────────────────────
import re

_CYR = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")
_KK2LAT = {"а": "a", "ә": "a", "б": "b", "в": "v", "г": "g", "ғ": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh",
           "з": "z", "и": "i", "й": "y", "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n", "ң": "n", "о": "o", "ө": "o",
           "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "u", "ү": "u", "ф": "f", "х": "kh", "һ": "h", "ц": "ts",
           "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "", "ы": "y", "і": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya"}
_DIGRAPH = [("shch", "щ"), ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("gh", "ғ"),
            ("yo", "ё"), ("yu", "ю"), ("ya", "я")]
_LAT2KK = {"a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "j": "ж", "k": "к", "l": "л",
           "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "w": "у",
           "x": "х", "z": "з", "ä": "ә", "ö": "ө", "ü": "ү", "ū": "ұ", "ı": "ы", "ğ": "ғ", "ñ": "ң", "ş": "ш", "ç": "ч"}
_VOWELS = set("aeiouyäöüūı")
_NOISE = re.compile(r"\b(mp3|m4a|wav|flac|ogg|official|audio|video|lyrics?|music|клип|mood|hd|hq|www\.\S+|\S+\.(ru|kz|com|net))\b",
                    re.I)


def has_cyrillic(s: str) -> bool:
    return bool(_CYR.search(s))


def kk_to_latin(s: str) -> str:
    """Қазақ кирилі → латын (іздеу үшін): «Баянсұлу Көкте» → «Bayansulu Kokte». Deezer атаулары көбіне латынша."""
    out = []
    for ch in s:
        lo = ch.lower()
        if lo in _KK2LAT:
            r = _KK2LAT[lo]
            out.append(r.capitalize() if ch != lo and r else r)
        else:
            out.append(ch)
    return "".join(out)


_EN_MARK = re.compile(r"th|w|ck|ph|oo|ee|ea|ou|c(?!h)|\wx|x\w|'s\b|[éèêàâçñõ]", re.I)
_EN_WORDS = {"the", "you", "your", "love", "my", "and", "of", "with", "feat", "ft", "version", "live", "remix", "mix",
             "remastered", "radio", "edit", "original", "baby", "girl", "night", "heart", "don't", "i'm", "it's", "one",
             "all", "for", "from", "is", "are", "we", "me", "by", "like", "yes"}


def looks_foreign(*texts: str) -> bool:
    """Латынша атау ағылшынша (не басқа шетел тілінде) ме: онда оны кирилге аудармаймыз.
    «Black or White — Michael Jackson» → True; «Sondaiym bar endi — BayanSulu» → False."""
    hits = 0
    for t_ in texts:
        if has_cyrillic(t_):
            continue
        words = re.findall(r"[a-z'éèêàâçñõ]+", t_.lower())
        hits += sum(w in _EN_WORDS for w in words)
        hits += sum(bool(_EN_MARK.search(w)) for w in words)
    return hits >= 1


def display_kk(title: str, artist: str) -> tuple[str, str]:
    """Көрсетуге арналған атау: қазақша (латынша жазылған) әндер кирилге аударылады, шетел әндері өзгеріссіз."""
    if looks_foreign(title, artist):
        return title, artist
    return latin_to_kk(title), latin_to_kk(artist)


def latin_to_kk(s: str) -> str:
    """Латын → қазақ кирилі (көрсету үшін): «Kairat Nurtas» → «Кайрат Нуртас». Кирил бар болса — өзгеріссіз.
    Ережелер жуық: латын жазуында ә/ө/ү/ұ/қ сияқты әріптер жоғалады, сондықтан аударма кейде дәл болмайды."""
    if has_cyrillic(s):
        return s
    def word(w: str) -> str:
        lo = w.lower()
        if lo == "x":                                  # «A x B» — бірлескен орындау белгісі
            return w
        if lo.startswith("ye"):                        # «Yenlik» → «Енлик»
            lo = "e" + lo[2:]
        res, i = [], 0
        while i < len(lo):
            for a, b in _DIGRAPH:
                if lo.startswith(a, i):
                    res.append(b); i += len(a)
                    break
            else:
                c = lo[i]
                prev_v = i > 0 and lo[i - 1] in _VOWELS
                nxt_v = i + 1 < len(lo) and lo[i + 1] in _VOWELS
                if c in "iy" and prev_v and not nxt_v:
                    res.append("й")
                elif c == "y":
                    res.append("й" if nxt_v else "ы")
                elif c == "i":
                    res.append("и")
                else:
                    res.append(_LAT2KK.get(c, c))
                i += 1
        r = "".join(res)
        if w.isupper() and len(w) > 1:
            return r.upper()
        if w[:1].isupper():
            # «BayanSulu» сияқты ішкі бас әріптерді сақтау: әр бас әріптен басталатын бөлікті бөлек аударамыз
            parts = re.findall(r"[A-ZÄÖÜŪĞÑŞÇ][^A-ZÄÖÜŪĞÑŞÇ]*", w)
            if len(parts) > 1 and "".join(parts) == w:
                return "".join(word(p) for p in parts)
            return r[:1].upper() + r[1:]
        return r
    return re.sub(r"[A-Za-zÄÖÜŪĞÑŞÇäöüūığñşç]+", lambda m_: word(m_.group(0)), s)


_DERIVED = re.compile(r"karaoke|instrumental|tribute|string quartet|originally performed|made famous|in the style of|"
                      r"\bcover|lullaby|piano version|backing track|minus|минус|караоке|ремикс|remix|8-bit|music box", re.I)


def is_derived(r: dict) -> bool:
    """Караоке, инструментал, кавер, ремикс сияқты туынды нұсқа ма (атауы не орындаушысы бойынша)."""
    return bool(_DERIVED.search(f"{r.get('title', '')} {r.get('artist', '')}"))


def probable_original(rows: list[dict], query: str = "") -> dict | None:
    """Ұқсас деп табылғандардың (same/melody) ішіндегі ең ерте шыққаны — түпнұсқа болуы ықтимал.
    Караоке/кавер сияқты туынды нұсқалар есепке алынбайды."""
    cand = [r for r in rows if r["verdict"] in ("same", "melody") and r.get("release_date") and not is_derived(r)]
    return min(cand, key=lambda r: r["release_date"]) if cand else None


def query_from_filename(name: str) -> str:
    """«KOKTE - BAYANSULU.mp3» → «KOKTE BAYANSULU»; жақша ішіндегі (cover, сайт атауы т.б.) мен жылдар алынады."""
    s = (Path(name).stem if name else "").replace("_", " ")
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", s)
    s = _NOISE.sub(" ", s)
    s = re.sub(r"\b(19|20)\d\d\b", " ", s)
    s = re.sub(r"[_\-–—.,;:!?#$~*\"'«»]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(re.sub(r"[\d\s]", "", s)) < 3:          # «audio», «0012» сияқты атаудан іздеу мағынасыз
        return ""
    return s


def lookup(y: np.ndarray, sr: int, filename: str, limit: int = 10, max_queries: int = 2, max_sec: float = 120.0,
           budget_sec: float = 25.0) -> dict:
    """Талдау кезіндегі автоматты тексеру: файл атауы бойынша Deezer-ден іздеп, жазбаны үзінділермен салыстыру.
    status: «found» (сол жазба не әуені ұқсас нұсқа бар), «not_found», «no_query» (атаудан сұраныс жасалмады), «error»."""
    q = query_from_filename(filename)
    if not q:
        return {"status": "no_query"}
    n = int(max_sec * sr)
    if len(y) > n:                                   # уақытты үнемдеу: әннің ортасындағы 120 с жеткілікті
        y = y[(len(y) - n) // 2:(len(y) - n) // 2 + n]
    try:
        parts = [query_from_filename(p_ + ".x") for p_ in re.split(r"\s+[-–—]\s+|_-_", Path(filename).stem)]
        words = q.split()
        cand = [q] + [p_ for p_ in parts if p_]
        if len(words) >= 3:                          # «Zhanar Dugalova Ala ketpedin» → «Zhanar Dugalova» (орындаушы)
            cand += [" ".join(words[:2]), " ".join(words[-3:]) if len(words) > 4 else " ".join(words[-2:])]
        if not has_cyrillic(q) and "q" in q.lower():  # «Aqbota» ↔ «Akbota»: Deezer-де жазылуы әртүрлі
            cand.append(re.sub("q", "k", re.sub("Q", "K", q)))
        variants = []
        for v in cand:
            for x in [v] + ([kk_to_latin(v)] if has_cyrillic(v) else []):
                if x not in variants:
                    variants.append(x)
        import time
        t0 = time.time()
        seen, checked, tried, fetched = set(), 0, 0, 0
        for v in variants:
            # талдауды ұзаққа созбау үшін: бірінші салыстыру ұзаққа созылса, екіншісін бастамаймыз
            if tried == max_queries or time.time() - t0 > (budget_sec / 2 if tried else budget_sec):
                break
            items = [it for it in search(v, limit) if it["id"] not in seen]
            if not items:
                continue
            tried += 1
            seen.update(it["id"] for it in items)
            audio = fetch_previews(items)
            fetched += sum(a is not None for a in audio)
            rows = compare(y, sr, items, audio=audio)
            checked += len(rows)
            found = [r for r in rows if r["verdict"] != "weak"]
            if not found:
                continue
            dates = release_dates([r["id"] for r in found])
            for r in found:
                r["release_date"] = dates.get(r["id"], "")
            same = next((r for r in found if r["verdict"] == "same"), None)
            return {"status": "found", "query": v, "checked": checked, "same": same,
                    "similar": [r for r in found if r["verdict"] == "melody"], "original": probable_original(found, q)}
        if tried and not fetched:                        # іздеу жұмыс істеді, бірақ бірде-бір үзінді жүктелмеді
            return {"status": "error", "query": q, "error": "үзінділер жүктелмеді"}
        return {"status": "not_found", "query": q, "checked": checked}
    except Exception as e:
        return {"status": "error", "query": q, "error": f"{type(e).__name__}: {e}"}
