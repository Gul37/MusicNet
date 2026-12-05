"""Бір тректі кітапханамен салыстыру: жазбаны тану және әуен ұқсастығы.

1) Жазбаны тану (audio fingerprint, Wang 2003 тәсілі). Спектрограммадағы жергілікті максимумдар
   жұпталып, (f1, f2, dt) хэштері жасалады. Сол жазбаның үзіндісі (шу қосылса да, сапасы төмендесе де)
   кітапханадағы трекпен бірдей уақыт жылжуы бар көп хэш береді. Нәтиже: «бұл — сол ән».
2) Әуен ұқсастығы — cover әндерді табудың классикалық тәсілі (Serrà және т.б., 2009):
   12 нота бойынша энергия (chroma CENS, ~0,37 с қадам) → тональдікті теңестіру (OTI: басқа
   тональдікте орындалса да салыстырылады) → өзара жақын көршілер матрицасы (cross-recurrence) →
   Qmax: матрицадағы ең ұзын диагональды жол. Ол бір жерде емес, бірнеше секунд бойы қатар
   қайталанған әуенді көрсетеді (жылдамдық аздап өзгерсе де). Нәтиже: «плагиатқа күдікті».
   Барлық кітапхананы Qmax-пен тексеру баяу болғандықтан, алдымен 8 с терезелер арқылы ең ұқсас
   тректер іріктеледі.

Кітапхана индексін жасау (бәрін қайта) немесе тек жаңа әндерді қосу:
    python -m src.matching build            # data/library
    python -m src.matching update
Тексеру:
    python -m src.matching query path/to/song.mp3
Шекті мәндерді бағалау (GTZAN-да симуляция):
    python -m src.matching evaluate --dirs data/gtzan
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter

SR = 22050
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".au"}
INDEX_PATH = Path("data/library_index.npz")
MAX_SEC = 600.0

# ── fingerprint ──
N_FFT, HOP = 2048, 512            # 93 мс терезе, 23 мс қадам
F_MAX_BIN = 465                   # ~5 кГц-ке дейін
PEAK_NEIGH = (21, 15)             # жергілікті максимум аймағы: жиілік × уақыт
PEAKS_PER_SEC = 30
FAN_OUT, DT_MAX, DF_MAX = 6, 63, 120

# ── chroma ──
CH_HOP, CH_DOWN = 2048, 4         # CENS 93 мс қадаммен есептеліп, әр 4-кадр алынады
FRAME_SEC = CH_HOP * CH_DOWN / SR  # ≈ 0,37 с
WIN, STEP = 20, 2                 # іріктеу терезесі: 20 кадр ≈ 7,4 с, қадамы ≈ 0,74 с
EMBED = 3                         # кадрларды 3-тен біріктіру (≈ 1,1 с әуен фрагменті)
KAPPA, K_MAX = 0.2, 24            # жақын көршілер: кадрлардың 20 %-ы, бірақ 24-тен көп емес
GAP_OPEN, GAP_EXT = 5.0, 1.0      # Qmax үзіліс айыппұлдары
SHORTLIST = 60                    # Qmax-пен тексерілетін тректер саны (классикалық іріктеу)
NET_SHORTLIST = 50                # гибрид: нейрондық желі (melody_net) іріктейтін тректер саны

# ── шешім шегі (evaluate нәтижесі бойынша, README / есеп 3-тарау) ──
ID_MIN_HITS = 20                  # бір жылжуда кемінде 20 хэш сәйкес келсе — сол жазба
ID_MIN_RATIO = 3.0                # және екінші орындағыдан кемінде 3 есе көп
MELODY_THRESHOLD = 30.0           # Qmax (кадр) осыдан жоғары болса (≈ 11 с қатар әуен) — плагиатқа күдікті
DUP_RATIO = 0.25                  # біріншінің кемінде ширегін берген трек сол жазбаның көшірмесі бола алады


def load(path_or_bytes, max_sec: float = MAX_SEC) -> np.ndarray:
    """Кез келген форматты (M4A-ны қоса) FFmpeg/PyAV арқылы оқиды, сәтсіз болса — librosa."""
    from .features import load_uploaded_audio
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return load_uploaded_audio(bytes(path_or_bytes), sr=SR, duration_sec=max_sec)
    try:
        with open(path_or_bytes, "rb") as fh:
            return load_uploaded_audio(fh, sr=SR, duration_sec=max_sec)
    except ValueError:   # кейбір MP3-тегі бүлінген кадрлар: libsndfile/mpg123 өткізіп жіберіп оқи алады
        y, _ = librosa.load(path_or_bytes, sr=SR, mono=True, duration=max_sec)
        if len(y) == 0:
            raise
        return y.astype(np.float32)


# ───────────────────────── жазбаны тану ─────────────────────────
def landmarks(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Хэштер (int64) және олардың уақыты (кадр)."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))[:F_MAX_BIN]
    if S.size == 0 or S.max() <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int32)
    D = librosa.amplitude_to_db(S, ref=np.max)
    peak = (maximum_filter(D, size=PEAK_NEIGH) == D) & (D > -60)
    f, t = np.nonzero(peak)
    a = D[f, t]
    # тығыздықты шектеу: әр секундта ең күшті PEAKS_PER_SEC шыңы
    sec = t * HOP // SR
    keep = np.zeros(len(t), bool)
    for s in np.unique(sec):
        idx = np.nonzero(sec == s)[0]
        keep[idx[np.argsort(-a[idx])[:PEAKS_PER_SEC]]] = True
    f, t = f[keep], t[keep]
    order = np.lexsort((f, t))
    f, t = f[order], t[order]
    hashes, times = [], []
    n = len(t)
    for i in range(n):
        taken = 0
        for j in range(i + 1, n):
            dt = t[j] - t[i]
            if dt > DT_MAX:
                break
            if dt < 1 or abs(int(f[j]) - int(f[i])) > DF_MAX:
                continue
            hashes.append((int(f[i]) << 15) | (int(f[j]) << 6) | int(dt))
            times.append(t[i])
            taken += 1
            if taken >= FAN_OUT:
                break
    return np.array(hashes, np.int64), np.array(times, np.int32)


# ───────────────────────── әуен (chroma) ─────────────────────────
def chroma(y: np.ndarray) -> np.ndarray:
    """CENS хрома, пішіні (12, T), ≈ 2,7 кадр/с. Жіңішке қадаммен есептеп, кейін сирету
    үзінді кадр шекарасына сай келмесе де белгілерді тұрақты етеді."""
    need = CH_HOP * CH_DOWN * WIN
    if len(y) < need:
        y = np.pad(y, (0, need - len(y)))
    C = librosa.feature.chroma_cens(y=y, sr=SR, hop_length=CH_HOP, win_len_smooth=9)
    return C[:, ::CH_DOWN].astype(np.float32)


def windows(C: np.ndarray, shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Іріктеу терезелері (N, 12·WIN), орталықтандырылған және нормаланған; басталу кадрлары."""
    C = np.roll(C, shift, axis=0)
    starts = np.arange(0, max(1, C.shape[1] - WIN + 1), STEP)
    X = np.stack([C[:, s:s + WIN].T.reshape(-1) for s in starts]).astype(np.float32)
    X -= X.mean(axis=1, keepdims=True)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X, starts


def embed(C: np.ndarray) -> np.ndarray:
    """Кадрларды EMBED-тен біріктіру: (T−EMBED+1, 12·EMBED), нормаланған."""
    T = C.shape[1] - EMBED + 1
    X = np.concatenate([C[:, k:k + T] for k in range(EMBED)], axis=0).T
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def oti(Cq: np.ndarray, Cr: np.ndarray) -> list[int]:
    """Optimal Transposition Index: екі тректің жалпы хрома профилін теңестіретін ең жақсы 2 жылжу."""
    gq, gr = Cq.mean(axis=1), Cr.mean(axis=1)
    scores = [float(gq @ np.roll(gr, k)) for k in range(12)]
    return list(np.argsort(scores)[::-1][:2])


def cross_recurrence(Q: np.ndarray, R: np.ndarray, kappa: float = KAPPA, k_max: int = K_MAX) -> np.ndarray:
    """Өзара жақын көршілер: i-кадрдың ең жақын κ үлесінде (≤ k_max) j бар және керісінше.
    Ұзын әндерде шексіз κ үлесі матрицаны тым тығыз етеді: ұқсас аккордтар тізбегі бар кез келген
    екі поп әні ұзын жол береді. k_max мұны шектейді."""
    S = Q @ R.T
    kq = max(1, min(k_max, int(round(kappa * S.shape[1]))))
    kr = max(1, min(k_max, int(round(kappa * S.shape[0]))))
    row_thr = -np.partition(-S, kq - 1, axis=1)[:, kq - 1:kq]
    col_thr = -np.partition(-S, kr - 1, axis=0)[kr - 1:kr, :]
    return ((S >= row_thr) & (S >= col_thr)).astype(np.uint8)


@njit(cache=True)
def qmax(B: np.ndarray, gap_open: float = GAP_OPEN, gap_ext: float = GAP_EXT):
    """Serrà (2009) Qmax: рұқсат етілген ауытқулары бар ең ұзын диагональды жол.

    Қайтарады: (ұпай, жолдың соңғы i, j)."""
    n, m = B.shape
    Qm = np.zeros((n + 2, m + 2))
    best, bi, bj = 0.0, 0, 0
    for i in range(2, n + 2):
        for j in range(2, m + 2):
            if B[i - 2, j - 2]:
                v = max(Qm[i - 1, j - 1], Qm[i - 2, j - 1], Qm[i - 1, j - 2]) + 1.0
            else:
                g1 = gap_open if i > 2 and j > 2 and B[i - 3, j - 3] else gap_ext
                g2 = gap_open if i > 3 and j > 2 and B[i - 4, j - 3] else gap_ext
                g3 = gap_open if i > 2 and j > 3 and B[i - 3, j - 4] else gap_ext
                v = max(0.0, Qm[i - 1, j - 1] - g1, Qm[i - 2, j - 1] - g2, Qm[i - 1, j - 2] - g3)
            Qm[i, j] = v
            if v > best:
                best, bi, bj = v, i - 2, j - 2
    return best, bi, bj


# ───────────────────────── кітапхана индексі ─────────────────────────
@dataclass
class Library:
    names: list[str]
    durations: np.ndarray
    fp_hash: np.ndarray
    fp_track: np.ndarray
    fp_time: np.ndarray
    ch_win: np.ndarray
    ch_track: np.ndarray
    ch_start: np.ndarray
    ch_frames: np.ndarray            # (12, барлық кадрлар) — Qmax үшін
    ch_off: np.ndarray               # i-тректің кадрлары: ch_frames[:, ch_off[i]:ch_off[i+1]]

    def frames(self, i: int) -> np.ndarray:
        return self.ch_frames[:, self.ch_off[i]:self.ch_off[i + 1]]

    def save(self, path: Path = INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, names=json.dumps(self.names, ensure_ascii=False), durations=self.durations,
                            fp_hash=self.fp_hash, fp_track=self.fp_track, fp_time=self.fp_time,
                            ch_win=self.ch_win.astype(np.float16), ch_track=self.ch_track, ch_start=self.ch_start,
                            ch_frames=self.ch_frames.astype(np.float16), ch_off=self.ch_off)

    def merged(self, other: "Library") -> "Library":
        """Екі индексті біріктіру (кітапханаға жаңа әндер қосқанда бәрін қайта есептемеу үшін)."""
        n = len(self.names)
        h = np.concatenate([self.fp_hash, other.fp_hash])
        k = np.concatenate([self.fp_track, other.fp_track + n])
        t = np.concatenate([self.fp_time, other.fp_time])
        order = np.argsort(h, kind="stable")
        off = np.concatenate([self.ch_off, other.ch_off[1:] + self.ch_off[-1]])
        return Library(self.names + other.names, np.concatenate([self.durations, other.durations]),
                       h[order], k[order], t[order],
                       np.concatenate([self.ch_win, other.ch_win]), np.concatenate([self.ch_track, other.ch_track + n]),
                       np.concatenate([self.ch_start, other.ch_start]),
                       np.concatenate([self.ch_frames, other.ch_frames], axis=1), off)

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "Library":
        z = np.load(path, allow_pickle=False)
        return cls(json.loads(str(z["names"])), z["durations"], z["fp_hash"], z["fp_track"], z["fp_time"],
                   z["ch_win"].astype(np.float32), z["ch_track"], z["ch_start"],
                   z["ch_frames"].astype(np.float32), z["ch_off"])


def track_name(path: Path) -> str:
    """data/library/Орындаушы - Ән.mp3 → «Орындаушы - Ән»; GTZAN → «GTZAN · blues.00012»."""
    if "gtzan" in [p.lower() for p in path.parts]:
        return f"GTZAN · {path.stem}"
    return path.stem


def audio_files(dirs: list[str]) -> list[Path]:
    return sorted(p for d in dirs if Path(d).exists() for p in Path(d).rglob("*")
                  if p.suffix.lower() in AUDIO_EXT)


def build(dirs: list[str], log=print) -> Library:
    files = audio_files(dirs)
    if not files:
        raise ValueError(f"Аудио файл табылмады: {', '.join(dirs)}")
    return build_from_files(files, log)


def update(dirs: list[str], path: Path = INDEX_PATH, log=print) -> tuple[Library, int]:
    """Бар индекске тек әлі кірмеген әндерді қосу. Қайтарады: (индекс, қосылған саны)."""
    if not path.exists():
        lib = build(dirs, log)
        return lib, len(lib.names)
    lib = Library.load(path)
    have = set(lib.names)
    new = [p for p in audio_files(dirs) if track_name(p) not in have]
    if not new:
        log("Жаңа ән жоқ.")
        return lib, 0
    log(f"Жаңа әндер: {len(new)}")
    try:
        add = build_from_files(new, log)
    except ValueError:            # жаңа файлдардың бірде-біреуі оқылмады
        return lib, 0
    return lib.merged(add), len(add.names)


def build_from_files(files: list[Path], log=print) -> Library:
    names, durs = [], []
    H, T, K, W, WT, WS, F = [], [], [], [], [], [], []
    t0 = time.time()
    for k, path in enumerate(files):
        try:
            y = load(str(path))
        except Exception as e:  # бүлінген файл (мыс. GTZAN jazz.00054)
            log(f"  оқылмады: {path.name} ({type(e).__name__})")
            continue
        if len(y) < SR * 3:
            log(f"  тым қысқа (3 с-тан аз): {path.name}")
            continue
        ti = len(names)
        names.append(track_name(path))
        durs.append(len(y) / SR)
        h, t = landmarks(y)
        H.append(h); T.append(t); K.append(np.full(len(h), ti, np.int32))
        C = chroma(y)
        X, starts = windows(C)
        W.append(X); WT.append(np.full(len(X), ti, np.int32)); WS.append(starts.astype(np.int32))
        F.append(C)
        if (k + 1) % 100 == 0:
            log(f"  {k + 1}/{len(files)} файл · {time.time() - t0:.0f} с")
    if not names:
        raise ValueError("Бірде-бір файл оқылмады.")
    h, t, k = np.concatenate(H), np.concatenate(T), np.concatenate(K)
    order = np.argsort(h, kind="stable")
    off = np.concatenate([[0], np.cumsum([c.shape[1] for c in F])]).astype(np.int64)
    lib = Library(names, np.array(durs, np.float32), h[order], k[order], t[order],
                  np.concatenate(W), np.concatenate(WT), np.concatenate(WS), np.concatenate(F, axis=1), off)
    log(f"Индекс: {len(names)} трек, {len(h):,} хэш, {len(lib.ch_win):,} әуен терезесі, {time.time() - t0:.0f} с")
    return lib


# ───────────────────────── іздеу ─────────────────────────
def identify(lib: Library, y: np.ndarray, top: int = 3) -> list[dict]:
    """Жазбаны тану: (трек, уақыт жылжуы) бойынша сәйкес хэштер саны."""
    h, t = landmarks(y)
    if len(h) == 0:
        return []
    lo = np.searchsorted(lib.fp_hash, h, "left")
    hi = np.searchsorted(lib.fp_hash, h, "right")
    n = hi - lo
    if n.sum() == 0:
        return []
    qi = np.repeat(np.arange(len(h)), n)
    pos = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    tracks = lib.fp_track[pos]
    offsets = lib.fp_time[pos] - t[qi]
    key = tracks.astype(np.int64) * 1_000_000 + (offsets + 500_000)
    uk, cnt = np.unique(key, return_counts=True)
    best = {}
    for kk, c in zip(uk, cnt):
        tr, off = int(kk // 1_000_000), int(kk % 1_000_000) - 500_000
        if c > best.get(tr, (0, 0))[0]:
            best[tr] = (int(c), off)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top]
    return [{"track": tr, "name": lib.names[tr], "hits": c, "offset_sec": off * HOP / SR,
             "query_hashes": int(len(h))} for tr, (c, off) in ranked]


def chroma_shortlist(lib: Library, C: np.ndarray, k: int = SHORTLIST, exclude: int | None = None) -> list[int]:
    """Классикалық іріктеу: 8 с терезелер, 12 транспозиция, кітапхана бойынша z-баға."""
    sims = None
    for s in range(12):
        Q, _ = windows(C, s)
        S = Q @ lib.ch_win.T
        sims = S if sims is None else np.maximum(sims, S)
    # z-баға: көп әнде кездесетін жалпы аккордтар барлық тректе жоғары баға береді, көшірме — біреуінде
    sims = (sims - sims.mean(axis=1, keepdims=True)) / np.maximum(sims.std(axis=1, keepdims=True), 1e-6)
    per_track = np.full(len(lib.names), -1e9, np.float32)
    np.maximum.at(per_track, lib.ch_track, sims.max(axis=0))
    if exclude is not None:
        per_track[exclude] = -1e9
    return [int(c) for c in np.argsort(-per_track)[:k] if per_track[c] > -1e8]


def union_shortlist(lib: Library, C: np.ndarray, net_index, k_net: int | None = None, k_classic: int | None = None,
                    exclude: int | None = None) -> list[int]:
    """Гибрид іріктеу: MelodyNet-тің k_net кандидаты ∪ классикалық chroma іріктеуінің k_classic кандидаты.
    Екі әдіс әртүрлі қателеседі (желі — әуен векторы, классикалық — 8 с терезелер), сондықтан біріктіру
    дұрыс әннің тізімге кірмей қалу ықтималдығын азайтады (plagiarism_eval: shortlist recall)."""
    k_net = NET_SHORTLIST if k_net is None else k_net          # модуль мәні шақыру кезінде оқылады (тәжірибе үшін)
    k_classic = SHORTLIST if k_classic is None else k_classic
    net = net_index.shortlist(C, k_net, exclude)
    seen = set(net)
    return net + [c for c in chroma_shortlist(lib, C, k_classic, exclude) if c not in seen]


def melody(lib: Library, y: np.ndarray, top: int = 5, exclude: int | None = None,
           shortlist: int = SHORTLIST, candidates: list[int] | None = None, net_index=None) -> list[dict]:
    """Әуен ұқсастығы. 1) Іріктеу: candidates берілсе — солар; net_index (melody_net.MelodyIndex) берілсе —
    гибрид: NET_SHORTLIST тректі нейрондық желі таңдайды; әйтпесе классикалық chroma іріктеуі.
    2) Тексеру: OTI + cross-recurrence + Qmax (жолдың ұзындығы кадрмен, 1 кадр ≈ 0,37 с)."""
    C = chroma(y)
    if candidates is not None:
        cand = candidates
    elif net_index is not None:
        cand = union_shortlist(lib, C, net_index, exclude=exclude)
    else:
        cand = chroma_shortlist(lib, C, shortlist, exclude)
    Qe = embed(C)
    out = []
    for tr in cand:
        R = lib.frames(tr)
        best = (0.0, 0, 0, 0)
        for shift in oti(C, R):
            B = cross_recurrence(Qe, embed(np.roll(R, shift, axis=0)))
            score, i, j = qmax(B)
            if score > best[0]:
                best = (score, i, j, shift)
        score, i, j, shift = best
        length = max(1, int(round(score)))
        out.append({"track": tr, "name": lib.names[tr], "score": float(score),
                    "query_sec": float(max(0, i - length) * FRAME_SEC),
                    "ref_sec": float(max(0, j - length) * FRAME_SEC),
                    "span_sec": float(length * FRAME_SEC),
                    "transpose": shift if shift <= 6 else shift - 12})
    return sorted(out, key=lambda r: -r["score"])[:top]


def accepted(ids: list[dict]) -> list[dict]:
    """Сенімді сәйкестіктер. Кітапханада бір жазба бірнеше файл болып тұрса (бірдей хэштер),
    олардың бәрі қайтарылады. Шекара — алғашқы «секіріс»: келесі тректен кемінде ID_MIN_RATIO есе көп."""
    if not ids or ids[0]["hits"] < ID_MIN_HITS:
        return []
    for i, r in enumerate(ids):
        if r["hits"] < max(ID_MIN_HITS, DUP_RATIO * ids[0]["hits"]):
            break
        nxt = ids[i + 1]["hits"] if i + 1 < len(ids) else 0
        if r["hits"] >= ID_MIN_RATIO * max(nxt, 1):
            return ids[:i + 1]
    return []


def check(lib: Library, y: np.ndarray, net_index=None, n_similar: int = 5) -> dict:
    """Бір трек бойынша қорытынды: сол жазба ма, әуені ұқсас ән бар ма.
    net_index (melody_net.MelodyIndex) берілсе — гибрид: тректерді нейрондық желі мен классикалық chroma бірге
    іріктейді, Qmax растайды. n_similar — Qmax бойынша қайтарылатын кандидаттар (VerifierNet бәрін тексереді)."""
    matches = accepted(identify(lib, y, top=6))
    same = {r["track"] for r in matches}
    similar = [r for r in melody(lib, y, top=n_similar + len(same), net_index=net_index)
               if r["track"] not in same][:n_similar]
    suspects = [r for r in similar[:5] if r["score"] >= MELODY_THRESHOLD]
    return {"match": matches[0] if matches else None, "matches": matches, "suspects": suspects,
            "similar": similar, "library_size": len(lib.names),
            "method": "hybrid" if net_index is not None else "classical"}


# ───────────────────────── шекті бағалау ─────────────────────────
def evaluate(dirs: list[str], n_query: int = 100, seed: int = 0, log=print) -> dict:
    """GTZAN-да симуляция. Кітапханаға тректердің жартысы кіреді, қалғаны «бөтен» трек.

    Оң мысалдар:  (а) сол жазбаның 15 с үзіндісі + шу (SNR 15 дБ) — жазбаны тану;
                  (ә) сол үзінді +2 жартытонға жоғары және 5 %-ға баяу — «өзгертілген көшірме».
    Теріс мысалдар: кітапханада жоқ тректердің 15 с үзіндісі.
    """
    rng = np.random.default_rng(seed)
    files = audio_files(dirs)
    files = [files[i] for i in rng.permutation(len(files))]
    half = len(files) // 2
    lib = build_from_files(files[:half], log)          # кітапхана — тректердің бірінші жартысы
    inside = files[:half][:n_query]
    outside = files[half:half + n_query]               # кітапханада жоқ тректер
    res = {"exact": [], "modified": [], "foreign_id": [], "foreign_mel": [], "mod_id": []}
    name_to_idx = {n: i for i, n in enumerate(lib.names)}
    for f in inside:
        y = _clip(f, rng)
        true = name_to_idx.get(track_name(f))
        if y is None or true is None:
            continue
        noisy = y + rng.normal(0, np.sqrt(np.mean(y ** 2) / 10 ** 1.5), len(y)).astype(np.float32)
        ids = identify(lib, noisy)
        res["exact"].append(bool(ids) and ids[0]["track"] == true and _accept(ids))
        mod = librosa.effects.time_stretch(librosa.effects.pitch_shift(y, sr=SR, n_steps=2), rate=0.95)
        ids_m = identify(lib, mod)
        res["mod_id"].append(bool(ids_m) and _accept(ids_m))
        mel = melody(lib, mod, top=1)
        res["modified"].append((mel[0]["track"] == true, mel[0]["score"]) if mel else (False, 0.0))
    for f in outside:
        y = _clip(f, rng)
        if y is None:
            continue
        ids = identify(lib, y)
        res["foreign_id"].append(bool(ids) and _accept(ids))
        mel = melody(lib, y, top=1)
        res["foreign_mel"].append(mel[0]["score"] if mel else 0.0)
    pos = np.array([s for ok, s in res["modified"] if ok])
    neg = np.array(res["foreign_mel"])
    thr = MELODY_THRESHOLD
    summary = {
        "library_tracks": len(lib.names), "queries_inside": len(res["exact"]), "queries_outside": len(neg),
        "exact_id_rate": float(np.mean(res["exact"])),
        "modified_id_rate": float(np.mean(res["mod_id"])),
        "foreign_false_id": float(np.mean(res["foreign_id"])),
        "modified_top1_melody": float(np.mean([ok for ok, _ in res["modified"]])),
        "melody_tpr_at_thr": float(np.mean([ok and s >= thr for ok, s in res["modified"]])),
        "melody_fpr_at_thr": float(np.mean(neg >= thr)),
        "threshold": thr,
        "pos_scores": [round(float(s), 3) for s in pos], "neg_scores": [round(float(s), 3) for s in neg],
    }
    return summary


def _accept(ids: list[dict]) -> bool:
    return bool(accepted(ids))


def _clip(path: Path, rng, sec: float = 15.0):
    try:
        y = load(str(path))
    except Exception:
        return None
    n = int(sec * SR)
    if len(y) <= n:
        return y
    s = int(rng.integers(0, len(y) - n))
    return y[s:s + n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Кітапхана индексі: жазбаны тану және әуен ұқсастығы")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--dirs", nargs="+", default=["data/library"])
    u = sub.add_parser("update"); u.add_argument("--dirs", nargs="+", default=["data/library"])
    q = sub.add_parser("query"); q.add_argument("path")
    e = sub.add_parser("evaluate"); e.add_argument("--dirs", nargs="+", default=["data/gtzan"])
    e.add_argument("--n", type=int, default=100); e.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "build":
        build([d for d in a.dirs if Path(d).exists()]).save()
        print(f"Сақталды: {INDEX_PATH}")
    elif a.cmd == "update":
        lib, added = update([d for d in a.dirs if Path(d).exists()])
        if added:
            lib.save()
        print(f"Қосылды: {added} ән, барлығы {len(lib.names)}")
    elif a.cmd == "query":
        r = check(Library.load(), load(a.path))
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        r = evaluate(a.dirs, a.n)
        text = json.dumps(r, ensure_ascii=False, indent=1)
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
        print(text)
