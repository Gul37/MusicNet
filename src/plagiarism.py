"""Плагиат бағасын пайызбен беру: (1) «көшірме болу ықтималдығы» және (2) «тректің қанша бөлігі сәйкес».

(1) Ықтималдық. Гибрид іздеу (MelodyNet іріктейді, Qmax тексереді) берген әр кандидат үшін VerifierNet
    (src/verifier.py) сұраныс пен кандидаттың ұқсастық матрицаларына қарап логит береді. Логит пен Qmax
    validation жұптарында оқытылған логистикалық регрессиямен (Platt scaling) калибрленеді:
        p = σ(w₁ · logit_verifier + w₂ · Qmax/50 + b).
    Калибрлеу параметрлері: models_verifier/calibration.json (src/plagiarism_eval.py жасайды).
    VerifierNet жоқ болса, тек Qmax калибрленеді; калибрлеу де жоқ болса, бұрынғы шек (Qmax ≥ 30) қолданылады.

(2) Сәйкес бөлік. Сирек cross-recurrence матрицасында (әр кадрға FRAC_K жақын көрші) ұзындығы MIN_RUN кадр
    (≈ 9 с) диагональ терезелер ізделеді: терезедегі нүктелердің кемінде DENSITY үлесі «жақын көрші» болса,
    сұраныстың сол кадрлары «сәйкес» деп белгіленеді. Темп аздап өзгерсе, диагональ қисаяды, сондықтан
    матрица алдымен көлденең бір кадрға кеңейтіледі. Нәтиже: сұраныс ұзақтығының қанша пайызы кандидат
    әннің әуенімен сәйкес және сол аралықтар (сұраныстағы және кандидаттағы секундтар).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import calibration as cal
from . import matching as m
from . import verifier as vf

CALIB_PATH = vf.MODEL_DIR / "calibration.json"
# «Сәйкес бөлік» баптаулары validation әндерінде таңдалды (тест қолданылмады): Qmax-тағы матрица (K_MAX = 24)
# тым тығыз — бөтен әннің де ≈ 70 %-ы «сәйкес» шығады (ортақ аккорд тізбектері). Тығыз емес матрица
# (әр кадрға 8 көрші, сұраныс ұзақтығына тәуелсіз) және ≈ 9 с үздіксіз сәйкестік: бөтен әнде ≈ 0 %.
FRAC_K = 8
MIN_RUN = 24           # ≈ 8,9 с
DENSITY = 0.75
DECISION = 0.5         # калибрленген ықтималдық осыдан жоғары болса — плагиатқа күдікті


def load_calibration(path: Path = CALIB_PATH) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _best_shift(Cq: np.ndarray, R: np.ndarray) -> tuple[int, np.ndarray]:
    """Тон жылжуы Qmax бойынша таңдалады; қайтарылатын матрица — «сәйкес бөлікке» арналған сирек матрица."""
    Qe = m.embed(Cq)
    best = None
    for shift in m.oti(Cq, R):
        B = m.cross_recurrence(Qe, m.embed(np.roll(R, shift, axis=0)))
        q = float(m.qmax(B)[0])
        if best is None or q > best[0]:
            best = (q, shift)
    shift = best[1]
    return shift, m.cross_recurrence(Qe, m.embed(np.roll(R, shift, axis=0)), kappa=1.0, k_max=FRAC_K)


def copied_segments(B: np.ndarray, min_run: int = MIN_RUN, density: float = DENSITY, dilate: bool = True) -> dict:
    """B (Tq, Tr) өзара жақын көршілер матрицасы → сұраныстың сәйкес үлесі және аралықтары (кадрмен)."""
    n, k = B.shape
    if n < min_run or k < min_run:
        return {"fraction": 0.0, "ranges": []}
    Bd = B.astype(np.int32)
    if dilate:
        Bd = np.maximum(Bd, np.pad(Bd, ((0, 0), (1, 0)))[:, :-1])   # j−1
        Bd = np.maximum(Bd, np.pad(Bd, ((0, 0), (0, 1)))[:, 1:])    # j+1
    # диагональ бойынша жинақталған қосынды: S[i+1, j+1] = Bd[i, j] + S[i, j]
    S = np.zeros((n + 1, k + 1), np.int32)
    for i in range(n):
        S[i + 1, 1:] = Bd[i] + S[i, :-1]
    D = S[min_run:, min_run:] - S[:-min_run, :-min_run]              # (n−L+1, k−L+1): терезедегі нүктелер саны
    hit_i, hit_j = np.nonzero(D >= density * min_run)
    covered = np.zeros(n, bool)
    lag = np.full(n, np.nan)
    ks = np.arange(min_run)
    for i, j in zip(hit_i, hit_j):
        on = Bd[i + ks, j + ks] > 0                                   # терезеде шынымен нүктесі бар кадрлар ғана
        rows = i + ks[on]
        covered[rows] = True
        lag[rows] = np.where(np.isnan(lag[rows]), j - i, lag[rows])
    ranges = []
    i = 0
    while i < n:
        if not covered[i]:
            i += 1
            continue
        s = i
        while i < n and covered[i]:
            i += 1
        d = float(np.nanmedian(lag[s:i]))
        ranges.append((s, i, s + d))
    return {"fraction": float(covered.mean()), "ranges": ranges}


def to_seconds(seg: dict, offset_frames: int = 0) -> list[dict]:
    fs = m.FRAME_SEC
    return [{"query_sec": (a + offset_frames) * fs, "ref_sec": max(0.0, r) * fs, "dur_sec": (b - a) * fs}
            for a, b, r in seg["ranges"]]


def _window(C: np.ndarray, center: int) -> tuple[np.ndarray, int]:
    """VerifierNet 30 с сұраныста оқытылған: ұзын тректен сәйкес жердің айналасындағы 30 с алынады."""
    Q = vf.Q_FRAMES
    if C.shape[1] <= Q:
        return C, 0
    s = int(np.clip(center - Q // 2, 0, C.shape[1] - Q))
    return C[:, s:s + Q], s


@torch.no_grad()
def features(net, lib: m.Library, C: np.ndarray, track: int) -> tuple[float, float]:
    """(VerifierNet логиті, Qmax) — калибрлеудің кірісі. net жоқ болса логит 0."""
    X, q = vf.pair_input(C, lib.frames(track))
    if net is None:
        return 0.0, q
    return float(net(torch.from_numpy(X)[None], torch.tensor([q], dtype=torch.float32))), q


def probability(calib: dict | None, logit: float, qmax: float, use_net: bool) -> float | None:
    if calib is None:
        return None
    key = "verifier" if use_net and "verifier" in calib else "qmax"
    x = [logit, qmax / vf.QMAX_SCALE] if key == "verifier" else [qmax / vf.QMAX_SCALE]
    return float(cal.apply_platt(calib[key]["params"], np.array([x]))[0])


def nearest(res: dict | None) -> dict | None:
    """Ықтималдығы ең жоғары кандидат (күдікті болмаса да) — «ұқсас ән жоқ» жағдайында да пайыз беру үшін."""
    cands = [s for s in (res or {}).get("similar", []) if s.get("p_copy") is not None]
    return max(cands, key=lambda s: s["p_copy"]) if cands else None


def summary(res: dict | None) -> dict | None:
    """Тексеру нәтижесінің бір жолдық қорытындысы (тарих, PDF, CSV үшін).
    status: match — сол жазба кітапханада бар; suspect — плагиатқа күдікті; none — ұқсас ән жоқ; no_library — кітапхана жоқ.
    p — плагиат ықтималдығы (none жағдайында — ең жақын әннің ықтималдығы, ол DECISION-нан төмен).
    match жағдайында others — сол жазбаның өзін есептемей, басқа әндермен салыстыру қорытындысы (suspect / none)."""
    if res is None:
        return None
    if res.get("no_library"):
        return {"status": "no_library"}
    if res.get("suspects"):
        s = res["suspects"][0]
        rest = {"status": "suspect", "song": s["name"], "p": s.get("p_copy"), "share": s.get("copied_fraction")}
    else:
        nb = nearest(res)
        rest = {"status": "none", "library": res.get("library_size"),
                "p": None if nb is None else nb["p_copy"], "song": None if nb is None else nb["name"]}
    if res.get("match"):
        return {"status": "match", "song": res["match"]["name"], "p": 1.0, "others": rest}
    return rest


def segment_matches(res: dict | None, n_seg: int, seg_sec: float = 3.0) -> list[tuple[str, float] | None]:
    """Әр seg_sec секундтық бөлік үшін: (күдікті ән, сол әндегі секунд) не None.
    Бөліктің кемінде жартысы күдікті әннің сәйкес аралығына түссе ғана белгіленеді."""
    out: list[tuple[str, float] | None] = [None] * n_seg
    for s in (res or {}).get("suspects", []):
        for c in s.get("copied") or []:
            a, b = c["query_sec"], c["query_sec"] + c["dur_sec"]
            for i in range(n_seg):
                lo, hi = i * seg_sec, (i + 1) * seg_sec
                if out[i] is None and min(hi, b) - max(lo, a) >= seg_sec / 2:
                    out[i] = (s["name"], c["ref_sec"] + max(0.0, lo - a))
    return out


N_VERIFY = 50          # VerifierNet Qmax бойынша үздік осынша кандидатты тексереді (бұрын 10)
N_SHOW = 5             # сайтта көрсетілетін ұқсас әндер


def assess(lib: m.Library, y22: np.ndarray, res: dict, net=None, calib: dict | None = None,
           n_show: int = N_SHOW) -> dict:
    """matching.check нәтижесіндегі әр кандидатқа калибрленген ықтималдық береді, «күдікті» тізімін
    сол бойынша қайта құрады; көрсетілетін n_show әнге сәйкес бөлікті есептейді."""
    if not res.get("similar"):
        return res
    C = m.chroma(y22)
    if calib is not None:
        for s in res["similar"]:
            center = int(round((s["query_sec"] + s["span_sec"] / 2) / m.FRAME_SEC))
            Cw, _ = _window(C, center)
            logit, q = features(net, lib, Cw, s["track"])
            s["p_copy"] = probability(calib, logit, q, net is not None)
        res["similar"] = sorted(res["similar"], key=lambda r: -r["p_copy"])
        res["calibrated"] = "verifier" if net is not None and "verifier" in calib else "qmax"
    res["similar"] = res["similar"][:n_show]
    if calib is not None:
        res["suspects"] = [r for r in res["similar"] if r["p_copy"] >= DECISION]
    for s in res["similar"]:
        s.setdefault("p_copy", None)
        _, B = _best_shift(C, lib.frames(s["track"]))
        seg = copied_segments(B)
        s["copied_fraction"] = seg["fraction"]
        s["copied"] = to_seconds(seg)
    return res
