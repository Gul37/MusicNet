"""«Неліктен ұқсас?» — екі әннің ұқсастығын бөліктерге жіктеу: гармония, тональдік, темп, дыбысталуы (CLAP), әуен.

Плагиат тексерісі бір сан (ықтималдық не z-ұпай) береді. Мұнда сол шешімнің себебі көрсетіледі:
  гармония    — chroma cross-recurrence матрицасындағы диагональ бөліктердің үлесі (plagiarism.copied_segments);
  тональдік   — OTI + Qmax бойынша таңдалған транспозиция (жартытонмен, белгісімен);
  темп        — librosa.feature.tempo қатынасы, октава қатесі (×2, ÷2) жиналады;
  дыбысталуы  — CLAP (HTSAT аудио энкодері) векторларының косинусы: аранжировка мен тембр ұқсастығы;
  әуен        — melody_search z-ұпайы (Demucs вокалы → әуен сызығы), есептелген болса.
"""
from __future__ import annotations

import librosa
import numpy as np

from . import matching as m
from . import plagiarism


def semitones(shift: int) -> int:
    """OTI жылжуы (0…11) → белгісі бар жартытон (−5…+6): сұраныс сілтеме әннен неше жартытон жоғары."""
    shift = int(shift) % 12
    return shift - 12 if shift > 6 else shift


def tempo(y22: np.ndarray) -> float:
    return float(np.atleast_1d(librosa.feature.tempo(y=y22, sr=m.SR, aggregate=np.median))[0])


def tempo_ratio(tq: float, tr: float) -> float:
    """Темп қатынасы октава қатесін ескеріп [0,71; 1,41] аралығына келтіріледі (96 мен 192 BPM — бір темп)."""
    if tq <= 0 or tr <= 0:
        return 1.0
    r = tq / tr
    while r > 2 ** 0.5:
        r /= 2
    while r < 2 ** -0.5:
        r *= 2
    return float(r)


def harmony(yq22: np.ndarray, yr22: np.ndarray) -> dict:
    Cq, Cr = m.chroma(yq22), m.chroma(yr22)
    shift, B = plagiarism._best_shift(Cq, Cr)
    seg = plagiarism.copied_segments(B)
    return {"fraction": float(seg["fraction"]), "semitones": semitones(shift),
            "parts": plagiarism.to_seconds(seg)}


def explain(yq22: np.ndarray, yr22: np.ndarray, clap_q: np.ndarray | None = None,
            clap_r: np.ndarray | None = None, melody_z: float | None = None) -> dict:
    h = harmony(yq22, yr22)
    tq, tr = tempo(yq22), tempo(yr22)
    out = {"harmony": h["fraction"], "semitones": h["semitones"], "parts": h["parts"],
           "tempo_q": tq, "tempo_r": tr, "tempo_ratio": tempo_ratio(tq, tr), "melody_z": melody_z,
           "timbre": None if clap_q is None or clap_r is None else float(np.clip(clap_q @ clap_r, -1, 1))}
    out["verdict"] = verdict(out)
    return out


def verdict(e: dict) -> str:
    """Қысқа қорытынды коды (мәтіні сайтта үш тілде)."""
    from .melody_search import DECISION_Z
    mel = e["melody_z"] is not None and e["melody_z"] >= DECISION_Z
    same_sound = e["timbre"] is not None and e["timbre"] >= 0.9
    if mel and same_sound and e["harmony"] >= 0.3:
        return "close_copy"              # әуені де, дыбысталуы да, аккордтары да жақын
    if mel:
        return "cover"                   # әуені сол, ал аранжировкасы/дыбысталуы басқа
    if e["harmony"] >= 0.3:
        return "harmony_only"            # аккордтар тізбегі ортақ, әуені расталмаған
    return "weak"
