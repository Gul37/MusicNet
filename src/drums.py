"""Соққыларды табу: HPSS (гармоникалық-соққылық бөлу) + соққылардың басталу сәттері.

Оқытуды қажет етпейді, сондықтан кез келген тректе жұмыс істейді. Mel спектрограмма екі бөлікке бөлінеді:
  - гармоникалық (уақыт бойынша созылған көлденең сызықтар — ноталар),
  - соққылық (жиілік бойынша созылған тік сызықтар — барабандар).
Соққылық бөліктің энергиясы күрт өскен сәт соққы деп белгіленеді, егер:
  - сол сәтте соққылық энергияның үлесі P / (H + P) кемінде MIN_RATIO болса,
  - соққылық энергия көршілес ~0,25 с аралықтың медианасынан кемінде MIN_CONTRAST есе асса.
Табалдырықтар assets/quiz ішіндегі жазбаларда таңдалды: барабаны бар GTZAN үзінділерінде
секундына ~2 соққы табылады, ал барабансыз (классика, жеке аспап ноталары) жазбалардың ~90 %-ында белгі жоқ
(медиана: барабаны бар — 2,0 соққы/с, барабансыз — 0).

Соққы — дыбыстың кенет басталуы. Көбіне бұл барабан мен перкуссия, бірақ фортепианоның балғашығы
немесе гитараның өткір шертілуі де спектрограммада дәл осындай тік сызық береді. Оларды барабаннан
сенімді ажырату үшін уақыт бойынша белгіленген деректер (мыс. MUSDB18, Slakh2100) керек,
сондықтан сайт белгіні «соққы» деп атайды.
"""
from __future__ import annotations

import librosa
import numpy as np

from .features import SR

N_FFT, HOP, N_MELS = 1024, 256, 96
MIN_RATIO, MIN_CONTRAST = 0.25, 2.0


def drum_hits(y: np.ndarray, sr: int = SR) -> dict:
    """Қайтарады: {"times": соққылар уақыты (с), "strength": салыстырмалы күші [0..1]}."""
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmax=sr / 2)
    H, P = librosa.decompose.hpss(S, kernel_size=(17, 17))
    env = librosa.onset.onset_strength(S=librosa.power_to_db(P, ref=np.max), sr=sr, hop_length=HOP)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, wait=4)
    if len(frames) == 0:
        return {"times": np.zeros(0), "strength": np.zeros(0)}
    e_h, e_p = H.sum(0), P.sum(0)
    keep = []
    for f in frames:
        lo, hi = max(f - 1, 0), f + 2
        ratio = e_p[lo:hi].sum() / (e_h[lo:hi].sum() + e_p[lo:hi].sum() + 1e-12)
        contrast = e_p[f:f + 2].max() / (np.median(e_p[max(f - 8, 0):f + 8]) + 1e-12)
        keep.append(ratio >= MIN_RATIO and contrast >= MIN_CONTRAST)
    frames = frames[np.array(keep, dtype=bool)]
    if len(frames) == 0:
        return {"times": np.zeros(0), "strength": np.zeros(0)}
    strength = env[frames] / max(float(env[frames].max()), 1e-12)
    return {"times": librosa.frames_to_time(frames, sr=sr, hop_length=HOP), "strength": strength}
