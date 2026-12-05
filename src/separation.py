"""Дыбыс жолдарын бөлу (source separation): Hybrid Transformer Demucs (htdemucs, Rouard, Massa & Défossez, 2023).

Модель екі U-Net тармағынан тұрады: бірі толқынның өзін (waveform), екіншісі спектрограмманы өңдейді; ортасында
екі тармақты байланыстыратын Transformer (cross-domain attention) бар. MUSDB18 жинағында оқытылған, әнді төрт жолға
бөледі: вокал, барабан, бас және қалған аспаптар. CPU-да ≈ 0,5–1 × нақты уақыт, сондықтан сайт ұзын тректің бір
бөлігін ғана бөледі.
"""
from __future__ import annotations

import time

import librosa
import numpy as np

SOURCES = ("vocals", "drums", "bass", "other")
NAMES = {"vocals": ("Вокал", "Вокал", "Vocals"), "drums": ("Барабан", "Ударные", "Drums"),
         "bass": ("Бас", "Бас", "Bass"), "other": ("Басқа аспаптар", "Прочие инструменты", "Other instruments")}


def separate(y: np.ndarray, sr: int, max_sec: float = 30.0) -> tuple[dict[str, np.ndarray], float]:
    """y (моно, sr) → {жол: моно толқын, sr}, кеткен уақыт (с). Тек алғашқы max_sec секунд бөлінеді."""
    import torch
    from demucs.apply import apply_model
    from .melody_f0 import _demucs
    model = _demucs()
    t0 = time.time()
    x = librosa.resample(np.asarray(y[:int(max_sec * sr)], np.float32), orig_sr=sr, target_sr=model.samplerate)
    x = np.stack([x, x])
    with torch.no_grad():
        out = apply_model(model, torch.from_numpy(x)[None], split=True, overlap=0.1, progress=False)[0]
    stems = {}
    for name in SOURCES:
        v = out[model.sources.index(name)].mean(0).numpy()
        stems[name] = librosa.resample(v, orig_sr=model.samplerate, target_sr=sr).astype(np.float32)
    return stems, time.time() - t0


def energy_share(stems: dict[str, np.ndarray]) -> dict[str, float]:
    """Әр жолдың энергия үлесі (RMS²) — тректе не басым."""
    e = {k: float(np.mean(v.astype(np.float64) ** 2)) for k, v in stems.items()}
    tot = sum(e.values()) or 1.0
    return {k: v / tot for k, v in e.items()}
