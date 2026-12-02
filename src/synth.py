"""Демо-деректер генераторы: 5 синтезделген «аспап/дыбыс» класы.

Нақты деректер (мысалы GTZAN) болмаса да жүйені толық іске қосып көру үшін қажет.
Нақты деректер: data/<класс_аты>/*.wav құрылымымен салыңыз — қалған код өзгермейді.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .features import SR, CLIP_LEN, normalize

CLASSES = ["pluck", "bass", "drums", "pad", "lead"]
CLASS_INFO_KK = {
    "pluck": "Шертілген/пернелі аспап (фортепиано, гитара тәрізді): тез басталып, баяу сөнетін гармоникалар.",
    "bass": "Бас: төменгі жиілік (40–150 Гц), баяу өзгеретін энергия.",
    "drums": "Барабандар: кең жолақты шу импульстері (хэт, снейр) және төмен кик.",
    "pad": "Пад/синтезатор: ұзақ созылатын, баяу басталатын аккорд, тығыз гармоникалар.",
    "lead": "Лид/сирена: вибратомен өзгеріп тұратын жалғыз жоғары дыбыс.",
}


def _t(n=CLIP_LEN):
    return np.arange(n) / SR


def _midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _pluck(rng):
    y = np.zeros(CLIP_LEN)
    n_notes = int(rng.integers(3, 8))
    scale = rng.choice([[0, 2, 4, 7, 9], [0, 3, 5, 7, 10]])
    root = int(rng.integers(48, 62))
    for _ in range(n_notes):
        start = int(rng.integers(0, CLIP_LEN - SR // 2))
        f0 = _midi_to_hz(root + int(rng.choice(scale)) + 12 * int(rng.integers(0, 2)))
        L = min(CLIP_LEN - start, int(SR * rng.uniform(0.6, 1.4)))
        t = np.arange(L) / SR
        decay = np.exp(-t * rng.uniform(3, 7))
        note = sum((1.0 / h) * np.sin(2 * np.pi * f0 * h * t) * np.exp(-t * 0.8 * h) for h in range(1, 7))
        y[start:start + L] += note * decay
    return y


def _bass(rng):
    t = _t()
    y = np.zeros(CLIP_LEN)
    n_notes = int(rng.integers(2, 5))
    bounds = np.linspace(0, CLIP_LEN, n_notes + 1).astype(int)
    for a, b in zip(bounds[:-1], bounds[1:]):
        f0 = _midi_to_hz(int(rng.integers(28, 42)))
        tt = t[a:b] - t[a]
        env = np.minimum(1, tt * 40) * np.exp(-tt * rng.uniform(0.3, 1.5))
        saw = 2 * ((f0 * tt) % 1) - 1
        y[a:b] = (0.7 * np.sin(2 * np.pi * f0 * tt) + 0.25 * saw) * env
    return y


def _drums(rng):
    y = np.zeros(CLIP_LEN)
    bpm = rng.uniform(90, 150)
    step = int(SR * 60 / bpm / 2)
    for i, pos in enumerate(range(0, CLIP_LEN - step, step)):
        if i % 4 == 0:   # кик
            L = int(SR * 0.25)
            L = min(L, CLIP_LEN - pos)
            t = np.arange(L) / SR
            f = 120 * np.exp(-t * 18) + 45
            y[pos:pos + L] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14)
        if i % 4 == 2:   # снейр
            L = int(SR * 0.2)
            L = min(L, CLIP_LEN - pos)
            t = np.arange(L) / SR
            y[pos:pos + L] += rng.normal(0, 0.6, L) * np.exp(-t * 18)
        if i % 2 == 1 or rng.random() < 0.3:  # хэт
            L = int(SR * 0.05)
            L = min(L, CLIP_LEN - pos)
            t = np.arange(L) / SR
            hat = np.diff(rng.normal(0, 1, L + 1))  # жоғары жиілікті шу
            y[pos:pos + L] += 0.35 * hat * np.exp(-t * 70)
    return y


def _pad(rng):
    t = _t()
    root = int(rng.integers(48, 60))
    chords = [[0, 4, 7], [0, 3, 7], [0, 5, 7], [0, 4, 7, 11]]
    chord = chords[int(rng.integers(0, len(chords)))]
    y = np.zeros(CLIP_LEN)
    for k in chord:
        f0 = _midi_to_hz(root + int(k))
        for det in (-0.004, 0.0, 0.004):
            f = f0 * (1 + det)
            y += sum(np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6.28)) / h for h in (1, 2, 3))
    env = np.minimum(1, t / rng.uniform(0.5, 1.2)) * np.minimum(1, (t[-1] - t) / 0.5)
    return y * env


def _lead(rng):
    t = _t()
    f0 = _midi_to_hz(int(rng.integers(67, 84)))
    vib = rng.uniform(4, 7)
    sweep = rng.uniform(-0.25, 0.25) * t / t[-1]
    inst_f = f0 * (1 + 0.02 * np.sin(2 * np.pi * vib * t) + sweep)
    phase = 2 * np.pi * np.cumsum(inst_f) / SR
    y = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)
    return y * np.minimum(1, t * 8) * np.minimum(1, (t[-1] - t) * 8)


_GEN = {"pluck": _pluck, "bass": _bass, "drums": _drums, "pad": _pad, "lead": _lead}


def synth_clip(cls: str, rng: np.random.Generator, noise: float | None = None) -> np.ndarray:
    y = normalize(_GEN[cls](rng).astype(np.float32))
    # бөлме реверберациясына ұқсас қарапайым эхо + фондық шу
    if rng.random() < 0.5:
        d = int(SR * rng.uniform(0.04, 0.12))
        y[d:] += 0.3 * y[:-d]
    noise = rng.uniform(0.0, 0.03) if noise is None else noise
    y = y + rng.normal(0, noise, y.shape).astype(np.float32)
    return normalize(y)


def make_demo_dataset(root: str | Path, per_class: int = 60, seed: int = 0, classes=CLASSES) -> Path:
    """data/<класс>/<i>.wav құрылымында демо-датасет жасайды."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    for c in classes:
        (root / c).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            sf.write(root / c / f"{c}_{i:03d}.wav", synth_clip(c, rng), SR, subtype="PCM_16")
    return root
