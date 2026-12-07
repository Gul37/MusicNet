"""Әуен бойынша іздеу: Demucs вокалды бөледі → YIN әуен сызығы → әуен хромасы → кітапхананың барлық әнімен Qmax.

Қазақ каверлерінде (src.kz_melody_eval, 32 оң + 26 теріс сұраныс × 526 ән) түпнұсқа 1-орында 81 % (сайттағы
гармония + VerifierNet — 31 %); z ≥ 8 шегінде анықтау 72 %, жалған дабыл 0 %. Кітапхана әуендері әр әннің ортасындағы
120 с бөлігінен алынған (python -m src.melody_f0 extract-lib --crop 120), сұраныс та солай.

Сол индекс ыңылдап іздеуге де жарайды: микрофон жазбасында аспап жоқ, сондықтан Demucs керек емес — әуен сызығы
бірден YIN-мен алынады (query_from_voice).

    python -m src.melody_search build        → data/melody_f0_index.npz (кэштен жиналады, бірнеше секунд)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from . import matching as m
from . import melody_f0 as mf

CROP = 120.0
INDEX = Path("data/melody_f0_index.npz")
DECISION_Z = 8.0         # әуеннің z-ұпайы осыдан жоғары — «түпнұсқасы осы» (қазақ каверлерінде жалған дабыл 0 %)
MAYBE_Z = 6.0            # 6–8 — «ұқсас, тыңдап тексеріңіз»


@dataclass
class MelodyLibrary:
    names: list[str]
    M: list[np.ndarray]           # (12, T) әуен хромасы
    valid: list[np.ndarray]       # (T,) әуені бар кадрлар

    @classmethod
    def build(cls, lib: m.Library) -> "MelodyLibrary":
        files = {p.stem: p for p in m.audio_files(["data/library"])}
        names, M, V = [], [], []
        for n in lib.names:
            p = files.get(n)
            if p is None or not mf.cache_path(p, CROP).exists():
                continue
            a, v = mf.load_melody(p, CROP)
            names.append(n); M.append(a.astype(np.float16)); V.append(v)
        off = np.cumsum([0] + [a.shape[1] for a in M])
        np.savez_compressed(INDEX, names=np.array(names), off=off, M=np.concatenate(M, axis=1), valid=np.concatenate(V))
        return cls.load()

    @classmethod
    def load(cls, path: Path = INDEX) -> "MelodyLibrary":
        z = np.load(path)
        off = z["off"]
        Mall, Vall = z["M"].astype(np.float32), z["valid"]
        return cls([str(n) for n in z["names"]], [Mall[:, off[i]:off[i + 1]] for i in range(len(off) - 1)],
                   [Vall[off[i]:off[i + 1]] for i in range(len(off) - 1)])


def vocals_from_array(y: np.ndarray, sr: int, crop: float | None = CROP) -> np.ndarray:
    """Жүктелген аудионың вокалы (моно, F0_SR) — melody_f0.vocals-тың массивтік нұсқасы."""
    import torch
    from demucs.apply import apply_model
    model = mf._demucs()
    y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=model.samplerate)
    y = y[mf.middle(len(y), model.samplerate, crop)]
    x = torch.from_numpy(np.stack([y, y])).float()[None]
    with torch.no_grad():
        out = apply_model(model, x, split=True, overlap=0.1, progress=False)
    v = out[0, model.sources.index("vocals")].mean(0).numpy()
    return librosa.resample(v, orig_sr=model.samplerate, target_sr=mf.F0_SR).astype(np.float32)


def query_from_song(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Ән (аспаптарымен) → (әуен хромасы, жарамды кадрлар, вокал үлесі)."""
    f0, voiced = mf.f0_track(vocals_from_array(y, sr))
    M, v = mf.melody_chroma(f0, voiced, mf.F0_HOP / mf.F0_SR)
    return M, v, float(voiced.mean())


def query_from_voice(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Микрофонға ыңылдау не ән айту (аспапсыз) → (әуен хромасы, жарамды кадрлар, дауыс үлесі). Demucs керек емес."""
    y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=mf.F0_SR)
    f0, voiced = mf.f0_track(y)
    M, v = mf.melody_chroma(f0, voiced, mf.F0_HOP / mf.F0_SR)
    return M, v, float(voiced.mean())


def melody_shift(M: np.ndarray, valid: np.ndarray, Mr: np.ndarray, vr: np.ndarray) -> int:
    """Әуен Qmax-ы ең жоғары транспозиция → белгісі бар жартытон (сұраныс сілтемеден неше жартытон жоғары)."""
    from .explain import semitones
    eq, er = mf._valid_embed(valid), mf._valid_embed(vr)
    if eq.sum() < 8 or er.sum() < 8:
        return 0
    Qe, best = m.embed(M), (-1.0, 0)
    for shift in m.oti(M, Mr):
        Re = m.embed(np.roll(Mr, shift, axis=0))
        B = np.zeros((len(Qe), len(Re)), np.uint8)
        B[np.ix_(eq, er)] = m.cross_recurrence(Qe[eq], Re[er])
        best = max(best, (float(m.qmax(B)[0]), int(shift)))
    return semitones(best[1])


def search(mlib: MelodyLibrary, M: np.ndarray, valid: np.ndarray, exclude: set[str] | None = None,
           k: int = 5) -> list[dict]:
    """Кітапхананың барлық әнімен әуен Qmax → z-ұпай (сұраныстың барлық кандидатқа қатысты ерекшелігі)."""
    exclude = exclude or set()
    names = [n for n in mlib.names if n not in exclude]
    idx = [i for i, n in enumerate(mlib.names) if n not in exclude]
    q = np.array([mf.melody_qmax(M, valid, mlib.M[i], mlib.valid[i]) for i in idx])
    if not len(q) or q.max() <= 0:
        return []
    z = (q - q.mean()) / max(q.std(), 1e-6)
    order = np.argsort(-z)[:k]
    return [{"name": names[j], "qmax": float(q[j]), "z": float(z[j]),
             "semitones": melody_shift(M, valid, mlib.M[idx[j]], mlib.valid[idx[j]]),
             "level": "match" if z[j] >= DECISION_Z else "maybe" if z[j] >= MAYBE_Z else "none"} for j in order]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args()
    ml = MelodyLibrary.build(m.Library.load())
    print(f"{len(ml.names)} ән · {sum(a.shape[1] for a in ml.M)} кадр → {INDEX}")
