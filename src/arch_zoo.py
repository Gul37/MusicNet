"""Бір тапсырма (GTZAN жанры, бір train/val/test бөлуі) — төрт терең оқыту архитектурасы.

    SpecCNN      — 4 конволюциялық блок (CNN), нөлден оқытылған                      models/
    CRNN         — CNN + екі бағытты GRU (рекурренттік желі), нөлден                  models_crnn/
    Transformer  — спектрограмма патчтары + өзіндік зейін (AST идеясы), нөлден        models_transformer/
    EfficientAT  — AudioSet-те алдын ала оқытылған MobileNetV3, жанрға fine-tune      models_transfer/

Алғашқы үшеуі бірдей кіріс алады: 16 кГц, 3 с сегмент, 64 mel (src.features.log_mel), трек бағасы —
сегменттер ықтималдығының орташасы. EfficientAT өз кірісін алады: 32 кГц, 128 mel, 10 с терезе, 5 с қадам.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .i18n import t

ROOT = Path(__file__).resolve().parent.parent

ARCHS = [
    {"key": "speccnn", "dir": "models", "name": "SpecCNN",
     "family": ("CNN, нөлден", "CNN, с нуля", "CNN, from scratch")},
    {"key": "crnn", "dir": "models_crnn", "name": "CRNN",
     "family": ("CNN + GRU (RNN), нөлден", "CNN + GRU (RNN), с нуля", "CNN + GRU (RNN), from scratch")},
    {"key": "transformer", "dir": "models_transformer", "name": "Transformer",
     "family": ("Self-attention (AST), нөлден", "Self-attention (AST), с нуля", "Self-attention (AST), from scratch")},
    {"key": "efficientat", "dir": "models_transfer", "name": "EfficientAT",
     "family": ("MobileNetV3, AudioSet + fine-tune", "MobileNetV3, AudioSet + fine-tune",
                "MobileNetV3, AudioSet + fine-tune")},
]


def family(a: dict) -> str:
    return t(*a["family"])


def available(root: Path = ROOT) -> list[dict]:
    return [a for a in ARCHS if (root / a["dir"] / "model.pt").exists() and (root / a["dir"] / "meta.json").exists()]


class TransferGenre:
    """EfficientAT fine-tune моделі (src.transfer.GenreNet) — Classifier-ге ұқсас интерфейс."""

    def __init__(self, model_dir: str | Path):
        from .instruments import MelFrontend
        from .transfer import GenreNet
        d = Path(model_dir)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.model = GenreNet(len(self.classes))
        self.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self.front = MelFrontend()

    @torch.no_grad()
    def predict_windows(self, y: np.ndarray, sr: int, max_sec: float | None = None) -> tuple[np.ndarray, list[float]]:
        """10 с терезелер (5 с қадам) бойынша ықтималдықтар (W, C) және терезелердің басталуы (с)."""
        import librosa
        from .instruments import SR
        from .transfer import FPS, HOP_F, WIN_F, windows
        if max_sec:
            y = y[:int(max_sec * sr)]
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        need = WIN_F * 320
        if len(y) < need:                                           # 10 с-тан қысқа → қайталау (оқытудағыдай)
            y = np.tile(y, int(np.ceil(need / max(len(y), 1))))
        m = self.front(torch.from_numpy(y.astype(np.float32))[None])[0].numpy()
        x = torch.from_numpy(windows(m).astype(np.float32))[:, None]
        P = np.concatenate([torch.softmax(self.model(x[i:i + 32]), 1).numpy() for i in range(0, len(x), 32)])
        return P, [i * HOP_F / FPS for i in range(len(P))]

    def predict_track(self, y: np.ndarray, sr: int, max_sec: float = 30.0) -> np.ndarray:
        return self.predict_windows(y, sr, max_sec)[0].mean(0)

    def predict_on_grid(self, y: np.ndarray, sr: int, n_seg: int, seg_sec: float = 3.0) -> np.ndarray:
        """Терезе ықтималдықтарын SpecCNN-нің 3 с сегменттер торына көшіру (S, C): әр сегментке оның ортасын
        қамтитын терезелердің орташасы. Сайттың уақыт сызығы, PDF, CSV, тарих сол торды қолданады."""
        P, starts = self.predict_windows(y, sr)
        from .transfer import WIN_F, FPS
        win = WIN_F / FPS
        out = np.zeros((n_seg, P.shape[1]), np.float32)
        for i in range(n_seg):
            c = (i + 0.5) * seg_sec
            hit = [j for j, s in enumerate(starts) if s <= c < s + win]
            out[i] = P[hit].mean(0) if hit else P[int(np.argmin([abs(s + win / 2 - c) for s in starts]))]
        return out


def main_genre_key(root: Path = ROOT) -> str:
    """Сайттағы негізгі жанр моделі: SpecCNN не EfficientAT — VALIDATION трек дәлдігі жоғарысы (test қолданылмайды)."""
    try:
        cnn = json.loads((root / "models" / "meta.json").read_text(encoding="utf-8"))["val"]["track"]["accuracy"]
        eff = json.loads((root / "models_transfer" / "meta.json").read_text(encoding="utf-8"))["best_val_track_acc"]
    except (OSError, KeyError):
        return "speccnn"
    return "efficientat" if (root / "models_transfer" / "model.pt").exists() and eff > cnn else "speccnn"


class SpecGenre:
    """SpecCNN / CRNN / Transformer (src.inference.Classifier) — трек бойынша ықтималдық."""

    def __init__(self, model_dir: str | Path):
        from .inference import Classifier
        self.clf = Classifier(model_dir)
        self.meta, self.classes = self.clf.meta, self.clf.classes

    def predict_track(self, y: np.ndarray, sr: int, max_sec: float = 30.0) -> np.ndarray:
        import librosa
        y = y[:int(max_sec * sr)]
        if sr != self.clf.cfg.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.clf.cfg.sr)
        return self.clf.predict_segments(y.astype(np.float32), max_segments=int(max_sec // 3)).mean(0)


def load(a: dict, root: Path = ROOT):
    d = root / a["dir"]
    return TransferGenre(d) if a["key"] == "efficientat" else SpecGenre(d)


def predict_all(models: dict, y: np.ndarray, sr: int, max_sec: float = 30.0) -> list[dict]:
    """Бір трекке барлық архитектураның жауабы және уақыты (сайттағы салыстыру үшін)."""
    rows = []
    for a in ARCHS:
        m = models.get(a["key"])
        if m is None:
            continue
        t0 = time.perf_counter()
        p = m.predict_track(y, sr, max_sec)
        rows.append({"key": a["key"], "name": a["name"], "classes": m.classes, "p": p,
                     "sec": time.perf_counter() - t0})
    return rows
