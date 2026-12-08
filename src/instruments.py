"""Музыкалық аспаптарды анықтау: AudioSet-те алдын ала оқытылған EfficientAT (MobileNetV3, mn10_as) моделі.

Модель 527 AudioSet класының ықтималдығын береді (multi-label, sigmoid). Біз олардың ішінен
музыкалық аспаптар мен дауыс кластарын іріктеп, сайттың тілінде көрсетеміз.
Модельді оқыту қажет емес — бұл transfer learning-тің «дайын білімді қолдану» түрі.

Салмақтар: models_instr/mn10_as_mAP_471.pt (Schmid et al., 2023; AudioSet mAP = 0,471; MIT лицензиясы).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 32000
WIN, HOP, N_FFT, N_MELS = 800, 320, 1024, 128
FMIN, FMAX = 0.0, SR // 2 - 1000  # түпнұсқа inference.py-дегі мәндер
WIN_SEC, HOP_SEC = 10.0, 5.0

# AudioSet атауы → аспап тобының коды. Атаулары үш тілде src/classes_info.py ішінде.
INSTRUMENTS = {
    "Singing": "voice",
    "Male singing": "voice",
    "Female singing": "voice",
    "Rapping": "voice",
    "Choir": "voice",
    "Guitar": "plucked",
    "Electric guitar": "plucked",
    "Acoustic guitar": "plucked",
    "Bass guitar": "plucked",
    "Steel guitar, slide guitar": "plucked",
    "Banjo": "plucked",
    "Mandolin": "plucked",
    "Ukulele": "plucked",
    "Sitar": "plucked",
    "Zither": "plucked",
    "Harp": "plucked",
    "Piano": "keys",
    "Electric piano": "keys",
    "Organ": "keys",
    "Hammond organ": "keys",
    "Synthesizer": "keys",
    "Harpsichord": "keys",
    "Accordion": "keys",
    "Drum kit": "percussion",
    "Drum machine": "percussion",
    "Snare drum": "percussion",
    "Bass drum": "percussion",
    "Hi-hat": "percussion",
    "Cymbal": "percussion",
    "Tambourine": "percussion",
    "Tabla": "percussion",
    "Timpani": "percussion",
    "Marimba, xylophone": "percussion",
    "Vibraphone": "percussion",
    "Glockenspiel": "percussion",
    "Orchestra": "ensemble",
    "String section": "ensemble",
    "Violin, fiddle": "bowed",
    "Cello": "bowed",
    "Double bass": "bowed",
    "Trumpet": "wind",
    "Trombone": "wind",
    "French horn": "wind",
    "Saxophone": "wind",
    "Flute": "wind",
    "Clarinet": "wind",
    "Harmonica": "wind",
    "Bagpipes": "wind",
}

def _labels(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8") as f:
        return [r[2] for r in list(csv.reader(f))[1:]]


def kaldi_mel_banks(n_mels, n_fft, sr, fmin, fmax) -> torch.Tensor:
    """torchaudio.compliance.kaldi.get_mel_banks (vtln_warp=1) баламасы, + бір нөлдік баған."""
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)  # noqa: E731
    n_bins = n_fft // 2
    fft_w = sr / n_fft
    m_lo, m_hi = mel(fmin), mel(fmax)
    d = (m_hi - m_lo) / (n_mels + 1)
    b = np.arange(n_mels)[:, None]
    left, center, right = m_lo + b * d, m_lo + (b + 1) * d, m_lo + (b + 2) * d
    m = mel(fft_w * np.arange(n_bins))[None, :]
    up = (m - left) / (center - left)
    down = (right - m) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))
    banks = np.pad(banks, ((0, 0), (0, 1)))
    return torch.tensor(banks, dtype=torch.float32)


class MelFrontend(nn.Module):
    """EfficientAT AugmentMelSTFT-тің eval режиміндегі баламасы (torchaudio-сыз)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(WIN, periodic=False), persistent=False)
        self.register_buffer("pre", torch.tensor([[[-0.97, 1.0]]]), persistent=False)
        self.register_buffer("mel", kaldi_mel_banks(N_MELS, N_FFT, SR, FMIN, FMAX), persistent=False)

    def forward(self, x):  # (B, L) -> (B, n_mels, T)
        x = F.conv1d(x.unsqueeze(1), self.pre).squeeze(1)
        X = torch.stft(x, N_FFT, hop_length=HOP, win_length=WIN, center=True, window=self.window, return_complex=True)
        p = X.real ** 2 + X.imag ** 2
        m = torch.matmul(self.mel, p)
        return ((m + 1e-5).log() + 4.5) / 5.0


class InstrumentTagger:
    def __init__(self, weights: str | Path, root: Path | None = None):
        from .effat.model import get_model
        root = root or Path(__file__).parent / "effat"
        self.labels = _labels(root / "class_labels_indices.csv")
        self.model = get_model(width_mult=1.0, pretrained_name=None, head_type="mlp", num_classes=527)
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.front = MelFrontend()
        self.idx = [i for i, l in enumerate(self.labels) if l in INSTRUMENTS]

    @torch.no_grad()
    def tag_segments(self, y: np.ndarray, sr: int, win_sec: float = WIN_SEC, hop_sec: float = HOP_SEC,
                     return_feats: bool = False):
        """y → (S, 527) ықтималдықтар және терезелердің басталу уақыттары (с).
        return_feats=True болса, үшінші мән — (S, 960) ішкі белгілер (қобыз жіктеуіші үшін, src/kz_instrument.py).

        Модель AudioSet-тің 10 секундтық үзінділерінде оқытылған: 5 секундтан қысқа кірісте
        оның жауабы сенімсіз. Сондықтан 10 с терезе, 5 с қадам қолданылады; қысқа аудио қайталанып толтырылады.
        """
        import librosa
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        W, H = int(win_sec * SR), int(hop_sec * SR)
        if len(y) < W:
            y = np.tile(y, int(np.ceil(W / max(len(y), 1))))[:W]
        starts = list(range(0, len(y) - W + 1, H))
        if starts[-1] + W < len(y) - H // 2:
            starts.append(len(y) - W)
        x = torch.from_numpy(np.stack([y[s:s + W] for s in starts]).astype(np.float32))
        logits, feats = self.model(self.front(x).unsqueeze(1))
        if return_feats:
            return torch.sigmoid(logits).numpy(), [s / SR for s in starts], feats.numpy()
        return torch.sigmoid(logits).numpy(), [s / SR for s in starts]

    def instruments(self, seg_probs: np.ndarray, min_score: float = 0.02, top: int = 8):
        """Тректегі аспаптар, ықтималдық бойынша сұрыпталған.

        Тығыз аралас музыкада AudioSet модельдері аспаптарға төмен абсолютті ықтималдық береді
        (мұндай үзінділер көбіне жанр бойынша белгіленген), сондықтан реті абсолютті мәннен сенімдірек.
        Деңгейлер: ≥0,30 — clear (анық), 0,10–0,30 — likely (ықтимал), 0,02–0,10 — weak (әлсіз белгі).
        """
        mean, mx = seg_probs.mean(0), seg_probs.max(0)
        rows = []
        for i in self.idx:
            score = float(mean[i])
            if score >= min_score or mx[i] >= 2 * min_score:
                level = "clear" if score >= 0.3 else ("likely" if score >= 0.1 else "weak")
                rows.append({"label": self.labels[i], "group": INSTRUMENTS[self.labels[i]], "level": level,
                             "mean": score, "max": float(mx[i]), "index": i})
        rows.sort(key=lambda r: -r["mean"])
        return rows[:top]

    def styles(self, seg_probs: np.ndarray, top: int = 3):
        """AudioSet жанр/стиль кластары бойынша «екінші пікір» (жіктеуішімізбен салыстыру үшін)."""
        lo, hi = self.labels.index("Pop music"), self.labels.index("Ska")
        m = seg_probs.mean(0)
        idx = sorted(range(lo, hi + 1), key=lambda i: -m[i])[:top]
        return [(self.labels[i], float(m[i])) for i in idx]


def default_weights(project_root: Path) -> Path:
    return project_root / "models_instr" / "mn10_as_mAP_471.pt"
