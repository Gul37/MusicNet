"""Аудиодан спектрограмма алу: STFT -> mel -> log (дБ)."""
from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from typing import BinaryIO

import av
import numpy as np
import librosa

SR = 16000          # дискретизация жиілігі
CLIP_SEC = 3.0      # бір үлгінің ұзақтығы
CLIP_LEN = int(SR * CLIP_SEC)


@dataclass
class SpecConfig:
    sr: int = SR
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 64
    fmin: float = 20.0
    fmax: float = 8000.0

    def to_dict(self) -> dict:
        return asdict(self)


def load_audio(path_or_file, sr: int = SR, clip_len: int = CLIP_LEN, offset_sec: float = 0.0) -> np.ndarray:
    """Аудионы моно етіп жүктейді, ұзындығын clip_len-ге келтіреді."""
    y, _ = librosa.load(path_or_file, sr=sr, mono=True, offset=offset_sec, duration=clip_len / sr)
    return fix_length(y, clip_len)


def load_uploaded_audio(data: bytes | BinaryIO, sr: int = 32000, duration_sec: float = 600.0) -> np.ndarray:
    """Жүктелген аудионы, соның ішінде M4A-ны, моноға айналдырып шектелген ұзақтықта оқиды."""
    try:
        source = io.BytesIO(data) if isinstance(data, bytes) else data
        if hasattr(source, "seek"):
            source.seek(0)
        with av.open(source) as container:
            stream = next(iter(container.streams.audio), None)
            if stream is None:
                raise ValueError("Файлда аудио жолы жоқ.")

            resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
            max_samples = int(sr * duration_sec)
            chunks = []
            sample_count = 0

            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    samples = converted.to_ndarray().reshape(-1)
                    remaining = max_samples - sample_count
                    if remaining <= 0:
                        break
                    samples = samples[:remaining]
                    chunks.append(samples)
                    sample_count += len(samples)
                if sample_count >= max_samples:
                    break

            if sample_count == 0:
                raise ValueError("Файлдан аудио оқылмады.")
            return np.concatenate(chunks).astype(np.float32, copy=False)
    except av.error.FFmpegError as exc:
        try:
            source.seek(0)
            y, _ = librosa.load(source, sr=sr, mono=True, duration=duration_sec)
        except Exception as fallback_exc:
            raise ValueError(
                f"Аудио форматын оқу мүмкін болмады. PyAV: {exc}; librosa: {fallback_exc}"
            ) from fallback_exc
        if len(y) == 0:
            raise ValueError("Файлдан аудио оқылмады.")
        return y.astype(np.float32, copy=False)


def fix_length(y: np.ndarray, clip_len: int = CLIP_LEN) -> np.ndarray:
    if len(y) < clip_len:
        y = np.pad(y, (0, clip_len - len(y)))
    return y[:clip_len].astype(np.float32)


def normalize(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / peak * 0.95).astype(np.float32) if peak > 1e-8 else y.astype(np.float32)


def stft_db(y: np.ndarray, cfg: SpecConfig) -> np.ndarray:
    """Сызықтық жиілікті STFT спектрограммасы (дБ)."""
    S = np.abs(librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length)) ** 2
    return librosa.power_to_db(S, ref=np.max, top_db=80.0)


def log_mel(y: np.ndarray, cfg: SpecConfig | None = None) -> np.ndarray:
    """Log-mel спектрограмма, пішіні (n_mels, T), мәндері шамамен [0, 1]."""
    cfg = cfg or SpecConfig()
    M = librosa.feature.melspectrogram(
        y=y, sr=cfg.sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
        n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=min(cfg.fmax, cfg.sr / 2),
    )
    db = librosa.power_to_db(M, ref=1.0, amin=1e-10, top_db=None)
    # тұрақты масштаб: [-80, 0] дБ -> [0, 1]
    return np.clip((db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)


def spec_augment(spec: np.ndarray, rng: np.random.Generator,
                 max_freq_mask: int = 8, max_time_mask: int = 20, n_masks: int = 2) -> np.ndarray:
    """SpecAugment: кездейсоқ жиілік және уақыт жолақтарын жасыру."""
    s = spec.copy()
    n_mels, T = s.shape
    fill = float(s.mean())
    for _ in range(n_masks):
        f = int(rng.integers(0, max_freq_mask + 1))
        f0 = int(rng.integers(0, max(1, n_mels - f)))
        s[f0:f0 + f, :] = fill
        t = int(rng.integers(0, max_time_mask + 1))
        t0 = int(rng.integers(0, max(1, T - t)))
        s[:, t0:t0 + t] = fill
    return s


def augment_wave(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Толқындық аугментация: уақыт бойынша жылжыту, күшейту, шу."""
    y = np.roll(y, int(rng.integers(-CLIP_LEN // 8, CLIP_LEN // 8)))
    y = y * float(rng.uniform(0.6, 1.0))
    y = y + rng.normal(0, rng.uniform(0, 0.01), size=y.shape).astype(np.float32)
    return y.astype(np.float32)
