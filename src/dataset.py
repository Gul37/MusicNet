"""Деректер: root/<класс>/*.wav → 3 с сегменттер → log-mel кэші.

Маңызды: train/val/test бөлу ТРЕК (файл) деңгейінде жасалады. Бір тректің сегменттері
әртүрлі бөліктерге түспейді, әйтпесе дәлдік жасанды түрде жоғары шығады (деректер ағуы).
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import SpecConfig, CLIP_LEN, log_mel, spec_augment

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".au"}
MAX_SEGMENTS = 10   # бір файлдан ең көбі 10 × 3 с = 30 с


def _has_audio(d: Path) -> bool:
    return any(f.suffix.lower() in AUDIO_EXT for f in d.iterdir() if f.is_file())


def find_class_root(root: str | Path) -> Path:
    """Класс папкалары жатқан директорияны табады (мыс. data/gtzan/Data/genres_original)."""
    root = Path(root)
    for c in [root] + sorted(p for p in root.rglob("*") if p.is_dir()):
        subs = [p for p in c.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if len([s for s in subs if _has_audio(s)]) >= 2:
            return c
    raise FileNotFoundError(f"{root} ішінде аудиосы бар кемінде 2 класс папкасы табылмады")


def scan_folder(root: str | Path):
    root = find_class_root(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and _has_audio(p))
    items = []
    for ci, c in enumerate(classes):
        for f in sorted((root / c).iterdir()):
            if f.suffix.lower() in AUDIO_EXT:
                items.append((str(f), ci))
    return classes, items


def split_by_track(items, fracs=(0.7, 0.15, 0.15), seed=0):
    """Әр класс ішінде файлдарды араластырып train/val/test-ке бөледі (әр бөлікке кемінде 1 файл)."""
    rng = np.random.default_rng(seed)
    by_cls: dict[int, list] = {}
    for it in items:
        by_cls.setdefault(it[1], []).append(it)
    out = {"train": [], "val": [], "test": []}
    for lst in by_cls.values():
        lst = [lst[i] for i in rng.permutation(len(lst))]
        n = len(lst)
        if n >= 3:
            n_te = max(1, int(round(n * fracs[2])))
            n_va = max(1, int(round(n * fracs[1])))
        else:
            n_te, n_va = 0, 0
        out["test"] += lst[:n_te]
        out["val"] += lst[n_te:n_te + n_va]
        out["train"] += lst[n_te + n_va:]
    return out


def _segments(args):
    """Бір файл → log-mel сегменттері (S, n_mels, T) float16. Оқылмаса None."""
    path, cfg_dict = args
    import librosa
    cfg = SpecConfig(**cfg_dict)
    try:
        y, _ = librosa.load(path, sr=cfg.sr, mono=True, duration=CLIP_LEN / cfg.sr * MAX_SEGMENTS)
    except Exception as e:  # мыс. GTZAN-дағы бүлінген jazz.00054.wav
        return path, None, f"{type(e).__name__}"
    if len(y) < cfg.sr or np.abs(y).max() < 1e-4:
        return path, None, "тым қысқа немесе үнсіз"
    segs = []
    for s in range(0, len(y), CLIP_LEN):
        piece = y[s:s + CLIP_LEN]
        if len(piece) < CLIP_LEN // 2 and segs:
            break
        if len(piece) < CLIP_LEN:
            piece = np.pad(piece, (0, CLIP_LEN - len(piece)))
        segs.append(log_mel(piece.astype(np.float32), cfg).astype(np.float16))
    return path, np.stack(segs), None


def build_cache(items, cfg: SpecConfig, cache_dir: str | Path, workers: int = 2, log=print):
    """Барлық файлдың спектрограммаларын бір рет есептеп, кэшке сақтайды (қайта оқытуда жылдам)."""
    key = hashlib.md5(json.dumps([cfg.to_dict(), [p for p, _ in items]], sort_keys=True).encode()).hexdigest()[:10]
    cache = Path(cache_dir) / f".spec_cache_{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        log(f"Спектрограммалар кэштен жүктелді ({len(z['file_idx'])} сегмент)")
        return z["specs"], z["file_idx"], json.loads(str(z["bad"]))
    specs, file_idx, bad = [], [], []
    path_to_i = {p: i for i, (p, _) in enumerate(items)}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (path, arr, err) in enumerate(ex.map(_segments, [(p, cfg.to_dict()) for p, _ in items], chunksize=8)):
            if arr is None:
                bad.append([Path(path).name, err])
            else:
                specs.append(arr)
                file_idx += [path_to_i[path]] * len(arr)
            if (k + 1) % 200 == 0:
                log(f"  {k + 1}/{len(items)} файл өңделді")
    specs = np.concatenate(specs)
    file_idx = np.array(file_idx, dtype=np.int32)
    np.savez(cache, specs=specs, file_idx=file_idx, bad=json.dumps(bad, ensure_ascii=False))
    log(f"Дайын: {len(file_idx)} сегмент, оқылмаған файлдар: {len(bad)}")
    return specs, file_idx, bad


class SpecDataset(Dataset):
    """Кэштегі спектрограммалардан берілген файлдардың сегменттері."""

    def __init__(self, specs, file_idx, labels_by_file: dict, files: set, train=False, augment=True, seed=0):
        self.idx = np.array([i for i, f in enumerate(file_idx) if int(f) in files], dtype=np.int64)
        self.specs, self.file_idx = specs, file_idx
        self.labels = np.array([labels_by_file[int(file_idx[i])] for i in self.idx], dtype=np.int64)
        self.train, self.augment = train, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        s = self.specs[self.idx[k]].astype(np.float32)
        if self.train and self.augment:
            s = np.roll(s, int(self.rng.integers(0, s.shape[1])), axis=1)          # уақыт бойынша жылжыту
            s = np.clip(s + float(self.rng.uniform(-0.1, 0.05)), 0, 1)            # дыбыс деңгейі (≈ −8…+4 дБ)
            s = spec_augment(s, self.rng, max_freq_mask=8, max_time_mask=25)      # SpecAugment
        return torch.from_numpy(s)[None], int(self.labels[k])

    def groups(self):
        return self.file_idx[self.idx]
