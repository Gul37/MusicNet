"""Дайын модельді жүктеу және болжам жасау."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .features import SpecConfig, CLIP_LEN, fix_length, log_mel
from .gradcam import grad_cam
from .model import build_model


class Classifier:
    def __init__(self, model_dir: str | Path = "models"):
        d = Path(model_dir)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.cfg = SpecConfig(**self.meta["cfg"])
        widths = tuple(self.meta.get("widths", (16, 32, 64, 96)))
        # SpecCNN (әдепкі), CRNN не Transformer; Grad-CAM мен embedding тек SpecCNN-де бар (features/head)
        self.arch = self.meta.get("arch", "speccnn")
        self.model = build_model(self.arch, len(self.classes), widths=widths)
        self.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    def spec(self, y: np.ndarray) -> np.ndarray:
        return log_mel(fix_length(y), self.cfg)

    def _segments(self, y: np.ndarray, max_segments: int) -> torch.Tensor:
        """Толқынды 3 с сегменттерге бөліп, спектрограммалар батчын қайтарады (S, 1, n_mels, T)."""
        segs = []
        for s in range(0, max(len(y), 1), CLIP_LEN):
            piece = y[s:s + CLIP_LEN]
            if len(piece) < CLIP_LEN // 2 and segs:
                break
            segs.append(self.spec(piece))
            if len(segs) >= max_segments:
                break
        return torch.from_numpy(np.stack(segs))[:, None]

    @torch.no_grad()
    def predict_segments(self, y: np.ndarray, max_segments: int = 10) -> np.ndarray:
        """Әр 3 с сегменттің класс ықтималдықтары (S, C)."""
        return torch.softmax(self.model(self._segments(y, max_segments)), dim=1).numpy()

    @torch.no_grad()
    def analyze_segments(self, y: np.ndarray, max_segments: int = 10**6) -> tuple[np.ndarray, np.ndarray]:
        """Ықтималдықтар (S, C) және тректің ішкі векторы (embedding).

        Embedding — соңғы конволюциялық қабаттың глобал орташасы, барлық сегменттер бойынша
        орташаланып, L2 бойынша нормаланған. Екі тректің ұқсастығы — осы векторлардың скаляр көбейтіндісі.
        """
        fmap = self.model.features(self._segments(y, max_segments))
        probs = torch.softmax(self.model.head(fmap), dim=1).numpy()
        emb = fmap.mean(dim=(2, 3)).mean(0).numpy()
        return probs, emb / max(float(np.linalg.norm(emb)), 1e-9)

    def embed(self, y: np.ndarray, max_segments: int = 10**6) -> np.ndarray:
        return self.analyze_segments(y, max_segments)[1]

    def predict(self, y: np.ndarray) -> np.ndarray:
        return self.predict_segments(y).mean(0)

    def explain(self, y: np.ndarray, target: int | None = None):
        s = self.spec(y)
        cam, logits, t = grad_cam(self.model, s, target)
        return s, cam, t

    @property
    def is_demo(self) -> bool:
        return set(self.classes) <= {"pluck", "bass", "drums", "pad", "lead"}


def model_exists(model_dir: str | Path = "models") -> bool:
    d = Path(model_dir)
    return (d / "model.pt").exists() and (d / "meta.json").exists()
