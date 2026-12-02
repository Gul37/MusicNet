"""Grad-CAM: модель спектрограмманың қай аймағына қарап шешім қабылдағанын көрсетеді."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, spec: np.ndarray, target: int | None = None):
    """spec: (n_mels, T). Қайтарады: (cam (n_mels, T) [0..1], логиттер, target)."""
    model.eval()
    x = torch.from_numpy(spec)[None, None].float().requires_grad_(True)
    fmap = model.features(x)
    fmap.retain_grad()
    logits = model.head(fmap)
    if target is None:
        target = int(logits.argmax(1))
    model.zero_grad()
    logits[0, target].backward()
    w = fmap.grad.mean(dim=(2, 3), keepdim=True)          # арна салмақтары
    cam = F.relu((w * fmap).sum(1, keepdim=True))          # (1,1,h,w)
    cam = F.interpolate(cam, size=spec.shape, mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().numpy()
    if cam.max() > 1e-9:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam, logits.detach()[0].numpy(), target
