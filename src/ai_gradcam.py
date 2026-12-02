"""Grad-CAM: ЖИ детекторы спектрограмманың қай жиіліктеріне қарайды (аугментацияға дейін және кейін).

Әр тест трегінің ортадағы 3 сегментіне «ai» класы бойынша Grad-CAM есептеледі. Карта жиілік осі бойынша
жинақталып (уақыт бойынша орташа), қосындысы 1-ге нормаланады — «модель назарының жиілік профилі».
Сандық көрсеткіш: назардың 4 кГц-тен жоғары mel-жолақтарға түсетін үлесі. Егер модель генератордың
жоғары жиіліктегі артефактілеріне сүйенсе, бұл үлес жоғары болады; lowpass не MP3 сол жолақтарды
өшіреді, сондықтан ондай модель бұзылған дыбыста қателеседі.

    python -m src.ai_gradcam --models models_ai_noaug models_ai
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .features import CLIP_LEN
from .gradcam import grad_cam
from .inference import Classifier

OUT = Path("results")
HIGH_HZ = 4000.0


def profiles(clf: Classifier, files: list[str], per_track: int = 3) -> np.ndarray:
    ai = clf.classes.index("ai")
    rows = []
    for f in files:
        y, _ = sf.read(f, dtype="float32")
        n = max(1, len(y) // CLIP_LEN)
        mid = n // 2
        for s in range(max(0, mid - per_track // 2), min(n, mid - per_track // 2 + per_track)):
            spec = clf.spec(y[s * CLIP_LEN:(s + 1) * CLIP_LEN])
            cam, _, _ = grad_cam(clf.model, spec, ai)
            prof = cam.mean(axis=1)
            rows.append(prof / max(float(prof.sum()), 1e-9))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторының Grad-CAM жиілік профилі")
    ap.add_argument("--models", nargs="+", default=["models_ai_noaug", "models_ai"])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    base = Classifier(a.models[0])
    files = base.meta["test_files"]
    is_ai = [Path(f).parent.name == "ai" for f in files]
    cfg = base.cfg
    mel_hz = librosa.mel_frequencies(n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=min(cfg.fmax, cfg.sr / 2))
    high = mel_hz >= HIGH_HZ
    res = {"mel_hz": mel_hz.round(1).tolist(), "high_hz": HIGH_HZ, "models": {}}
    for d in a.models:
        clf = base if d == a.models[0] else Classifier(d)
        out = {}
        for name, sel in (("ai", True), ("real", False)):
            fs = [f for f, x in zip(files, is_ai) if x == sel]
            P = profiles(clf, fs)
            out[name] = {"profile": P.mean(0).round(5).tolist(), "high_share": float(P[:, high].sum(1).mean()),
                         "high_share_std": float(P[:, high].sum(1).std()), "n_segments": int(len(P))}
            print(f"{d:16} {name:4}: назардың ≥ 4 кГц үлесі {out[name]['high_share']:.1%} "
                  f"(жолақтардың {high.mean():.0%}-ы) · {len(P)} сегмент", flush=True)
        res["models"][d] = out
    res["band_share_uniform"] = float(high.mean())
    (OUT / "gradcam_ai.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Сақталды: {OUT / 'gradcam_ai.json'}")


if __name__ == "__main__":
    main()
