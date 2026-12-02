"""ЖИ детекторының тұрақтылығы: SpecCNN мен baseline (log-mel статистикасы + LogReg) бұзылған дыбыста.

Екі модель де оқытудағы тест бөлігінде шамамен 100 % береді, яғни таза деректе олардың айырмасы көрінбейді.
Сондықтан сол 274 тест трегі әдейі бұзылады және әр бұзылуда екі модельдің дәлдігі салыстырылады:
  clean      — өзгеріссіз;
  noise20    — ақ шу, SNR 20 дБ;
  lowpass4k  — 4 кГц-тен жоғары жиіліктер кесіледі;
  mp3_64k    — MP3 64 кбит/с-қа қайта кодталады;
  pitch+2    — тон 2 жартылай тонға көтеріледі;
  speed1.1   — 10 % жылдамдатылады (тон да өзгереді);
  aac_96k    — AAC 96 кбит/с (оқыту аугментациясында болмаған кодек);
  reverb     — бөлме жаңғырығы, RT60 0,6 с (оқыту аугментациясында болмаған).
Соңғы екеуі әділ тексеру: модель оқытуда көрмеген бұзылуға да төзімді ме.
Егер модель генератордың нәзік артефактілеріне сүйенсе, бұзылуда дәлдігі күрт түседі.

    python -m src.ai_robust --model models_ai_noaug     # аугментациясыз (бұрынғы) модель
    python -m src.ai_robust --model models_ai           # толқындық аугментациямен оқытылған модель
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import ai_augment as aug
from .baseline import _frames_features, _load
from .dataset import SpecDataset
from .inference import Classifier


# бұзылу функциялары ai_augment.py-да: оқыту мен тексеру бір кодты қолданады
UNSEEN = ("aac_96k", "reverb")          # оқыту аугментациясында мүлде болмаған бұзылулар

DISTORTIONS = {
    "clean": lambda y, sr, rng: y,
    "noise20": lambda y, sr, rng: aug.noise(y, rng, 20.0),
    "lowpass4k": lambda y, sr, rng: aug.lowpass(y, sr, 4000.0),
    "mp3_64k": lambda y, sr, rng: aug.mp3(y, sr, 64_000),
    "pitch+2": lambda y, sr, rng: aug.pitch(y, sr, 2.0),
    "speed1.1": lambda y, sr, rng: aug.speed(y, sr, 1.1),
    "aac_96k": lambda y, sr, rng: aug.aac(y, sr, 96_000),
    "reverb": lambda y, sr, rng: aug.reverb(y, sr, 0.6, 0.35),
}


def fit_baseline(data_dir: str, C: float, seed: int = 0):
    """baseline.py-дағыдай: сол кэш, сол бөлу, train бөлігінде оқытылады."""
    classes, _, specs, file_idx, sets, labels, _ = _load(data_dir, seed)
    tr = SpecDataset(specs, file_idx, labels, sets["train"])
    X = _frames_features(specs, tr.idx)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(scaler.transform(X), tr.labels)
    return classes, scaler, clf


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторының бұзылған дыбыстағы тұрақтылығы")
    ap.add_argument("--model", default="models_ai")
    ap.add_argument("--data", default="data/ai_detect")
    ap.add_argument("--C", type=float, default=None, help="LogReg C (әдепкісі — models_ai/baseline.json)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-baseline", action="store_true", help="LogReg baseline-ды өткізіп жіберу")
    a = ap.parse_args()

    cnn = Classifier(a.model)
    use_lr = not a.no_baseline
    bj = Path(a.model) / "baseline.json"
    bj = bj if bj.exists() else Path("models_ai_noaug") / "baseline.json"
    C = a.C or json.loads(bj.read_text(encoding="utf-8"))["logreg"]["C"]
    if use_lr:
        classes, scaler, lr = fit_baseline(a.data, C, a.seed)
        assert classes == cnn.classes, (classes, cnn.classes)
    classes = cnn.classes
    ai = classes.index("ai")
    sr = cnn.cfg.sr
    files = cnn.meta["test_files"]
    y_true = np.array([int(Path(f).parent.name == "ai") for f in files])
    groups = [Path(f).name.split("__")[0] for f in files]

    kinds = ("cnn", "logreg") if use_lr else ("cnn",)
    P = {d: {k: [] for k in kinds} for d in DISTORTIONS}
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for i, f in enumerate(files):
        y, fsr = sf.read(f, dtype="float32")
        assert fsr == sr, (f, fsr)
        for d, fn in DISTORTIONS.items():
            z = fn(y, sr, rng)
            z = z / max(float(np.max(np.abs(z))), 1e-9)                      # ai_data-дағыдай шың нормалау
            S = cnn._segments(z, 10)
            with torch.no_grad():
                P[d]["cnn"].append(float(torch.softmax(cnn.model(S), 1)[:, ai].mean()))
            if use_lr:
                X = scaler.transform(_frames_features(S[:, 0].numpy(), np.arange(len(S))))
                P[d]["logreg"].append(float(lr.predict_proba(X)[:, ai].mean()))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}  ({time.time() - t0:.0f} с)", flush=True)

    out = {"n": len(files), "C": C, "unseen": list(UNSEEN), "results": {},
           "per_track": {"y_ai": y_true.tolist(), "source": groups,
                         "p_ai": {d: [round(v, 6) for v in P[d]["cnn"]] for d in DISTORTIONS}}}
    print(f"\n{'бұзылу':11} | {'CNN acc':>8} {'AUC':>6} | {'LogReg acc':>10} {'AUC':>6}")
    for d in DISTORTIONS:
        row = {}
        for k in kinds:
            p = np.array(P[d][k])
            pred = (p >= 0.5).astype(int)
            by = {}
            for g in sorted(set(groups)):
                mask = np.array([x == g for x in groups])
                by[g] = float((pred[mask] == y_true[mask]).mean())
            row[k] = {"accuracy": float((pred == y_true).mean()), "roc_auc": float(roc_auc_score(y_true, p)),
                      "by_source": by}
        out["results"][d] = row
        lr_txt = f"{row['logreg']['accuracy']:10.1%} {row['logreg']['roc_auc']:6.3f}" if use_lr else "—"
        print(f"{d:11} | {row['cnn']['accuracy']:8.1%} {row['cnn']['roc_auc']:6.3f} | {lr_txt}"
              + ("   (оқытуда болмаған)" if d in UNSEEN else ""))
    (Path(a.model) / "robustness.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Сақталды: {Path(a.model) / 'robustness.json'}")


if __name__ == "__main__":
    main()
