"""Базалық шешімдер (baseline) және жанр моделінің қателерін талдау.

SpecCNN-мен бірдей шартта: сол кэштегі log-mel сегменттер, сол трек деңгейіндегі бөлу (seed=0).

1) Көпшілік класс: әрқашан train-дегі ең жиі жанрды атайды.
2) «Bag of frames»: әр 3 с сегменттің әр mel-жолағы бойынша орташа мән мен стандартты ауытқу
   (64 + 64 = 128 белгі) → StandardScaler → көпкластық логистикалық регрессия.
   C параметрі validation бөлігіндегі macro-F1 бойынша таңдалады; test тек соңғы бағалауға.
3) --errors: оқытылған SpecCNN test тректерінің қайсысын қате жіктегенін тізеді.

    python -m src.baseline --data data/gtzan
    python -m src.baseline --data data/gtzan --errors --model models
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .dataset import SpecDataset, build_cache, scan_folder, split_by_track
from .features import SpecConfig
from .model import SpecCNN
from .train import evaluate, report


def _load(data_dir: str, seed: int = 0):
    cfg = SpecConfig()
    classes, items = scan_folder(data_dir)
    specs, file_idx, bad = build_cache(items, cfg, data_dir, log=lambda *_: None)
    split = split_by_track(items, seed=seed)
    path_to_i = {p: i for i, (p, _) in enumerate(items)}
    sets = {k: {path_to_i[p] for p, _ in v} for k, v in split.items()}
    labels = {i: c for i, (_, c) in enumerate(items)}
    return classes, items, specs, file_idx, sets, labels, bad


def _frames_features(specs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x = specs[idx].astype(np.float32)               # (N, n_mels, T)
    return np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1)


def _track_report(P: np.ndarray, y: np.ndarray, groups: np.ndarray, classes) -> dict:
    tracks: dict[int, list] = {}
    for p, t, g in zip(P, y, groups):
        tracks.setdefault(int(g), [[], t])[0].append(p)
    Pt = np.stack([np.mean(v[0], 0) for v in tracks.values()])
    Yt = np.array([v[1] for v in tracks.values()])
    return report(Yt, Pt.argmax(1), classes)


def run_baselines(data_dir: str, seed: int = 0) -> dict:
    classes, _, specs, file_idx, sets, labels, _ = _load(data_dir, seed)
    part = {k: SpecDataset(specs, file_idx, labels, v) for k, v in sets.items()}
    out = {}

    # 1) көпшілік класс
    t0 = time.time()
    majority = int(np.bincount(part["train"].labels).argmax())
    te = part["test"]
    pred = np.full(len(te.labels), majority)
    P = np.eye(len(classes))[pred]
    out["majority"] = {"segment": report(te.labels, pred, classes),
                       "track": _track_report(P, te.labels, te.groups(), classes),
                       "sec": time.time() - t0}

    # 2) log-mel статистикасы + логистикалық регрессия, C — validation бойынша
    t0 = time.time()
    X = {k: _frames_features(specs, d.idx) for k, d in part.items()}
    scaler = StandardScaler().fit(X["train"])
    X = {k: scaler.transform(v) for k, v in X.items()}
    search = {}
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(X["train"], part["train"].labels)
        search[C] = report(part["val"].labels, clf.predict(X["val"]), classes)["macro_f1"]
    best_c = max(search, key=search.get)
    clf = LogisticRegression(C=best_c, max_iter=3000, random_state=seed).fit(X["train"], part["train"].labels)
    P = clf.predict_proba(X["test"])
    out["logreg"] = {"C": best_c, "val_macro_f1_by_C": search,
                     "segment": report(te.labels, P.argmax(1), classes),
                     "track": _track_report(P, te.labels, te.groups(), classes),
                     "sec": time.time() - t0}
    return out


def test_errors(data_dir: str, model_dir: str = "models", seed: int = 0) -> list[dict]:
    """SpecCNN қате жіктеген test тректері: шын жанр, болжам және сенімділік."""
    classes, items, specs, file_idx, sets, labels, _ = _load(data_dir, seed)
    meta = json.loads((Path(model_dir) / "meta.json").read_text(encoding="utf-8"))
    model = SpecCNN(len(classes), widths=tuple(meta["widths"]))
    model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    te = SpecDataset(specs, file_idx, labels, sets["test"])
    check = evaluate(model, te, classes)["track"]["accuracy"]
    with torch.no_grad():
        P = torch.softmax(model(torch.from_numpy(specs[te.idx].astype(np.float32))[:, None]), 1).numpy()
    tracks: dict[int, list] = {}
    for p, g in zip(P, te.groups()):
        tracks.setdefault(int(g), []).append(p)
    errors = []
    for g, ps in tracks.items():
        p = np.mean(ps, 0)
        true, pred = labels[g], int(p.argmax())
        if pred != true:
            errors.append({"file": Path(items[g][0]).name, "true": classes[true], "pred": classes[pred],
                           "p_pred": float(p[pred]), "p_true": float(p[true])})
    return sorted(errors, key=lambda e: -e["p_pred"]) + [{"track_accuracy_check": check}]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Базалық шешімдер және SpecCNN қателерін талдау")
    ap.add_argument("--data", default="data/gtzan")
    ap.add_argument("--model", default="models")
    ap.add_argument("--errors", action="store_true", help="SpecCNN-нің қате жіктеген test тректері")
    ap.add_argument("--out", default=None, help="нәтижені JSON ретінде сақтау")
    a = ap.parse_args()
    res = test_errors(a.data, a.model) if a.errors else run_baselines(a.data)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
