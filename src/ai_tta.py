"""ЖИ детекторы: тест кезіндегі аугментация (test-time augmentation, TTA).

Мәселе: толқындық аугментациядан кейін де жылдамдығы 10 %-ға өзгерген тректе дәлдік 58 % (robustness.json),
бірақ ROC-AUC 0,89 — модель ЖИ мен адамды әлі ажыратады, тек ЖИ ықтималдығы 0,5 шегінен төмен түседі.
Шешім (қайта оқытусыз): тректі бірнеше жылдамдықта қайта сынап (resample), ықтималдықтарды біріктіру.
Жылдамдатылған трек 1/1,1 жылдамдықта бастапқы күйіне жақындайды.

Адал хаттама: TTA нұсқасы (жылдамдықтар жиыны және орташа/максимум) VALIDATION тректерінде таңдалады
(барлық бұзылудағы орташа дәлдік; таза дыбыстағы дәлдік 0,5 %-дан артық төмендемеуі керек), test тек
таңдалған нұсқа мен TTA-сыз нұсқаны салыстыруға қолданылады. Бұзылулар ai_robust.DISTORTIONS-пен бірдей.

    python -m src.ai_tta --model models_ai          → models_ai/tta.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import roc_auc_score

from . import ai_augment as aug
from .ai_robust import DISTORTIONS
from .dataset import scan_folder, split_by_track
from .inference import Classifier

RATES = (1 / 1.1, 0.95, 1.0, 1.05, 1.1)
MODES = {"none": ((1.0,), "mean"),
         "undo_mean": ((1 / 1.1, 1.0), "mean"), "undo_max": ((1 / 1.1, 1.0), "max"),
         "speed3_mean": ((1 / 1.1, 1.0, 1.1), "mean"), "speed3_max": ((1 / 1.1, 1.0, 1.1), "max"),
         "speed5_mean": (RATES, "mean"), "speed5_max": (RATES, "max")}
CLEAN_TOL = 0.005
CROP_SEC = 40.0


@torch.no_grad()
def p_ai(cnn: Classifier, y: np.ndarray, ai: int) -> float:
    return float(torch.softmax(cnn.model(cnn._segments(y, 10)), 1)[:, ai].mean())


def tta(cnn: Classifier, y: np.ndarray, sr: int, mode: str) -> float:
    """Сайтта қолданылатын функция: y — 16 кГц толқын, mode — MODES кілті."""
    ai = cnn.classes.index("ai")
    rates, agg = MODES[mode]
    ps = [p_ai(cnn, y if r == 1.0 else aug.speed(y, sr, r), ai) for r in rates]
    return float(np.mean(ps) if agg == "mean" else np.max(ps))


def collect(cnn: Classifier, files: list[str], seed: int, log=print, cache: Path | None = None) -> dict:
    """P[d][r] — әр бұзылу d мен әр жылдамдық r үшін тректердің ЖИ ықтималдығы.
    cache берілсе, әр 10 тректен кейін сақталады: компьютер өшсе, қайта іске қосқанда жалғасады."""
    ai = cnn.classes.index("ai")
    sr = cnn.cfg.sr
    P = {d: {r: [] for r in RATES} for d in DISTORTIONS}
    start = 0
    if cache is not None and cache.exists():
        z = json.loads(cache.read_text(encoding="utf-8"))
        if z["files"] == files:
            P = {d: {float(r): v for r, v in rows.items()} for d, rows in z["P"].items()}
            start = z["done"]
            log(f"  кэштен жалғасу: {start}/{len(files)}")
    t0 = time.time()
    for i, f in enumerate(files):
        if i < start:
            continue
        rng = np.random.default_rng([seed, i])                 # әр тректің өз кездейсоқтығы — жалғастыруға тәуелсіз
        y, fsr = sf.read(f, dtype="float32")
        assert fsr == sr, (f, fsr)
        # модель тек алғашқы 10 × 3 с-ты көреді; 40 с жылдамдық өзгергенде де жетеді, ал бұзылуларды
        # бүкіл тректе есептеу (әсіресе тон жылжыту) ондаған есе баяу
        y = y[:int(CROP_SEC * sr)]
        for d, fn in DISTORTIONS.items():
            z = aug.peak_norm(fn(y, sr, rng))
            for r in RATES:
                P[d][r].append(p_ai(cnn, z if r == 1.0 else aug.speed(z, sr, r), ai))
        if cache is not None and ((i + 1) % 10 == 0 or i + 1 == len(files)):
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps({"files": files, "done": i + 1,
                                       "P": {d: {str(r): v for r, v in rows.items()} for d, rows in P.items()}}),
                           encoding="utf-8")
            tmp.replace(cache)
        if (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(files)} ({time.time() - t0:.0f} с)")
    return P


def score(P: dict, y_true: np.ndarray, mode: str) -> dict:
    rates, agg = MODES[mode]
    out = {}
    for d in P:
        M = np.array([P[d][r] for r in rates])
        p = M.mean(0) if agg == "mean" else M.max(0)
        out[d] = {"accuracy": float(((p >= 0.5).astype(int) == y_true).mean()), "roc_auc": float(roc_auc_score(y_true, p))}
    out["_mean_acc"] = float(np.mean([out[d]["accuracy"] for d in P]))
    out["_min_acc"] = float(np.min([out[d]["accuracy"] for d in P]))
    return out


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторы: TTA нұсқасын val-да таңдау, test-те тексеру")
    ap.add_argument("--model", default="models_ai")
    ap.add_argument("--data", default="data/ai_detect")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    cnn = Classifier(a.model)
    _, items = scan_folder(a.data)
    split = split_by_track(items, seed=a.seed)
    files = {"val": [p for p, _ in split["val"]], "test": cnn.meta["test_files"]}
    assert set(files["test"]) == {p for p, _ in split["test"]}, "test бөлігі модель meta.json-ымен сәйкес емес"
    res = {"rates": list(RATES), "modes": {k: [list(v[0]), v[1]] for k, v in MODES.items()}, "clean_tol": CLEAN_TOL}
    scores = {}
    for part in ("val", "test"):
        log(f"{part}: {len(files[part])} трек × {len(DISTORTIONS)} бұзылу × {len(RATES)} жылдамдық")
        y_true = np.array([int(Path(f).parent.name == "ai") for f in files[part]])
        P = collect(cnn, files[part], a.seed, log, cache=Path(a.model) / f".tta_cache_{part}.json")
        scores[part] = {m: score(P, y_true, m) for m in MODES}
    val = scores["val"]
    ok = [m for m in MODES if val[m]["clean"]["accuracy"] >= val["none"]["clean"]["accuracy"] - CLEAN_TOL]
    chosen = max(ok, key=lambda m: (val[m]["_mean_acc"], val[m]["_min_acc"]))
    res.update({"chosen": chosen, "use": chosen != "none", "val": val, "test": scores["test"]})
    (Path(a.model) / "tta.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"\nval бойынша таңдалды: {chosen}")
    log(f"{'бұзылу':11} | {'val: TTA-сыз → ' + chosen:>28} | {'test: TTA-сыз → ' + chosen:>28}")
    for d in DISTORTIONS:
        v0, v1 = val["none"][d]["accuracy"], val[chosen][d]["accuracy"]
        t0, t1 = scores["test"]["none"][d]["accuracy"], scores["test"][chosen][d]["accuracy"]
        log(f"{d:11} | {v0:12.1%} → {v1:6.1%}       | {t0:12.1%} → {t1:6.1%}")
    log(f"Сақталды: {Path(a.model) / 'tta.json'}")


if __name__ == "__main__":
    main()
