"""Архитектураларды салыстыру: SpecCNN ↔ CRNN ↔ Transformer ↔ EfficientAT (transfer learning).

Барлық модель БІРДЕЙ test тректерінде (models/meta.json → test_files, split_by_track(seed=0), 150 трек)
шикі аудиодан қайта бағаланады: әр модель өз кірісін өзі есептейді (сайттағыдай), трек бағасы — алғашқы
30 с бойынша. Сонда жұптасқан салыстыру мүмкін: McNemar дәл тесті (әр модель ↔ SpecCNN, трек деңгейінде).
Оқыту туралы мәліметтер (параметр саны, эпоха, уақыт, валидация қисығы) әр модельдің meta.json-ынан алынады.

    python -m src.arch_compare          → results/arch_compare.json, results/arch_confusion.png, results/arch_curves.png
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import arch_zoo as az
from .train import report

RES = Path("results")


def _labels(files: list[str], classes: list[str]) -> list[int]:
    return [classes.index(Path(f).parent.name) for f in files]


def _mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    from scipy.stats import binomtest
    wa, wb = int((a & ~b).sum()), int((b & ~a).sum())
    return {"only_this": wa, "only_base": wb, "p": float(binomtest(wa, wa + wb, 0.5).pvalue) if wa + wb else 1.0}


def evaluate(log=print, max_sec: float = 30.0) -> dict:
    import librosa
    base = json.loads((az.ROOT / "models" / "meta.json").read_text(encoding="utf-8"))
    classes, files = base["classes"], base["test_files"]
    y_true = np.array(_labels(files, classes))
    audio = {}
    for f in files:
        try:
            audio[f] = librosa.load(f, sr=None, mono=True, duration=max_sec)
        except Exception as e:                       # GTZAN-дағы бүлінген jazz.00054.wav
            log(f"  оқылмады: {Path(f).name} ({type(e).__name__})")
    keep = np.array([f in audio for f in files])
    out = {"classes": classes, "n_test": int(keep.sum()), "max_sec": max_sec, "models": {}}
    for a in az.available():
        t0 = time.time()
        m = az.load(a)
        if m.classes != classes:
            log(f"{a['name']}: кластар реті басқа, өткізілді")
            continue
        P, secs = [], []
        for f in files:
            if f not in audio:
                continue
            y, sr = audio[f]
            s0 = time.perf_counter()
            P.append(m.predict_track(y, sr, max_sec))
            secs.append(time.perf_counter() - s0)
        P = np.stack(P)
        yt = y_true[keep]
        r = report(yt, P.argmax(1), classes)
        meta = m.meta
        hist = [{"epoch": h["epoch"], "val_track_acc": h.get("val_track_acc")} for h in meta.get("history", [])]
        out["models"][a["key"]] = {
            "name": a["name"], "family": a["family"], "dir": a["dir"],
            "params": int(meta.get("params") or 0), "epochs_run": meta.get("epochs_run"),
            "train_min": (meta.get("train_time_sec") or 0) / 60, "lr": meta.get("lr"),
            "test_track_acc": r["accuracy"], "test_macro_f1": r["macro_f1"], "confusion": r["confusion"],
            "per_class_f1": {c: v["f1"] for c, v in r["per_class"].items()},
            "meta_test_track_acc": (meta.get("test") or {}).get("track", meta.get("test", {})).get("accuracy"),
            "sec_per_track": float(np.median(secs[1:] if len(secs) > 1 else secs)),
            "correct": (P.argmax(1) == yt).tolist(), "history": hist}
        log(f"{a['name']:12} test трек acc {r['accuracy']:.1%} · macro-F1 {r['macro_f1']:.3f} · "
            f"{out['models'][a['key']]['sec_per_track'] * 1000:.0f} мс/трек · {time.time() - t0:.0f} с")
    if "speccnn" in out["models"]:
        b = np.array(out["models"]["speccnn"]["correct"])
        for k, v in out["models"].items():
            if k != "speccnn":
                v["mcnemar_vs_speccnn"] = _mcnemar(np.array(v["correct"]), b)
    probe = az.ROOT / "models_transfer" / "probe.json"
    if probe.exists():
        p = json.loads(probe.read_text(encoding="utf-8"))
        out["probe"] = {"method": p["method"], "mean": p["test_track_acc_mean"], "std": p["test_track_acc_std"],
                        "seeds": len(p["runs"])}
    return out


def figures(res: dict) -> None:
    import matplotlib.pyplot as plt
    from .plots import fig_confusions, fig_runs_curves
    M = res["models"]
    f = fig_confusions({v["name"]: v["confusion"] for v in M.values()}, res["classes"])
    f.savefig(RES / "arch_confusion.png", dpi=150); plt.close(f)
    runs = {v["name"]: v["history"] for v in M.values() if v["history"]}
    if runs:
        f = fig_runs_curves(runs, key="val_track_acc")
        f.savefig(RES / "arch_curves.png", dpi=150); plt.close(f)


def main():
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    RES.mkdir(exist_ok=True)
    res = evaluate(lambda s: print(s, flush=True))
    (RES / "arch_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    figures(res)
    print(f"Сақталды: {RES / 'arch_compare.json'}, arch_confusion.png, arch_curves.png")


if __name__ == "__main__":
    main()
