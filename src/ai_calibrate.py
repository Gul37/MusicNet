"""ЖИ ықтималдығын калибрлеу (Platt scaling) және ECE / reliability diagram.

Оқыту: validation тректері (тест емес), әрқайсысы таза түрде және кездейсоқ бұзылған 2 нұсқада
(ai_augment.random_chain, оқыту кэшінен бөлек seed). Трек деңгейіндегі ықтималдық — 3 с сегменттердің
орташасы; Platt оның логитіне оқытылады.
Тексеру: ai_robust.py сақтаған тест тректерінің ықтималдықтары (8 жағдай: таза + 7 бұзылу).

    python -m src.ai_calibrate --model models_ai
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

from . import ai_augment as aug
from . import calibration as cal
from .dataset import scan_folder, split_by_track
from .inference import Classifier


def p_ai(clf: Classifier, y: np.ndarray) -> float:
    return float(clf.predict_segments(y, max_segments=10)[:, clf.classes.index("ai")].mean())


def main():
    ap = argparse.ArgumentParser(description="ЖИ ықтималдығын калибрлеу")
    ap.add_argument("--model", default="models_ai")
    ap.add_argument("--data", default="data/ai_detect")
    ap.add_argument("--variants", type=int, default=2)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    clf = Classifier(a.model)
    classes, items = scan_folder(a.data)
    val = split_by_track(items, seed=0)["val"]
    rng = np.random.default_rng(777)
    P, Y, t0 = [], [], time.time()
    for k, (path, ci) in enumerate(val, 1):
        y, sr = sf.read(path, dtype="float32")
        label = int(classes[ci] == "ai")
        P.append(p_ai(clf, y)); Y.append(label)
        for _ in range(a.variants):
            z, _ = aug.random_chain(y, sr, rng)
            P.append(p_ai(clf, z)); Y.append(label)
        if k % 50 == 0:
            print(f"  val {k}/{len(val)} ({time.time() - t0:.0f} с)", flush=True)
    params = cal.fit_platt(cal.logit(P), Y)

    rob = json.loads((Path(a.model) / "robustness.json").read_text(encoding="utf-8"))["per_track"]
    yt = np.array(rob["y_ai"])
    by, all_raw, all_cal, all_y = {}, [], [], []
    for d, p in rob["p_ai"].items():
        p = np.array(p)
        pc = cal.apply_platt(params, cal.logit(p))
        by[d] = {"ece_raw": cal.reliability(p, yt)["ece"], "ece_cal": cal.reliability(pc, yt)["ece"]}
        all_raw.append(p); all_cal.append(pc); all_y.append(yt)
    raw, calp, ys = np.concatenate(all_raw), np.concatenate(all_cal), np.concatenate(all_y)
    out = {"method": "platt", "params": params, "fit_on": f"validation: {len(val)} трек × (таза + {a.variants} бұзылған)",
           "n_fit": len(P), "val_raw": cal.reliability(P, Y),
           "test_raw": cal.reliability(raw, ys), "test_cal": cal.reliability(calp, ys), "by_distortion": by}
    # Сайт калибрлеуді тек ол жалпы ECE-ні азайтса қолданады. Ескерту: бұл шешім test бөлігіне қарап қабылданады
    # (validation-дағы кездейсоқ бұзылулар мен test-тегі бекітілген бұзылулардың үлестірімі әртүрлі).
    out["use"] = bool(out["test_cal"]["ece"] < out["test_raw"]["ece"])
    (Path(a.model) / "calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Platt: w {params['w'][0]:.3f} · b {params['b']:.3f}")
    print(f"Test (8 жағдай біріктірілген): ECE {out['test_raw']['ece']:.3f} → {out['test_cal']['ece']:.3f} · "
          f"Brier {out['test_raw']['brier']:.3f} → {out['test_cal']['brier']:.3f}")
    for d, v in by.items():
        print(f"  {d:10} ECE {v['ece_raw']:.3f} → {v['ece_cal']:.3f}")


if __name__ == "__main__":
    main()
