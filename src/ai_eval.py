"""ЖИ детекторын бағалау (models_ai).

1) Тест бөлігі (meta.json → test_files): accuracy, F1, ROC-AUC және әр дереккөз бойынша дәлдік.
2) Оқытуға мүлде кірмеген тректер: SONICS ресми test бөлігінен басқа ЖИ әндері және (берілсе)
   --real-unseen папкасындағы оқытуға қосылмаған адам әндері. Екі түрде тексеріледі:
   ogg — оқыту деректерімен бірдей өңдеу (ортадағы 30 с → OGG 16 кГц);
   raw — сайттағыдай: файл тікелей оқылады, OGG-ге айналдырылмайды.

    python -m src.ai_eval --sonics C:/Users/.../Downloads/archive --n 100
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .ai_data import AUDIO_EXT, CLIP_SEC, OUT, _convert
from .features import SR, load_uploaded_audio
from .inference import Classifier


def p_ai(clf: Classifier, y: np.ndarray) -> float:
    return float(clf.predict_segments(y, max_segments=60).mean(0)[clf.classes.index("ai")])


def middle(y: np.ndarray) -> np.ndarray:
    n = int(CLIP_SEC * SR)
    return y[(len(y) - n) // 2:(len(y) - n) // 2 + n] if len(y) > n else y


def report(name: str, y_true: list[int], p: list[float], groups: list[str]) -> dict:
    y_true, p = np.array(y_true), np.array(p)
    pred = (p >= 0.5).astype(int)
    both = len(set(y_true.tolist())) == 2        # тек ЖИ әндері болса, F1 мен ROC-AUC есептелмейді
    res = {"n": int(len(p)), "accuracy": float(accuracy_score(y_true, pred)),
           "f1_ai": float(f1_score(y_true, pred)) if both else None,
           "roc_auc": float(roc_auc_score(y_true, p)) if both else None, "by_source": {}}
    for g in sorted(set(groups)):
        m = np.array([x == g for x in groups])
        res["by_source"][g] = {"n": int(m.sum()), "accuracy": float((pred[m] == y_true[m]).mean())}
    src = ", ".join(f"{g} {v['accuracy']:.1%} (n={v['n']})" for g, v in res["by_source"].items())
    extra = f" · F1(ai) {res['f1_ai']:.3f} · ROC-AUC {res['roc_auc']:.3f}" if both else ""
    print(f"{name}: n={res['n']} · acc {res['accuracy']:.1%}{extra}\n   {src}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторын бағалау")
    ap.add_argument("--model", default="models_ai")
    ap.add_argument("--sonics", required=True)
    ap.add_argument("--real-unseen", nargs="+", default=[], help="оқытуға қосылмаған адам әндерінің папкалары")
    ap.add_argument("--real-n", type=int, default=200, help="әр папкадан ең көбі осынша трек")
    ap.add_argument("--n", type=int, default=100, help="оқытуға кірмеген ЖИ әндерінің саны")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    clf = Classifier(a.model)
    manifest = {r["file"]: r for r in csv.DictReader(open(OUT / "manifest.csv", encoding="utf-8"))}
    out = {}

    # 1) тест бөлігі
    yt, ps, gs = [], [], []
    for f in clf.meta["test_files"]:
        r = manifest[Path(f).relative_to(OUT).as_posix()]
        y, _ = sf.read(f, dtype="float32")
        yt.append(int(r["class"] == "ai")); ps.append(p_ai(clf, y)); gs.append(r["source"])
    out["test_split"] = report("Тест бөлігі", yt, ps, gs)

    # 2) оқытуға кірмеген тректер
    rng = np.random.default_rng(a.seed)
    used = {r["original"] for r in manifest.values()}
    real = []                                             # (файл, топ): топ — папка аты, мыс. real-gtzan
    for d in map(Path, a.real_unseen):
        fs = sorted(f for f in d.rglob("*") if f.suffix.lower() in AUDIO_EXT and f.name not in used)
        if len(fs) > a.real_n:
            fs = [fs[i] for i in sorted(rng.choice(len(fs), a.real_n, replace=False))]
        real += [(f, f"real-{d.name}") for f in fs]
    sonics = Path(a.sonics)
    rows = [r for r in csv.DictReader(open(sonics / "fake_songs.csv", encoding="utf-8", newline=""))
            if r["split"] == "test" and r["filename"].endswith("_0") and f"{r['filename']}.mp3" not in used]
    fake = []
    for source in ("suno", "udio"):
        part = [r for r in rows if r["source"] == source]
        fake += [(sonics / "fake_songs" / f"{part[i]['filename']}.mp3", f"sonics-{source}")
                 for i in rng.choice(len(part), a.n // 2, replace=False)]
    items = [(f, 0, g) for f, g in real] + [(f, 1, s) for f, s in fake]

    res = {"ogg": ([], [], []), "raw": ([], [], [])}
    with tempfile.TemporaryDirectory() as tmp:
        for i, (f, lab, src) in enumerate(items):
            dst = Path(tmp) / f"{i}.ogg"
            _, _, sec, _ = _convert((str(f), str(dst)))
            if sec is None:
                continue
            y_ogg, _ = sf.read(dst, dtype="float32")
            with open(f, "rb") as fh:
                y_raw = middle(load_uploaded_audio(fh, sr=SR, duration_sec=600.0))
            for k, y in (("ogg", y_ogg), ("raw", y_raw)):
                res[k][0].append(lab); res[k][1].append(p_ai(clf, y)); res[k][2].append(src)
    out["unseen_ogg"] = report("Жаңа тректер (OGG, оқытудағыдай)", *res["ogg"])
    out["unseen_raw"] = report("Жаңа тректер (бастапқы файл, сайттағыдай)", *res["raw"])
    (Path(a.model) / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Сақталды: {Path(a.model) / 'eval.json'}")


if __name__ == "__main__":
    main()
