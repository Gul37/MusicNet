"""ЖИ детекторы: трансферлік оқыту (EfficientAT, AudioSet) ↔ нөлден оқытылған SpecCNN.

Сұрақ: AudioSet-тің 2 млн үзіндісінде үйренген жалпы дыбыс белгілері ЖИ әнін адам әнінен ажырата ала ма
және бұзылған дыбысқа (шу, MP3, жылдамдық…) нөлден оқытылған SpecCNN-нен төзімдірек пе?

Хаттама (SpecCNN-мен бірдей):
  - деректер data/ai_detect, split_by_track(seed=0) — models_ai/meta.json-дағы сол test тректері;
  - әр тректің алғашқы 30 с (SpecCNN де 10 × 3 с көреді), 16 кГц → 32 кГц → EfficientAT mel → 10 с терезе,
    5 с қадам → желі қатырылған (frozen), 960 өлшемді белгі;
  - LogReg (StandardScaler), C және «аугментация бар/жоқ» VALIDATION трек дәлдігі бойынша таңдалады
    (таза + бұзылған val тректерінің орташасы); аугментация — ai_augment.random_chain-нің бір нұсқасы
    (SpecCNN оқытуындағыдай: шу/MP3/lowpass/тон/жылдамдық);
  - test: ai_robust.DISTORTIONS-тағы 8 жағдай, дәлдік (шек 0,5) және ROC-AUC.

    python -m src.ai_transfer          → models_ai_transfer/{probe.json, logreg.npz}, results/ai_transfer.json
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
from .ai_robust import DISTORTIONS, UNSEEN
from .dataset import scan_folder, split_by_track

OUT = Path("models_ai_transfer")
RES = Path("results")
CROP_SEC = 30.0
CACHE = Path("data/ai_detect/.effat_ai_emb")


class Embedder:
    def __init__(self):
        from .instruments import MelFrontend
        from .transfer import _backbone
        self.net = _backbone().eval()
        self.front = MelFrontend()

    @torch.no_grad()
    def __call__(self, y16: np.ndarray, crop: float | None = CROP_SEC) -> np.ndarray:
        """16 кГц толқын → (W, 960) терезе белгілері. Оқытудағыдай 16 кГц-тен (8 кГц-ке дейінгі жолақ) 32 кГц-ке.
        crop=None — бүкіл трек (сайт), әйтпесе алғашқы crop секунд (бағалау)."""
        import librosa
        from .instruments import SR
        from .transfer import WIN_F, windows
        y = librosa.resample(y16[:int(crop * 16000)] if crop else y16, orig_sr=16000, target_sr=SR)
        need = WIN_F * 320
        if len(y) < need:
            y = np.tile(y, int(np.ceil(need / max(len(y), 1))))
        m = self.front(torch.from_numpy(y.astype(np.float32))[None])[0].numpy()
        return self.net(torch.from_numpy(windows(m).astype(np.float32))[:, None])[1].numpy()


def _load(f: str) -> np.ndarray:
    y, sr = sf.read(f, dtype="float32")
    assert sr == 16000, (f, sr)
    return y[:int((CROP_SEC + 5) * sr)]                   # жылдамдық өзгергенде де 30 с жетеді


def embed_sets(emb: Embedder, split: dict, log=print, seed: int = 0) -> dict:
    """E[name] — тректер бойынша терезе белгілерінің тізімі. Әр бөлік CACHE папкасында сақталады, бөлік ішінде
    де әр 50 тректен кейін: компьютер өшсе, қайта іске қосқанда сол жерден жалғасады."""
    CACHE.mkdir(parents=True, exist_ok=True)
    E: dict = {}
    t0 = time.time()
    plan = [("train", "clean"), ("val", "clean"), ("test", "clean"), ("train", "aug")]
    plan += [("val", d) for d in DISTORTIONS if d != "clean"] + [("test", d) for d in DISTORTIONS if d != "clean"]
    for part, kind in plan:
        path = CACHE / f"{part}__{kind}.npz"
        out = []
        if path.exists():
            z = np.load(path, allow_pickle=True)
            if list(z["files"]) == split[part][:len(z["files"])]:
                out = list(z["E"])
        for i in range(len(out), len(split[part])):
            y = _load(split[part][i])
            rng = np.random.default_rng([seed, i, len(kind)])      # жалғастыруға тәуелсіз кездейсоқтық
            if kind == "aug":
                y, _ = aug.random_chain(y, 16000, rng)
            elif kind != "clean":
                y = DISTORTIONS[kind](y, 16000, rng)
            out.append(emb(aug.peak_norm(y)))
            if (i + 1) % 50 == 0 or i + 1 == len(split[part]):
                arr = np.empty(len(out), dtype=object)
                arr[:] = out
                tmp = path.with_name(path.stem + ".tmp.npz")
                np.savez(tmp, E=arr, files=np.array(split[part][:len(out)]))
                tmp.replace(path)
        E[f"{part}/{kind}"] = out
        log(f"  {part}/{kind}: {len(out)} трек ({time.time() - t0:.0f} с)")
    return E


def _track_p(clf, sc, tracks: list[np.ndarray], ai: int) -> np.ndarray:
    """ЖИ ықтималдығы. Белгі: 1 = ЖИ (y), ал scan_folder-дегі «ai» индексі 0 — сондықтан баған clf.classes_ бойынша."""
    col = list(clf.classes_).index(1)
    return np.array([clf.predict_proba(sc.transform(w))[:, col].mean() for w in tracks])


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторы: EfficientAT трансферлік оқыту және тұрақтылық")
    ap.add_argument("--data", default="data/ai_detect")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    classes, items = scan_folder(a.data)
    ai = classes.index("ai")
    sp = split_by_track(items, seed=a.seed)
    split = {k: [p for p, _ in v] for k, v in sp.items()}
    base = json.loads(Path("models_ai/meta.json").read_text(encoding="utf-8"))
    assert set(base["test_files"]) == set(split["test"]), "test бөлігі models_ai-мен сәйкес емес"
    y = {k: np.array([int(Path(f).parent.name == "ai") for f in v]) for k, v in split.items()}
    E = embed_sets(Embedder(), split, log, a.seed)

    # ── таңдау: C × {аугментациясыз, аугментациямен} — тек validation ──
    val_kinds = [k for k in E if k.startswith("val/")]
    best = None
    for use_aug in (False, True):
        Xtr = np.concatenate(E["train/clean"] + (E["train/aug"] if use_aug else []))
        ytr = np.concatenate([[c] * len(w) for c, w in zip(y["train"], E["train/clean"])]
                             + ([[c] * len(w) for c, w in zip(y["train"], E["train/aug"])] if use_aug else []))
        sc = StandardScaler().fit(Xtr)
        for C in (0.001, 0.01, 0.1, 1.0):
            clf = LogisticRegression(C=C, max_iter=3000, random_state=a.seed).fit(sc.transform(Xtr), ytr)
            accs = {k: float(((_track_p(clf, sc, E[k], ai) >= 0.5).astype(int) == y["val"]).mean()) for k in val_kinds}
            score = float(np.mean(list(accs.values())))
            log(f"val: aug={use_aug} C={C}: орташа {score:.3f} · таза {accs['val/clean']:.3f} · "
                f"speed1.1 {accs.get('val/speed1.1', float('nan')):.3f}")
            if best is None or score > best[0]:
                best = (score, use_aug, C, clf, sc, accs)
    score, use_aug, C, clf, sc, vaccs = best
    log(f"Таңдалды (val): aug={use_aug}, C={C}, val орташа {score:.3f}")

    # ── test: 8 жағдай ──
    rob = json.loads(Path("models_ai/robustness.json").read_text(encoding="utf-8"))["results"]
    tta_p = Path("models_ai/tta.json")
    tta = json.loads(tta_p.read_text(encoding="utf-8")) if tta_p.exists() else None
    rows = {}
    for d in DISTORTIONS:
        p = _track_p(clf, sc, E[f"test/{d}"], ai)
        rows[d] = {"accuracy": float(((p >= 0.5).astype(int) == y["test"]).mean()),
                   "roc_auc": float(roc_auc_score(y["test"], p)), "unseen": d in UNSEEN,
                   "speccnn_accuracy": rob[d]["cnn"]["accuracy"], "speccnn_auc": rob[d]["cnn"]["roc_auc"]}
        if tta and tta.get("use"):
            rows[d]["speccnn_tta_accuracy"] = tta["test"][tta["chosen"]][d]["accuracy"]
    res = {"method": "EfficientAT mn10 (frozen, AudioSet) + LogReg", "selected_on_val": {"augment": use_aug, "C": C,
           "val_mean_acc": score, "val": vaccs}, "n_test": int(len(y["test"])), "test": rows,
           "tta_mode": tta["chosen"] if tta and tta.get("use") else None}
    OUT.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    np.savez(OUT / "logreg.npz", coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_,
             mean=sc.mean_, scale=sc.scale_)
    (OUT / "probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (RES / "ai_transfer.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"\n{'бұзылу':11} | {'SpecCNN':>8} | {'EfficientAT':>11} | AUC SpecCNN → EfficientAT")
    for d, r in rows.items():
        log(f"{d:11} | {r['speccnn_accuracy']:8.1%} | {r['accuracy']:11.1%} | {r['speccnn_auc']:.3f} → {r['roc_auc']:.3f}"
            + ("  (оқытуда болмаған)" if r["unseen"] else ""))
    log(f"Сақталды: {OUT / 'probe.json'}, {RES / 'ai_transfer.json'}")
    ens = ensemble(clf, sc, E, split, y, ai, log)
    if ens:
        for d, r in rows.items():
            r["ensemble_accuracy"] = ens["test"][d]["accuracy"]
            r["ensemble_auc"] = ens["test"][d]["roc_auc"]
        res["ensemble"] = {k: v for k, v in ens.items() if k != "test"}
        (OUT / "probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        (RES / "ai_transfer.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / "ensemble.json").write_text(json.dumps(ens, ensure_ascii=False, indent=1), encoding="utf-8")


def ensemble(clf, sc, E: dict, split: dict, y: dict, ai: int, log=print) -> dict | None:
    """p = w · p_SpecCNN + (1 − w) · p_EfficientAT; w VALIDATION-да таңдалады (8 жағдайдың орташа дәлдігі,
    тең болса — таза дыбыстағы дәлдік). SpecCNN ықтималдықтары ai_tta.py кэшінен (жылдамдық 1,0, бірдей бұзылулар)."""
    caches = {p: Path(f"models_ai/.tta_cache_{p}.json") for p in ("val", "test")}
    if not all(c.exists() for c in caches.values()):
        log("Ансамбль өткізілді: models_ai/.tta_cache_*.json жоқ (алдымен python -m src.ai_tta)")
        return None
    P = {}
    for part, c in caches.items():
        tc = json.loads(c.read_text(encoding="utf-8"))
        order = {f: i for i, f in enumerate(tc["files"])}
        idx = [order[f] for f in split[part]]                     # split ретіне келтіру
        P[part] = {d: (np.array(tc["P"][d]["1.0"])[idx], _track_p(clf, sc, E[f"{part}/{d}"], ai)) for d in DISTORTIONS}

    def score(part, w):
        out = {}
        for d, (pc, pe) in P[part].items():
            p = w * pc + (1 - w) * pe
            out[d] = {"accuracy": float(((p >= 0.5).astype(int) == y[part]).mean()),
                      "roc_auc": float(roc_auc_score(y[part], p))}
        return out

    grid = [round(w, 1) for w in np.linspace(0, 1, 11)]
    val = {w: score("val", w) for w in grid}
    mean = lambda s: float(np.mean([v["accuracy"] for v in s.values()]))
    w = max(grid, key=lambda w: (mean(val[w]), val[w]["clean"]["accuracy"]))
    test = score("test", w)
    log(f"Ансамбль (val-да таңдалды): w_SpecCNN = {w} · val орташа {mean(val[w]):.3f} · test орташа {mean(test):.3f}, "
        f"таза {test['clean']['accuracy']:.3f}, ең нашар {min(v['accuracy'] for v in test.values()):.3f}")
    return {"w_speccnn": w, "chosen_on": "val", "val_mean_acc": mean(val[w]), "test_mean_acc": mean(test),
            "test_min_acc": float(min(v["accuracy"] for v in test.values())), "test": test,
            "val_grid": {str(k): mean(v) for k, v in val.items()}}


class EnsembleAI:
    """Сайттағы ЖИ детекторы: w · SpecCNN + (1 − w) · EfficientAT(AudioSet) + LogReg (models_ai_transfer/)."""

    def __init__(self):
        z = np.load(OUT / "logreg.npz")
        self.coef, self.b = z["coef"][0], float(z["intercept"][0])
        self.mean, self.scale = z["mean"], z["scale"]
        assert list(z["classes"]) == [0, 1]                         # predict_proba[:, 1] = σ(шешім) = P(ЖИ)
        self.w = json.loads((OUT / "ensemble.json").read_text(encoding="utf-8"))["w_speccnn"]
        self.emb = Embedder()

    def p_eff(self, y16: np.ndarray) -> float:
        W = self.emb(y16, crop=None)
        logit = ((W - self.mean) / self.scale) @ self.coef + self.b
        return float((1 / (1 + np.exp(-logit))).mean())

    def combine(self, p_cnn: float, p_eff: float) -> float:
        return self.w * p_cnn + (1 - self.w) * p_eff


if __name__ == "__main__":
    main()
