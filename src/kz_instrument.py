"""Қазақ ұлттық аспабын (қобыз) анықтау: AudioSet-те алдын ала оқытылған EfficientAT (mn10_as) белгілері + логистикалық регрессия.

Неге керек: AudioSet-те қобыз да, домбыра да жоқ, сондықтан дайын аспап моделі қобызды «скрипка», «виолончель» не
«ішекті-ысқышты аспап» деп қана атайды. Біз дайын модельдің 960 өлшемді ішкі белгілерін аламыз да (transfer
learning, «linear probe»), олардың үстіне шағын жіктеуіш оқытамыз.

Деректер:
    оң мысалдар  — data/kz_traditional/ (labels.csv: kobyz, kobyz+dombra; «unsure» оқытуға кірмейді);
    теріс мысалдар — GTZAN (әр жанрдан 20 трек, соның ішінде скрипкасы бар classical) және кітапханадағы 100 ән.
Бағалау: файл деңгейінде 5 бөлікті StratifiedGroupKFold — бір файлдың үзінділері train мен test-ке қатар түспейді.
Салыстыру: AudioSet-тің өз «Bowed string instrument» класы (оқытусыз).

    python -m src.kz_instrument evaluate   → results/kz_instrument.json
    python -m src.kz_instrument train      → models_kz_instr/probe.npz (барлық деректе)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .features import load_uploaded_audio
from .instruments import SR, InstrumentTagger, default_weights

ROOT = Path(__file__).resolve().parent.parent
POS_DIR = ROOT / "data" / "kz_traditional"
CACHE = POS_DIR / ".emb_cache.npz"
OUT = ROOT / "models_kz_instr"
RES = ROOT / "results" / "kz_instrument.json"
CROP_SEC, WIN_SEC, HOP_SEC = 60.0, 10.0, 5.0
BOWED = ["Bowed string instrument", "Violin, fiddle", "Cello", "String section"]
THRESHOLD = 0.5


def _dataset(seed: int = 0) -> list[tuple[Path, int, str]]:
    """(файл, белгі, көзі): 1 — қобыз бар, 0 — жоқ."""
    items = []
    with open(POS_DIR / "labels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"].startswith("kobyz"):
                items.append((POS_DIR / r["file"], 1, "қобыз"))
    rng = random.Random(seed)
    for g in sorted((ROOT / "data" / "gtzan").iterdir()):
        if g.is_dir():
            fs = sorted(p for p in g.iterdir() if p.suffix.lower() in {".wav", ".au", ".mp3"})
            items += [(p, 0, f"GTZAN {g.name}") for p in rng.sample(fs, min(20, len(fs)))]
    lib = sorted(p for p in (ROOT / "data" / "library").iterdir()
                 if p.suffix.lower() in {".mp3", ".m4a", ".wav", ".flac", ".ogg"}
                 and not any(k in p.name.lower() for k in ("қобыз", "кобыз", "kobyz", "qobyz")))
    items += [(p, 0, "кітапхана") for p in rng.sample(lib, min(100, len(lib)))]
    return items


def middle_crop(y: np.ndarray, sec: float = CROP_SEC) -> np.ndarray:
    n = int(sec * SR)
    if len(y) <= n:
        return y
    s = (len(y) - n) // 2
    return y[s:s + n]


class Probe:
    """Сайтта қолданылатын дайын жіктеуіш: тегтеушінің белгілері → қобыз ықтималдығы."""

    def __init__(self, path: Path = OUT / "probe.npz"):
        with np.load(path) as z:
            self.mu, self.sd, self.w, self.b = z["mu"], z["sd"], z["w"], float(z["b"])
        meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
        self.threshold = float(meta.get("threshold", THRESHOLD))

    def segment_p(self, feats: np.ndarray) -> np.ndarray:
        z = (feats - self.mu) / self.sd
        return 1.0 / (1.0 + np.exp(-(z @ self.w + self.b)))

    def track_p(self, feats: np.ndarray) -> float:
        return float(self.segment_p(feats).mean())


@torch.no_grad()
def embed(tagger: InstrumentTagger, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y (32 кГц) → (S, 960) белгілер және (S, 527) AudioSet ықтималдықтары, 10 с терезе, 5 с қадам."""
    W, H = int(WIN_SEC * SR), int(HOP_SEC * SR)
    if len(y) < W:
        y = np.tile(y, int(np.ceil(W / max(len(y), 1))))[:W]
    starts = list(range(0, len(y) - W + 1, H))
    x = torch.from_numpy(np.stack([y[s:s + W] for s in starts]).astype(np.float32))
    logits, feats = tagger.model(tagger.front(x).unsqueeze(1))
    return feats.numpy(), torch.sigmoid(logits).numpy()


def _k(kind: str, p: Path) -> str:
    """Кэш кілті: npz ішінде «:» мен «\» бар жол атаулары сақталмайды, сондықтан хэш."""
    import hashlib
    return f"{kind}_{hashlib.md5(str(Path(p).resolve()).encode()).hexdigest()}"


def _embed_all(items, log=print) -> dict:
    cache = {}
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as z:
            cache = {k: z[k] for k in z.files}
    tagger = InstrumentTagger(default_weights(ROOT))
    todo = [p for p, _, _ in items if _k("F", p) not in cache and _k("BAD", p) not in cache]
    log(f"белгілер: барлығы {len(items)}, кэште {len(items) - len(todo)}, қалды {len(todo)}")
    t0 = time.time()
    for i, p in enumerate(todo, 1):
        try:
            with open(p, "rb") as fh:
                y = load_uploaded_audio(fh, sr=SR, duration_sec=1200)
        except ValueError:                                    # бүлінген файл — бағалауға кірмейді
            log(f"  оқылмады, өткізілді: {p.name}")
            cache[_k("BAD", p)] = np.zeros(1, np.float32)
            continue
        F, P = embed(tagger, middle_crop(y))
        cache[_k("F", p)], cache[_k("P", p)] = F.astype(np.float32), P.astype(np.float32)
        if i % 25 == 0 or i == len(todo):
            np.savez(CACHE, **cache)
            log(f"  {i}/{len(todo)} ({time.time() - t0:.0f} с)")
    np.savez(CACHE, **cache)
    items[:] = [it for it in items if _k("F", it[0]) in cache]
    bowed = [tagger.labels.index(l) for l in BOWED]
    return {"F": [cache[_k("F", p)] for p, _, _ in items], "P": [cache[_k("P", p)] for p, _, _ in items], "bowed": bowed}


def _fit(Xs: list[np.ndarray], ys: list[int]):
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate(Xs)
    y = np.concatenate([np.full(len(x), t) for x, t in zip(Xs, ys)])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
    return mu, sd, clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def _p(model, F: np.ndarray) -> float:
    mu, sd, w, b = model
    return float((1 / (1 + np.exp(-(((F - mu) / sd) @ w + b)))).mean())


def _metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    from sklearn.metrics import roc_auc_score
    pred = s >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {"auc": float(roc_auc_score(y, s)), "accuracy": (tp + tn) / len(y), "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1), "false_alarm": fp / max(fp + tn, 1), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluate(seed: int = 0, log=print) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold
    items = _dataset(seed)
    E = _embed_all(items, log)
    y = np.array([t for _, t, _ in items])
    src = [s for _, _, s in items]
    score = np.zeros(len(items))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups=np.arange(len(y))):
        m = _fit([E["F"][i] for i in tr], [int(y[i]) for i in tr])
        for i in te:
            score[i] = _p(m, E["F"][i])
    base = np.array([float(P[:, E["bowed"]].max(1).mean()) for P in E["P"]])
    # Базалық шек: AudioSet ықтималдығының теріс мысалдардағы 95-перцентилі (жалған дабыл ≈ 5 %)
    base_thr = float(np.quantile(base[y == 0], 0.95))
    res = {
        "n_files": len(items), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()), "crop_sec": CROP_SEC,
        "protocol": "5-fold StratifiedGroupKFold (файл деңгейі), seed 0",
        "probe": _metrics(y, score, THRESHOLD), "threshold": THRESHOLD,
        "audioset_bowed": {**_metrics(y, base, base_thr), "threshold": base_thr},
        "false_alarm_by_source": {s: float(np.mean([score[i] >= THRESHOLD for i in range(len(y)) if src[i] == s]))
                                  for s in sorted(set(src)) if s != "қобыз"},
        "missed": [items[i][0].name for i in range(len(y)) if y[i] == 1 and score[i] < THRESHOLD],
        "false_alarms": [f"{items[i][0].name} ({src[i]}, {score[i]:.2f})" for i in range(len(y)) if y[i] == 0 and score[i] >= THRESHOLD],
    }
    RES.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: res[k] for k in ("probe", "audioset_bowed", "missed", "false_alarms")}, ensure_ascii=False, indent=1))
    return res


def train(seed: int = 0, log=print) -> None:
    items = _dataset(seed)
    E = _embed_all(items, log)
    mu, sd, w, b = _fit(E["F"], [t for _, t, _ in items])
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "probe.npz", mu=mu, sd=sd, w=w, b=np.float32(b))
    ev = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    (OUT / "meta.json").write_text(json.dumps({
        "method": "EfficientAT mn10_as белгілері (960) + LogisticRegression(C=0.1, balanced)",
        "classes": ["қобыз жоқ", "қобыз бар"], "threshold": THRESHOLD, "seed": seed,
        "n_pos": int(sum(t for _, t, _ in items)), "n_neg": int(sum(1 - t for _, t, _ in items)),
        "cv": ev.get("probe"), "baseline_audioset_bowed": ev.get("audioset_bowed"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"сақталды: {OUT / 'probe.npz'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evaluate", "train"])
    a = ap.parse_args()
    torch.set_num_threads(8)
    (evaluate if a.cmd == "evaluate" else train)()
