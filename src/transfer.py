"""Трансферлік оқыту: AudioSet-те алдын ала оқытылған EfficientAT (mn10_as) моделін жанрға бейімдеу.

SpecCNN-мен бірдей шарт: data/gtzan, split_by_track(seed) — сол train/val/test тректері.
Екі тәсіл салыстырылады:
  probe    — желі қатырылады (frozen), 960 өлшемді белгілерге логистикалық регрессия үйретіледі;
             бөлудің бірнеше seed-і бойынша орташа ± стандартты ауытқу;
  finetune — желінің барлық қабаттары жаңа 10 класты басымен бірге оқытылады
             (кездейсоқ 10 с кесінді, SpecAugment, mixup, кіші lr, ерте тоқтату).
Кіріс: 32 кГц аудио → EfficientAT-тың өз mel-фронтенді (128 жолақ) → 10 с терезе, 5 с қадам.
Mel-фронтенд оқытылмайды, сондықтан mel-спектрограммалар бір рет есептеліп, кэште сақталады.

    python -m src.transfer probe --seeds 0 1 2 3 4
    python -m src.transfer finetune --epochs 8
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import scan_folder, split_by_track
from .instruments import SR, MelFrontend, default_weights
from .train import report

ROOT = Path(__file__).resolve().parent.parent
DATA = "data/gtzan"
OUT = ROOT / "models_transfer"
FPS = SR // 320                     # mel-кадр/с (hop 320) = 100
WIN_F, HOP_F = 10 * FPS, 5 * FPS    # 10 с терезе, 5 с қадам
EMB = 960


def _backbone():
    from .effat.model import get_model
    m = get_model(width_mult=1.0, pretrained_name=None, head_type="mlp", num_classes=527)
    m.load_state_dict(torch.load(default_weights(ROOT), map_location="cpu", weights_only=True))
    return m


def mel_cache(data_dir: str = DATA, log=print):
    """Әр трек → (128, T) float16 mel. Оқылмаған файл → None."""
    import librosa
    classes, items = scan_folder(data_dir)
    path = Path(data_dir) / ".effat_mel.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        mels = [z[f"m{i}"] if f"m{i}" in z.files else None for i in range(len(items))]
        log(f"Mel кэштен жүктелді ({sum(m is not None for m in mels)} трек)")
        return classes, items, mels
    front = MelFrontend()
    mels, t0 = [], time.time()
    for i, (p, _) in enumerate(items):
        try:
            y, _ = librosa.load(p, sr=SR, mono=True, duration=30.0)
        except Exception:
            mels.append(None)
            continue
        if len(y) < WIN_F * 320:                                    # 10 с-тан қысқа → қайталау
            y = np.tile(y, int(np.ceil(WIN_F * 320 / max(len(y), 1))))
        with torch.no_grad():
            mels.append(front(torch.from_numpy(y.astype(np.float32))[None])[0].numpy().astype(np.float16))
        if (i + 1) % 200 == 0:
            log(f"  mel {i + 1}/{len(items)} ({time.time() - t0:.0f} с)")
    np.savez(path, **{f"m{i}": m for i, m in enumerate(mels) if m is not None})
    return classes, items, mels


def windows(m: np.ndarray) -> np.ndarray:
    starts = list(range(0, m.shape[1] - WIN_F + 1, HOP_F)) or [0]
    return np.stack([m[:, s:s + WIN_F] for s in starts])


def split_sets(items, mels, seed):
    sp = split_by_track(items, seed=seed)
    idx = {p: i for i, (p, _) in enumerate(items)}
    return {k: [idx[p] for p, _ in v if mels[idx[p]] is not None] for k, v in sp.items()}


@torch.no_grad()
def embed_all(model, mels, log=print):
    model.eval()
    emb, t0 = [None] * len(mels), time.time()
    for i, m in enumerate(mels):
        if m is None:
            continue
        x = torch.from_numpy(windows(m).astype(np.float32))[:, None]
        emb[i] = model(x)[1].numpy()
        if (i + 1) % 200 == 0:
            log(f"  белгілер {i + 1}/{len(mels)} ({time.time() - t0:.0f} с)")
    return emb


def _track_eval(P_by_track: dict, labels: dict, classes) -> dict:
    ids = sorted(P_by_track)
    y = np.array([labels[i] for i in ids])
    P = np.stack([P_by_track[i] for i in ids])
    return report(y, P.argmax(1), classes)


def probe(seeds=(0, 1, 2, 3, 4), data_dir: str = DATA, log=print) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    classes, items, mels = mel_cache(data_dir, log)
    cache = Path(data_dir) / ".effat_emb.npz"
    if cache.exists():
        z = np.load(cache)
        emb = [z[f"e{i}"] if f"e{i}" in z.files else None for i in range(len(items))]
    else:
        emb = embed_all(_backbone(), mels, log)
        np.savez(cache, **{f"e{i}": e for i, e in enumerate(emb) if e is not None})
    labels = {i: c for i, (_, c) in enumerate(items)}
    runs = []
    for seed in seeds:
        S = split_sets(items, mels, seed)
        X = {k: np.concatenate([emb[i] for i in v]) for k, v in S.items()}
        Y = {k: np.concatenate([[labels[i]] * len(emb[i]) for i in v]) for k, v in S.items()}
        sc = StandardScaler().fit(X["train"])
        best = None
        for C in (0.01, 0.1, 1.0):
            clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X["train"]), Y["train"])
            Pv = {i: clf.predict_proba(sc.transform(emb[i])).mean(0) for i in S["val"]}
            acc = _track_eval(Pv, labels, classes)["accuracy"]
            if best is None or acc > best[0]:
                best = (acc, C, clf)
        _, C, clf = best
        Pt = {i: clf.predict_proba(sc.transform(emb[i])).mean(0) for i in S["test"]}
        r = _track_eval(Pt, labels, classes)
        runs.append({"seed": seed, "C": C, "val_track_acc": best[0], "test_track_acc": r["accuracy"],
                     "test_macro_f1": r["macro_f1"], "n_test": r["n"], **({"test": r} if seed == 0 else {})})
        log(f"probe seed {seed}: C={C} · val {best[0]:.3f} · test трек {r['accuracy']:.3f} · macro-F1 {r['macro_f1']:.3f}")
    accs = np.array([r["test_track_acc"] for r in runs])
    out = {"method": "EfficientAT mn10 (frozen) + LogReg", "runs": runs,
           "test_track_acc_mean": float(accs.mean()), "test_track_acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0}
    log(f"probe: test трек {accs.mean():.3f} ± {out['test_track_acc_std']:.3f} ({len(accs)} seed)")
    OUT.mkdir(exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


class GenreNet(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.backbone = _backbone()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(EMB, n_classes))

    def forward(self, x):                       # (B, 1, 128, T)
        return self.head(self.backbone(x)[1])


def _spec_augment(x, rng):
    x = x.clone()
    for b in range(len(x)):
        f = int(rng.integers(0, 24)); f0 = int(rng.integers(0, 128 - f))
        t = int(rng.integers(0, 120)); t0 = int(rng.integers(0, x.shape[-1] - t))
        x[b, :, f0:f0 + f] = x[b].mean()
        x[b, :, :, t0:t0 + t] = x[b].mean()
    return x


@torch.no_grad()
def _eval(model, ids, mels, labels, classes):
    model.eval()
    P = {}
    for i in ids:
        x = torch.from_numpy(windows(mels[i]).astype(np.float32))[:, None]
        P[i] = torch.softmax(model(x), 1).mean(0).numpy()
    return _track_eval(P, labels, classes), P


def finetune(epochs: int = 8, batch: int = 16, lr: float = 1e-4, head_lr: float = 1e-3, seed: int = 0,
             crops_per_track: int = 3, patience: int = 3, data_dir: str = DATA, log=print) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes, items, mels = mel_cache(data_dir, log)
    labels = {i: c for i, (_, c) in enumerate(items)}
    S = split_sets(items, mels, seed)
    log(f"Тректер: train/val/test {len(S['train'])}/{len(S['val'])}/{len(S['test'])}")
    model = GenreNet(len(classes))
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": lr},
                             {"params": model.head.parameters(), "lr": head_lr}], weight_decay=1e-2)
    steps = epochs * math.ceil(len(S["train"]) * crops_per_track / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, head_lr], total_steps=steps, pct_start=0.1)
    hist, best, best_state, bad, t0 = [], -1.0, None, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(np.repeat(S["train"], crops_per_track))
        tl, tc, tn = 0.0, 0, 0
        for b0 in range(0, len(order), batch):
            ids = order[b0:b0 + batch]
            xs = []
            for i in ids:
                m = mels[i]
                s = int(rng.integers(0, max(1, m.shape[1] - WIN_F + 1)))
                xs.append(m[:, s:s + WIN_F].astype(np.float32))
            x = _spec_augment(torch.from_numpy(np.stack(xs))[:, None], rng)
            y = torch.tensor([labels[i] for i in ids])
            lam = float(rng.beta(0.3, 0.3))                         # mixup
            perm = torch.randperm(len(ids))
            out = model(lam * x + (1 - lam) * x[perm])
            loss = lam * F.cross_entropy(out, y, label_smoothing=0.05) + \
                   (1 - lam) * F.cross_entropy(out, y[perm], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(ids); tc += (out.argmax(1) == y).sum().item(); tn += len(ids)
        rv, _ = _eval(model, S["val"], mels, labels, classes)
        rec = {"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "val_track_acc": rv["accuracy"],
               "val_macro_f1": rv["macro_f1"], "sec": time.time() - t0}
        hist.append(rec)
        log(f"эпоха {ep}/{epochs}  loss {rec['train_loss']:.3f}  train_acc {rec['train_acc']:.3f}  "
            f"val_track {rv['accuracy']:.3f}  val_F1 {rv['macro_f1']:.3f}  ({rec['sec'] / 60:.1f} мин)")
        if rv["accuracy"] > best:
            best, bad = rv["accuracy"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log("Ерте тоқтату")
                break
    model.load_state_dict(best_state)
    rt, Pt = _eval(model, S["test"], mels, labels, classes)
    log(f"TEST: трек acc {rt['accuracy']:.3f} · macro-F1 {rt['macro_f1']:.3f} (n={rt['n']})")
    OUT.mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUT / "model.pt")
    errors = [{"file": Path(items[i][0]).name, "true": classes[labels[i]], "pred": classes[int(p.argmax())],
               "p_pred": float(p.max())} for i, p in Pt.items() if int(p.argmax()) != labels[i]]
    meta = {"method": "EfficientAT mn10 fine-tune", "classes": classes, "seed": seed, "epochs": epochs,
            "epochs_run": len(hist), "batch": batch, "lr": lr, "head_lr": head_lr, "crops_per_track": crops_per_track,
            "params": sum(p.numel() for p in model.parameters()), "history": hist, "best_val_track_acc": best,
            "test": rt, "test_errors": errors, "train_time_sec": time.time() - t0,
            "tracks": {k: len(v) for k, v in S.items()}}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Сақталды: {OUT}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EfficientAT трансферлік оқыту (жанр)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe"); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    f = sub.add_parser("finetune"); f.add_argument("--epochs", type=int, default=8); f.add_argument("--batch", type=int, default=16)
    f.add_argument("--lr", type=float, default=1e-4); f.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    probe(a.seeds) if a.cmd == "probe" else finetune(a.epochs, a.batch, a.lr, seed=a.seed)
