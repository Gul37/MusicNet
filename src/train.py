"""Оқыту және бағалау. Командалық жолдан немесе қосымшадан (генератор арқылы) қолданылады."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import scan_folder, split_by_track, build_cache, SpecDataset
from .features import SpecConfig
from .model import ARCHS, SpecCNN, build_model, count_params


# ───────────────────────── метрикалар ─────────────────────────
def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def report(y_true, y_pred, classes) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, len(classes))
    per, f1s = {}, []
    for i, c in enumerate(classes):
        tp, col, row = cm[i, i], cm[:, i].sum(), cm[i, :].sum()
        p = tp / col if col else 0.0
        r = tp / row if row else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per[c] = {"precision": float(p), "recall": float(r), "f1": float(f1), "support": int(row)}
        if row:
            f1s.append(f1)
    return {"accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
            "macro_f1": float(np.mean(f1s)) if f1s else 0.0, "per_class": per,
            "confusion": cm.tolist(), "n": int(len(y_true))}


@torch.no_grad()
def predict(model, ds, batch=128):
    model.eval()
    P, Y = [], []
    for x, y in DataLoader(ds, batch_size=batch):
        P.append(torch.softmax(model(x), 1).numpy())
        Y.append(y.numpy())
    if not P:
        return np.zeros((0, 1)), np.zeros(0, dtype=int)
    return np.concatenate(P), np.concatenate(Y)


def evaluate(model, ds, classes) -> dict:
    """Сегмент деңгейі және трек деңгейі (тректің сегменттерінің ықтималдықтарын орташалау)."""
    P, Y = predict(model, ds)
    if len(Y) == 0:
        e = report([], [], classes)
        return {"segment": e, "track": e, "loss": float("nan")}
    seg = report(Y, P.argmax(1), classes)
    g = ds.groups()
    tracks = {}
    for p, y, gi in zip(P, Y, g):
        tracks.setdefault(int(gi), [[], y])[0].append(p)
    Pt = np.stack([np.mean(v[0], 0) for v in tracks.values()])
    Yt = np.array([v[1] for v in tracks.values()])
    trk = report(Yt, Pt.argmax(1), classes)
    loss = float(-np.mean(np.log(P[np.arange(len(Y)), Y] + 1e-9)))
    return {"segment": seg, "track": trk, "loss": loss}


# ───────────────────────── оқыту ─────────────────────────
def train_iter(data_dir: str, out_dir: str = "models", epochs: int = 25, lr: float = 2e-3,
               batch_size: int = 32, augment: bool = True, cfg: SpecConfig | None = None,
               widths=(32, 64, 128, 128), seed: int = 0, patience: int = 8, workers: int = 2,
               log=print, runs_dir: str | None = None, arch: str = "speccnn") -> Iterator[dict]:
    """Әр эпохадан кейін метрикалар сөздігін береді (yield). Соңында 'done'.

    runs_dir берілсе, meta.json көшірмесі runs_dir/<уақыт>_<жинақ>_<aug|noaug>/ ішіне де сақталады:
    сайттағы «Модель нұсқаларын салыстыру» бөлімі осы папкаларды оқиды.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cfg = cfg or SpecConfig()
    classes, items = scan_folder(data_dir)
    if len(classes) < 2 or len(items) < 3 * len(classes):
        raise ValueError("Кемінде 2 класс және әр класқа кемінде 3 аудиофайл керек.")
    t0 = time.time()
    specs, file_idx, bad = build_cache(items, cfg, data_dir, workers=workers, log=log)
    split = split_by_track(items, seed=seed)
    path_to_i = {p: i for i, (p, _) in enumerate(items)}
    labels = {i: c for i, (_, c) in enumerate(items)}
    sets = {k: {path_to_i[p] for p, _ in v} for k, v in split.items()}
    ds_tr = SpecDataset(specs, file_idx, labels, sets["train"], train=True, augment=augment, seed=seed)
    ds_va = SpecDataset(specs, file_idx, labels, sets["val"])
    ds_te = SpecDataset(specs, file_idx, labels, sets["test"])
    yield {"stage": "loaded", "classes": classes, "n_files": len(items), "bad": bad,
           "n_train": len(ds_tr), "n_val": len(ds_va), "n_test": len(ds_te),
           "tracks": {k: len(v) for k, v in sets.items()}, "sec": time.time() - t0}

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=len(ds_tr) > batch_size)
    model = build_model(arch, len(classes), widths=widths)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    total = max(1, epochs * len(dl_tr))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    counts = np.bincount(ds_tr.labels, minlength=len(classes)).astype(float)
    w = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    best, best_state, hist, bad_ep = -1.0, None, [], 0
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    ckpt = odir / "checkpoint.pt"
    start_ep = 1
    if ckpt.exists():                       # компьютер өшіп қалса — соңғы аяқталған эпохадан жалғастыру
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if ck.get("arch") == arch and ck.get("epochs") == epochs:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            best, best_state, hist, bad_ep = ck["best"], ck["best_state"], ck["hist"], ck["bad_ep"]
            start_ep = ck["epoch"] + 1
            yield {"stage": "resumed", "epoch": ck["epoch"]}
    t1 = time.time() - (hist[-1]["sec"] if hist else 0.0)
    for ep in range(start_ep, epochs + 1):
        if bad_ep >= patience:
            break
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in dl_tr:
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)
        ev = evaluate(model, ds_va, classes)
        rec = {"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": ev["loss"],
               "val_acc": ev["segment"]["accuracy"], "val_f1": ev["segment"]["macro_f1"],
               "val_track_acc": ev["track"]["accuracy"], "sec": time.time() - t1}
        hist.append(rec)
        if rec["val_f1"] > best:
            best, bad_ep = rec["val_f1"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_ep += 1
        tmp = odir / "checkpoint.tmp.pt"                             # толық жазылған соң ғана ауыстырылады
        torch.save({"arch": arch, "epochs": epochs, "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best, "best_state": best_state, "hist": hist,
                    "bad_ep": bad_ep}, tmp)
        tmp.replace(ckpt)
        yield {"stage": "epoch", **rec, "total_epochs": epochs}
        if bad_ep >= patience:
            yield {"stage": "early_stop", "epoch": ep}
            break

    model.load_state_dict(best_state)
    val = evaluate(model, ds_va, classes)
    test = evaluate(model, ds_te, classes)
    torch.save(model.state_dict(), odir / "model.pt")
    meta = {"arch": arch, "classes": classes, "cfg": cfg.to_dict(), "widths": list(widths), "params": count_params(model),
            "data_dir": str(data_dir), "n_files": len(items), "bad_files": bad,
            "tracks": {k: len(v) for k, v in sets.items()},
            "n_train": len(ds_tr), "n_val": len(ds_va), "n_test": len(ds_te),
            "epochs": epochs, "epochs_run": len(hist), "lr": lr, "batch": batch_size, "augment": augment,
            "train_time_sec": time.time() - t1, "history": hist,
            "val": val, "test": test,
            # ескі интерфейспен үйлесімділік
            "val_acc": val["segment"]["accuracy"], "val_loss": val["loss"],
            "confusion": test["track"]["confusion"],
            "test_files": [p for p, _ in split["test"]]}
    text = json.dumps(meta, ensure_ascii=False, indent=1)
    (odir / "meta.json").write_text(text, encoding="utf-8")
    ckpt.unlink(missing_ok=True)
    if runs_dir:
        run = Path(runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(data_dir).name}_{arch}_{'aug' if augment else 'noaug'}"
        run.mkdir(parents=True, exist_ok=True)
        (run / "meta.json").write_text(text, encoding="utf-8")
    yield {"stage": "done", "done": True, "val": val, "test": test, "classes": classes, "val_acc": meta["val_acc"]}


def main():
    ap = argparse.ArgumentParser(description="Спектрограмма жіктегішін оқыту")
    ap.add_argument("--data", default="data/gtzan")
    ap.add_argument("--out", default="models")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--arch", default="speccnn", choices=ARCHS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", default="models_runs", help="нұсқаларды салыстыруға арналған көшірмелер папкасы")
    a = ap.parse_args()
    for r in train_iter(a.data, a.out, a.epochs, a.lr, a.batch, augment=not a.no_aug, workers=a.workers,
                        runs_dir=a.runs, arch=a.arch, seed=a.seed):
        if r["stage"] == "loaded":
            print(f"Кластар: {r['classes']}\nТректер: {r['tracks']} · сегменттер train/val/test: "
                  f"{r['n_train']}/{r['n_val']}/{r['n_test']} · оқылмаған: {r['bad']}")
        elif r["stage"] == "epoch":
            print(f"эпоха {r['epoch']:>2}/{r['total_epochs']}  loss {r['train_loss']:.3f}  train_acc {r['train_acc']:.3f}  "
                  f"val_acc {r['val_acc']:.3f}  val_F1 {r['val_f1']:.3f}  val_track {r['val_track_acc']:.3f}  "
                  f"({r['sec'] / 60:.1f} мин)", flush=True)
        elif r["stage"] == "resumed":
            print(f"Жалғастыру: {r['epoch']}-эпохадан кейін (checkpoint.pt)", flush=True)
        elif r["stage"] == "early_stop":
            print(f"Ерте тоқтату: {r['epoch']}-эпоха")
        elif r["stage"] == "done":
            t = r["test"]
            print(f"TEST: сегмент acc {t['segment']['accuracy']:.3f} F1 {t['segment']['macro_f1']:.3f} · "
                  f"трек acc {t['track']['accuracy']:.3f} F1 {t['track']['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
