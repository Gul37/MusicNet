"""Әуен ұқсастығына арналған нейрондық желі (терең оқыту бөлігі) және гибрид іздеу.

Идея (cover song identification, ByteCover/CoverHunter бағытының жеңіл, өздігінен оқитын нұсқасы):
  ≈12 с chroma терезесі → CNN → 128 өлшемді вектор (embedding). Бір әуеннің әртүрлі нұсқалары
  жақын, әртүрлі әндер алыс векторлар беруі керек.

Транспозицияға тәуелсіздік құрылымда: конволюция нота осі бойынша дөңгелек (circular) толтырумен
жүреді, сондықтан әуенді 1–11 жартытонға жылжыту ішкі белгілерді де дөңгелек жылжытады; соңында
нота осі бойынша max алынады → вектор тональдікке тәуелсіз.

Оқыту — өздігінен (self-supervised), арнайы кавер-деректер керек емес: кітапхананың өз әндерінен
бір фрагменттің екі өзгертілген көрінісі (темп ±15 %, уақыт ығысуы, шу, кадр түсіп қалуы, тон) — оң жұп;
батчтағы басқа әндер — теріс. Шығын функциясы InfoNCE (NT-Xent). Әндер train/val/test-ке трек
деңгейінде бөлінеді: тест әндерін желі көрмейді.

Гибрид: желі кітапханадан ең ұқсас K әнді жылдам іріктейді, соңғы шешімді (қай секунд, Qmax ұпайы)
классикалық Qmax береді (matching.melody).

    python -m src.melody_net train       # models_melody/ (кітапхана индексінің chroma кадрларынан)
    python -m src.melody_net evaluate    # үш әдісті салыстыру: classical / cnn / hybrid
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import matching as m

WIN = 32                     # терезе: 32 кадр × 0,37 с ≈ 12 с
HOP_IDX = 4                  # кітапхана терезелерінің қадамы ≈ 1,5 с
EMB = 128
SHORTLIST_K = m.NET_SHORTLIST   # гибридте Qmax-пен тексерілетін тректер
MODEL_DIR = Path("models_melody")
CACHE_PATH = Path("data/melody_index.npz")


# ───────────────────────── модель ─────────────────────────
class CircConv(nn.Module):
    """Conv2d: нота осі (H=12) бойынша дөңгелек, уақыт осі бойынша нөлдік толтыру."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = torch.cat([x[:, :, -1:], x, x[:, :, :1]], dim=2)
        x = F.pad(x, (1, 1, 0, 0))
        return F.relu(self.bn(self.conv(x)))


class MelodyNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 128), emb: int = EMB):
        super().__init__()
        layers, c = [], 1
        for i, w in enumerate(widths):
            layers += [CircConv(c, w), CircConv(w, w)]
            if i < len(widths) - 1:
                layers.append(nn.MaxPool2d((1, 2)))      # тек уақыт бойынша: нота осі 12 болып қалады
            c = w
        self.features = nn.Sequential(*layers)
        t_out = WIN // 2 ** (len(widths) - 1)
        self.head = nn.Sequential(nn.Linear(c * t_out, 256), nn.ReLU(), nn.Linear(256, emb))

    def forward(self, x):                                 # x: (B, 1, 12, WIN)
        h = self.features(x).amax(dim=2)                  # нота осі бойынша max → тональдікке тәуелсіз
        return F.normalize(self.head(h.flatten(1)), dim=1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ───────────────────────── деректер ─────────────────────────
def _norm_frames(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-6)


def view(Fm: np.ndarray, start: int, rng, augment: bool = True) -> np.ndarray:
    """Трек кадрларынан (12, T) бір терезе (12, WIN). augment=True: темп, ығысу, тон, шу, түсіп қалу."""
    T = Fm.shape[1]
    if not augment:
        seg = Fm[:, start:start + WIN]
        return np.pad(seg, ((0, 0), (0, WIN - seg.shape[1])), mode="edge") if seg.shape[1] < WIN else seg
    rate = rng.uniform(0.85, 1.18)
    src = max(4, int(round(WIN * rate)))
    s = int(np.clip(start + rng.integers(-2, 3), 0, max(0, T - src)))
    seg = Fm[:, s:s + src]
    if seg.shape[1] < src:
        seg = np.pad(seg, ((0, 0), (0, src - seg.shape[1])), mode="edge")
    x_new = np.linspace(0, seg.shape[1] - 1, WIN)              # темп: сызықтық интерполяция (12 қатар бірге)
    i0 = np.floor(x_new).astype(int)
    i1 = np.minimum(i0 + 1, seg.shape[1] - 1)
    w = (x_new - i0)[None]
    seg = seg[:, i0] * (1 - w) + seg[:, i1] * w
    seg = np.roll(seg, int(rng.integers(0, 12)), axis=0)
    seg = np.clip(seg + rng.normal(0, rng.uniform(0.0, 0.08), seg.shape), 0, None)
    drop = rng.random(WIN) < rng.uniform(0.0, 0.1)
    seg[:, drop] = 0
    return _norm_frames(seg).astype(np.float32)


def split_tracks(n: int, seed: int = 0, fracs=(0.7, 0.1, 0.2)) -> dict[str, list[int]]:
    p = np.random.default_rng(seed).permutation(n)
    n_te, n_va = int(round(n * fracs[2])), int(round(n * fracs[1]))
    return {"test": sorted(p[:n_te].tolist()), "val": sorted(p[n_te:n_te + n_va].tolist()),
            "train": sorted(p[n_te + n_va:].tolist())}


def info_nce(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    logits = a @ b.T / tau
    y = torch.arange(len(a))
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


@torch.no_grad()
def pair_accuracy(model: MelodyNet, frames: list[np.ndarray], rng, per_track: int = 4) -> float:
    """Валидация: әр терезенің өзгертілген көрінісі бойынша өзінің жұбын барлық терезелердің ішінен табу."""
    model.eval()
    A, B = [], []
    for Fm in frames:
        T = Fm.shape[1]
        for s in rng.integers(0, max(1, T - int(WIN * 1.2)), per_track):
            A.append(view(Fm, int(s), rng)); B.append(view(Fm, int(s), rng))
    ea = model(torch.from_numpy(np.stack(A))[:, None])
    eb = model(torch.from_numpy(np.stack(B))[:, None])
    return float(((ea @ eb.T).argmax(1) == torch.arange(len(A))).float().mean())


def train(lib: m.Library, out_dir: Path = MODEL_DIR, epochs: int = 40, steps: int = 60, batch: int = 128,
          lr: float = 2e-3, tau: float = 0.1, seed: int = 0, patience: int = 8, log=print) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    frames = [lib.frames(i) for i in range(len(lib.names))]
    ok = [i for i, Fm in enumerate(frames) if Fm.shape[1] >= int(WIN * 1.3)]
    split = split_tracks(len(lib.names), seed)
    tr = [i for i in split["train"] if i in set(ok)]
    va = [frames[i] for i in split["val"] if i in set(ok)]
    model = MelodyNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    log(f"Тректер train/val/test: {len(tr)}/{len(va)}/{len(split['test'])} · параметрлер {count_params(model):,}")
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tl = 0.0
        for _ in range(steps):
            ids = rng.choice(tr, size=min(batch, len(tr)), replace=False)   # бір батчта бір трек — бір рет
            A, B = [], []
            for i in ids:
                Fm = frames[i]
                s = int(rng.integers(0, Fm.shape[1] - int(WIN * 1.2)))
                A.append(view(Fm, s, rng)); B.append(view(Fm, s, rng))
            a = model(torch.from_numpy(np.stack(A))[:, None])
            b = model(torch.from_numpy(np.stack(B))[:, None])
            loss = info_nce(a, b, tau)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item()
        acc = pair_accuracy(model, va, np.random.default_rng(1000))     # әр эпохада бірдей валидация жиыны
        hist.append({"epoch": ep, "loss": tl / steps, "val_pair_acc": acc, "sec": time.time() - t0})
        log(f"эпоха {ep:>2}/{epochs}  loss {tl / steps:.3f}  val_pair_acc {acc:.3f}  ({(time.time() - t0) / 60:.1f} мин)")
        if acc > best:
            best, bad, best_state = acc, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"Ерте тоқтату: {ep}-эпоха")
                break
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    meta = {"win": WIN, "emb": EMB, "params": count_params(model), "epochs_run": len(hist), "batch": batch,
            "lr": lr, "tau": tau, "seed": seed, "best_val_pair_acc": best, "train_time_sec": time.time() - t0,
            "history": hist, "library_names": lib.names,
            "split": {k: [lib.names[i] for i in v] for k, v in split.items()}}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Сақталды: {out_dir} · ең жақсы val_pair_acc {best:.3f}")
    return meta


# ───────────────────────── іздеу ─────────────────────────
def load_model(model_dir: Path = MODEL_DIR) -> MelodyNet | None:
    if not (model_dir / "model.pt").exists():
        return None
    net = MelodyNet()
    net.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    return net


@torch.no_grad()
def embed_frames(net: MelodyNet, Fm: np.ndarray, hop: int = HOP_IDX) -> np.ndarray:
    """Трек кадрлары (12, T) → терезелер векторлары (N, EMB)."""
    starts = range(0, max(1, Fm.shape[1] - WIN + 1), hop)
    X = np.stack([view(Fm, s, None, augment=False) for s in starts]).astype(np.float32)
    out = [net(torch.from_numpy(X[i:i + 512])[:, None]).numpy() for i in range(0, len(X), 512)]
    return np.concatenate(out).astype(np.float32)


class MelodyIndex:
    """Кітапхана әндерінің терезе векторлары + CNN бойынша іріктеу."""

    def __init__(self, net: MelodyNet, lib: m.Library, cache: Path | None = CACHE_PATH, log=print):
        self.net, self.n = net, len(lib.names)
        stamp = f"{len(lib.names)}|{lib.ch_frames.shape[1]}|{(MODEL_DIR / 'model.pt').stat().st_mtime if (MODEL_DIR / 'model.pt').exists() else 0}"
        if cache is not None and cache.exists():
            z = np.load(cache, allow_pickle=False)
            if str(z["stamp"]) == stamp:
                self.E, self.off = z["E"].astype(np.float32), z["off"]
                return
        t0 = time.time()
        E = [embed_frames(net, lib.frames(i)) for i in range(self.n)]
        self.off = np.concatenate([[0], np.cumsum([len(e) for e in E])]).astype(np.int64)
        self.E = np.concatenate(E)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, E=self.E.astype(np.float16), off=self.off, stamp=stamp)
        log(f"Әуен векторлары: {len(self.E):,} терезе, {time.time() - t0:.0f} с")

    def scores(self, C: np.ndarray) -> np.ndarray:
        """Әр трекке ұқсастық бағасы. Сұраныс терезелерінің әрқайсысы үшін трек ішіндегі ең жақын
        терезе алынады, тректер бойынша z-баға (жалпы аккордтар барлық әнге ұқсайды), соңында
        ең жақсы 3 терезенің орташасы."""
        q = embed_frames(self.net, C, hop=2)
        S = q @ self.E.T                                           # (M, N_win)
        per = np.maximum.reduceat(S, self.off[:-1], axis=1)        # (M, n_tracks)
        per = (per - per.mean(1, keepdims=True)) / np.maximum(per.std(1, keepdims=True), 1e-6)
        k = min(3, len(per))
        return -np.sort(-per, axis=0)[:k].mean(0)

    def shortlist(self, C: np.ndarray, k: int = SHORTLIST_K, exclude: int | None = None) -> list[int]:
        s = self.scores(C)
        if exclude is not None:
            s[exclude] = -np.inf
        return [int(i) for i in np.argsort(-s)[:k]]


# ───────────────────────── бағалау: classical / cnn / hybrid ─────────────────────────
def _modify(y: np.ndarray, rng) -> tuple[np.ndarray, dict]:
    import librosa
    st = int(rng.choice([-3, -2, -1, 1, 2, 3]))
    rate = float(rng.uniform(0.9, 1.1))
    z = librosa.effects.time_stretch(librosa.effects.pitch_shift(y, sr=m.SR, n_steps=st), rate=rate)
    z = z + rng.normal(0, np.sqrt(np.mean(z ** 2) / 10 ** 2.0), len(z)).astype(np.float32)   # SNR 20 дБ
    return z.astype(np.float32), {"semitones": st, "rate": round(rate, 3)}


def _top(res: list[dict], lib: m.Library) -> dict:
    """melody() нәтижесінің бірінші орны: ән аты және Qmax."""
    return {"pred": lib.names[res[0]["track"]], "qmax": round(float(res[0]["score"]), 1)} if res else {"pred": None, "qmax": 0.0}


def _segment(path: Path, rng, sec: float = 30.0) -> np.ndarray | None:
    try:
        y = m.load(str(path))
    except Exception:
        return None
    n = int(sec * m.SR)
    if len(y) <= n:
        return y
    s = int(rng.integers(0, len(y) - n))
    return y[s:s + n]


def evaluate(lib: m.Library, net: MelodyNet, sonics: Path | None, n_neg: int = 100, seed: int = 0,
             log=print) -> dict:
    meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    test_names = set(meta["split"]["test"])
    name_to_idx = {n: i for i, n in enumerate(lib.names)}
    files = {m.track_name(p): p for p in m.audio_files(["data/library"])}
    rng = np.random.default_rng(seed)
    pos = [(files[n], name_to_idx[n]) for n in sorted(test_names) if n in files and n in name_to_idx]
    # теріс: кітапханада жоқ әндер — SONICS (заманауи, әртүрлі жанр) + GTZAN
    neg = []
    gtz = m.audio_files(["data/gtzan"])
    neg += [gtz[i] for i in rng.choice(len(gtz), n_neg // 2, replace=False)]
    if sonics is not None and (sonics / "fake_songs").exists():
        fs = sorted((sonics / "fake_songs").glob("*_0.mp3"))
        neg += [fs[i] for i in rng.choice(len(fs), n_neg - len(neg), replace=False)]
    index = MelodyIndex(net, lib, log=log)
    hyb_ks = sorted({20, 30, SHORTLIST_K})                # гибрид: CNN іріктейтін тректер саны (дәлдік ↔ жылдамдық)
    methods = ("classical", "cnn", *(f"hybrid@{k}" for k in hyb_ks))
    R = {k: {"pos": [], "neg": [], "time": []} for k in methods}
    R["cnn_rank"] = []
    details = {"pos": [], "neg": []}                     # қате талдауы үшін әр сұраныстың нәтижесі

    def run(y):
        C = m.chroma(y)
        out = {}
        t = time.time(); cl = m.melody(lib, y, top=1); out["classical"] = (cl, time.time() - t)
        t = time.time(); s = index.scores(C); out["cnn"] = (s, time.time() - t)
        for k in hyb_ks:
            t = time.time(); hy = m.melody(lib, y, top=1, candidates=index.shortlist(C, k))
            out[f"hybrid@{k}"] = (hy, time.time() - t)
        return out, s

    log(f"Оң сұраныстар (тест әндерінің өзгертілген көшірмесі): {len(pos)} · теріс (кітапханада жоқ): {len(neg)}")
    for qi, (path, true) in enumerate(pos):
        y = _segment(path, rng)
        if y is None:
            continue
        z, mod = _modify(y, rng)
        out, s = run(z)
        for k in methods[:1] + methods[2:]:
            r = out[k][0][0] if out[k][0] else {"track": -1, "score": 0.0}
            R[k]["pos"].append((r["track"] == true, r["score"])); R[k]["time"].append(out[k][1])
        R["cnn"]["pos"].append((int(np.argmax(s)) == true, float(np.max(s)))); R["cnn"]["time"].append(out["cnn"][1])
        R["cnn_rank"].append(int((s > s[true]).sum()) + 1)
        details["pos"].append({"song": lib.names[true], **mod, "cnn_rank": R["cnn_rank"][-1],
                               **{k: _top(out[k][0], lib) for k in methods if k != "cnn"}})
        if (qi + 1) % 20 == 0:
            log(f"  оң {qi + 1}/{len(pos)}")
    for qi, path in enumerate(neg):
        y = _segment(path, rng)
        if y is None:
            continue
        out, s = run(y)
        for k in methods[:1] + methods[2:]:
            R[k]["neg"].append(out[k][0][0]["score"] if out[k][0] else 0.0); R[k]["time"].append(out[k][1])
        R["cnn"]["neg"].append(float(np.max(s))); R["cnn"]["time"].append(out["cnn"][1])
        details["neg"].append({"file": path.name, "source": "gtzan" if "gtzan" in path.parts else "sonics",
                               **{k: _top(out[k][0], lib) for k in methods if k != "cnn"}})
        if (qi + 1) % 20 == 0:
            log(f"  теріс {qi + 1}/{len(neg)}")

    from sklearn.metrics import roc_auc_score
    thr = m.MELODY_THRESHOLD
    summary = {"library_tracks": len(lib.names), "n_pos": len(R["cnn"]["pos"]), "n_neg": len(R["cnn"]["neg"]),
               "threshold_qmax": thr, "shortlist_k": SHORTLIST_K, "classical_shortlist": m.SHORTLIST}
    for k in methods:
        ok = np.array([o for o, _ in R[k]["pos"]]); ps = np.array([s for _, s in R[k]["pos"]]); ns = np.array(R[k]["neg"])
        res = {"top1": float(ok.mean()), "roc_auc": float(roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(ns))],
                                                                         np.r_[np.where(ok, ps, 0.0), ns])),
               "sec_per_query": float(np.mean(R[k]["time"]))}
        if k == "cnn":
            ranks = np.array(R["cnn_rank"])
            thr_c = float(np.quantile(ns, 0.95))                  # теріс сұраныстардың 5 %-ы ғана өтетін шек
            res.update({**{f"recall_at_{n}": float((ranks <= n).mean()) for n in (5, 10, 20, 30, 50, 100)},
                        "mrr": float((1 / ranks).mean()), "tpr_at_fpr5": float((ok & (ps >= thr_c)).mean())})
        else:
            res.update({"tpr_at_thr": float((ok & (ps >= thr)).mean()), "fpr_at_thr": float((ns >= thr).mean())})
        summary[k] = res
        extra = (" · ".join(f"recall@{n} {res[f'recall_at_{n}']:.1%}" for n in (5, 20, 50)) + f" · MRR {res['mrr']:.3f} · TPR@FPR5% {res['tpr_at_fpr5']:.1%}"
                 if k == "cnn" else f"TPR {res['tpr_at_thr']:.1%} · FPR {res['fpr_at_thr']:.1%} (Qmax ≥ {thr:.0f})")
        log(f"{k:11}: top-1 {res['top1']:.1%} · ROC-AUC {res['roc_auc']:.3f} · {extra} · {res['sec_per_query']:.2f} с/сұраныс")
    summary["hybrid"] = summary[f"hybrid@{SHORTLIST_K}"]          # сайттағы баптау
    (MODEL_DIR / "eval_details.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
    (MODEL_DIR / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Сақталды: {MODEL_DIR / 'eval.json'}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Әуен ұқсастығының нейрондық желісі")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=40); t.add_argument("--steps", type=int, default=60)
    t.add_argument("--batch", type=int, default=128); t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("--sonics", default=None); e.add_argument("--n-neg", type=int, default=100)
    a = ap.parse_args()
    lib = m.Library.load()
    if a.cmd == "train":
        train(lib, epochs=a.epochs, steps=a.steps, batch=a.batch, seed=a.seed)
    else:
        evaluate(lib, load_model(), Path(a.sonics) if a.sonics else None, n_neg=a.n_neg)
