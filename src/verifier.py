"""Плагиатты нейрондық тексеру (learned verification): «бұл үзінді осы әннің көшірмесі ме?»

Классикалық шешім — Qmax ≥ 30 қолмен қойылған шегі. Мұнда оның орнына шағын CNN үйретіледі:
кіріс — сұраныс пен кандидат әннің ұқсастық матрицалары (OTI-мен тонға теңестірілген):
  1-арна: S = Qe · Reᵀ (үздіксіз косинус ұқсастық),
  2-арна: B — өзара жақын көршілер матрицасы (Qmax-тың кірісі),
және скаляр белгі ретінде Qmax / 50. Кеңейтілген (dilated) конволюциялар диагональ бойындағы
әуен сәйкестігін іздейді, глобал max/mean пулинг → MLP → көшірме ықтималдығы.

Оқыту: MelodyNet-тің train әндері (models_melody/meta.json split). Сұраныс — әннің кездейсоқ 30 с
хромасы, хрома деңгейінде өзгертілген (тон ±1–3, темп 0,9–1,1, шу, кадр түсіру). Оң жұп — сол әнмен,
теріс жұп — басқа train әнімен (жартысы MelodyNet бойынша ең ұқсас «қиын» әндер, жартысы кездейсоқ).
Validation әндері ерте тоқтатуға қолданылады; test әндері тек melody_net.evaluate-те.

    python -m src.verifier train --epochs 12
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
from . import melody_net as mn

MODEL_DIR = Path("models_verifier")
Q_FRAMES = int(round(30.0 / m.FRAME_SEC))      # 30 с сұраныс ≈ 81 кадр
QMAX_SCALE = 50.0


def pair_input(Cq: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, float]:
    """Сұраныс хромасы (12, Tq), кандидат хромасы (12, Tr) → (2, Tq', Tr') матрица және Qmax.
    Тон жылжуы классикалық әдістегідей: OTI берген 2 нұсқаның Qmax-ы жоғарысы."""
    Qe = m.embed(Cq)
    best = None
    for shift in m.oti(Cq, R):
        Re = m.embed(np.roll(R, shift, axis=0))
        B = m.cross_recurrence(Qe, Re)
        q = float(m.qmax(B)[0])
        if best is None or q > best[0]:
            best = (q, Qe @ Re.T, B)
    q, S, B = best
    return np.stack([S, B.astype(np.float32)]).astype(np.float32), q


class VerifierNet(nn.Module):
    def __init__(self, ch: int = 24):
        super().__init__()
        def block(c_in, c_out, d):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=d, dilation=d), nn.GroupNorm(4, c_out), nn.ReLU())
        self.convs = nn.Sequential(block(2, ch, 1), block(ch, ch, 2), block(ch, ch, 4), block(ch, ch, 8))
        self.head = nn.Sequential(nn.Linear(2 * ch + 1, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:     # x (1, 2, H, W), q (1,)
        h = self.convs(x)
        v = torch.cat([h.amax(dim=(2, 3)), h.mean(dim=(2, 3)), (q / QMAX_SCALE)[:, None]], dim=1)
        return self.head(v)[:, 0]                                         # логит


def augment_query(C: np.ndarray, rng) -> np.ndarray:
    """Ән хромасынан (12, T) өзгертілген 30 с сұраныс (12, Q_FRAMES)."""
    rate = float(rng.uniform(0.9, 1.1))
    need = max(8, int(round(Q_FRAMES * rate)))
    s = int(rng.integers(0, max(1, C.shape[1] - need)))
    seg = C[:, s:s + need]
    t = np.linspace(0, seg.shape[1] - 1, Q_FRAMES)
    i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, seg.shape[1] - 1); w = (t - i0)[None]
    q = seg[:, i0] * (1 - w) + seg[:, i1] * w
    q = np.roll(q, int(rng.choice([-3, -2, -1, 1, 2, 3])), axis=0)
    # аудио деңгейіндегі өзгертулер (шу, тон жылжыту артефактілері) хромаға әртүрлі әсер етеді:
    # әр сұранысқа өз шу деңгейі мен түсірілген кадрлар үлесі беріледі, сонда қиын көшірмелер де кездеседі
    q = np.clip(q + rng.normal(0, rng.uniform(0.02, 0.12), q.shape), 0, None)
    drop = rng.random(Q_FRAMES) < rng.uniform(0.0, 0.1)
    q[:, drop] = 0
    return (q / np.maximum(np.linalg.norm(q, axis=0, keepdims=True), 1e-6)).astype(np.float32)


def hard_negatives(lib: m.Library, idx: list[int], allowed: set[int], k: int = 10) -> dict[int, list[int]]:
    """Әр ән үшін MelodyNet бойынша ең ұқсас k басқа ән (тек allowed ішінен)."""
    index = mn.MelodyIndex(mn.load_model(), lib, log=lambda *_: None)
    out = {}
    for i in idx:
        F_ = lib.frames(i)
        mid = max(0, F_.shape[1] // 2 - Q_FRAMES // 2)
        s = index.scores(F_[:, mid:mid + Q_FRAMES])
        order = [int(j) for j in np.argsort(-s) if int(j) != i and int(j) in allowed]
        out[i] = order[:k]
    return out


# ───────────── дыбыс деңгейіндегі аугментация (хрома деңгейіндегі augment_query-ге қосымша) ─────────────
AUG_CACHE = Path("data/verifier_aug_chroma.npz")


def _degrade_job(args):
    """Бір ән → бұзылған нұсқалардың хромасы. Бұзылулар: шу, MP3/AAC, lowpass, жаңғырық (1–3 кездейсоқ).
    Тон мен темп мұнда өзгертілмейді: оларды augment_query хрома деңгейінде жасайды."""
    path, seed, n_var = args
    import warnings
    warnings.filterwarnings("ignore")
    from . import ai_augment as aug
    try:
        y = m.load(path)
    except Exception as e:
        return path, [], f"{type(e).__name__}"
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_var):
        z = y.copy()
        ops = set(rng.choice(["noise", "codec", "lowpass", "reverb"], size=int(rng.integers(1, 4)), replace=False))
        for op in ("lowpass", "reverb", "noise", "codec"):            # шынайы тәртіп: кодек соңында
            if op not in ops:
                continue
            if op == "lowpass":
                z = aug.lowpass(z, m.SR, float(rng.uniform(2000, 6000)))
            elif op == "reverb":
                z = aug.reverb(z, m.SR, float(rng.uniform(0.3, 1.2)), float(rng.uniform(0.2, 0.5)), int(rng.integers(1e6)))
            elif op == "noise":
                z = aug.noise(z, rng, float(rng.uniform(5, 30)))
            else:
                br = int(rng.choice([32, 48, 64, 96])) * 1000
                z = aug.mp3(z, m.SR, br) if rng.random() < 0.5 else aug.aac(z, m.SR, br)
        out.append(m.chroma(aug.peak_norm(z)).astype(np.float16))
    return path, out, ""


def build_aug_chroma(lib: m.Library, songs: list[int], n_var: int = 2, workers: int = 8, log=print) -> dict[int, list]:
    """Әр ән үшін n_var бұзылған нұсқаның хромасы (кэш: data/verifier_aug_chroma.npz)."""
    if AUG_CACHE.exists():
        z = np.load(AUG_CACHE, allow_pickle=False)
        names = json.loads(str(z["names"]))
        if {lib.names[i] for i in songs} <= set(names) and int(z["n_var"]) == n_var:
            idx = {n: i for i, n in enumerate(lib.names)}
            out = {idx[n]: [z[f"c{k}_{v}"].astype(np.float32) for v in range(n_var)]
                   for k, n in enumerate(names) if n in idx}
            log(f"Бұзылған хромалар кэштен жүктелді ({len(out)} ән)")
            return out
    from concurrent.futures import ProcessPoolExecutor
    files = {m.track_name(p): str(p) for p in m.audio_files(["data/library"])}
    jobs = [(files[lib.names[i]], 1000 + i, n_var) for i in songs if lib.names[i] in files]
    path_to_i = {files[lib.names[i]]: i for i in songs if lib.names[i] in files}
    out, t0 = {}, time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, (path, chs, err) in enumerate(ex.map(_degrade_job, jobs, chunksize=2), 1):
            if chs:
                out[path_to_i[path]] = [c.astype(np.float32) for c in chs]
            if k % 50 == 0:
                log(f"  бұзылған хрома: {k}/{len(jobs)} ({time.time() - t0:.0f} с)")
    keys = list(out)
    arrays = {f"c{k}_{v}": c.astype(np.float16) for k, i in enumerate(keys) for v, c in enumerate(out[i])}
    np.savez_compressed(AUG_CACHE, names=json.dumps([lib.names[i] for i in keys], ensure_ascii=False),
                        n_var=n_var, **arrays)
    log(f"Бұзылған хромалар дайын: {len(out)} ән, {time.time() - t0:.0f} с")
    return out


def _batch_pairs(lib, songs, hard, rng, neg_per_pos: int = 2, aug_src: dict | None = None, p_aug: float = 0.5):
    pairs = []
    for i in songs:
        C = lib.frames(i)
        if aug_src and aug_src.get(i) and rng.random() < p_aug:        # сұраныс бұзылған нұсқадан
            C = aug_src[i][int(rng.integers(len(aug_src[i])))]
        q = augment_query(C, rng)
        pairs.append((q, i, 1.0))
        for _ in range(neg_per_pos):
            j = int(rng.choice(hard[i])) if rng.random() < 0.5 and hard[i] else int(rng.choice([s for s in songs if s != i]))
            pairs.append((q, j, 0.0))
    return pairs


def _scores(net, lib, pairs):
    net.eval()
    out = []
    with torch.no_grad():
        for q, j, y in pairs:
            X, qm = pair_input(q, lib.frames(j))
            out.append((float(torch.sigmoid(net(torch.from_numpy(X)[None], torch.tensor([qm])))), qm, y))
    return out


def train(lib: m.Library, epochs: int = 12, batch: int = 16, lr: float = 1e-3, seed: int = 0,
          patience: int = 4, log=print, audio_aug: bool = False, out_dir: Path = MODEL_DIR) -> dict:
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    split = json.loads((mn.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))["split"]
    name_to_idx = {n: i for i, n in enumerate(lib.names)}
    tr = [name_to_idx[n] for n in split["train"] if n in name_to_idx and lib.frames(name_to_idx[n]).shape[1] > Q_FRAMES]
    va = [name_to_idx[n] for n in split["val"] if n in name_to_idx and lib.frames(name_to_idx[n]).shape[1] > Q_FRAMES]
    hard = hard_negatives(lib, tr + va, set(tr) | set(va))
    hard_tr = {i: [j for j in hard[i] if j in set(tr)] for i in tr}
    hard_va = {i: [j for j in hard[i] if j in set(va)] or hard[i] for i in va}
    aug_src = build_aug_chroma(lib, tr + va, log=log) if audio_aug else None
    val_pairs = _batch_pairs(lib, va, hard_va, np.random.default_rng(123), aug_src=aug_src) + \
                _batch_pairs(lib, va, hard_va, np.random.default_rng(456), aug_src=aug_src)
    log(f"Әндер: train {len(tr)} · val {len(va)} · val жұптары {len(val_pairs)}")
    # Qmax-тың өзі validation-да (салыстыру үшін)
    vq = [(pair_input(q, lib.frames(j))[1], y) for q, j, y in val_pairs]
    auc_q = roc_auc_score([y for _, y in vq], [s for s, _ in vq])
    log(f"Qmax (baseline) val ROC-AUC {auc_q:.3f}")
    net = VerifierNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    hist, best, best_state, bad, t0 = [], -1.0, None, 0, time.time()
    for ep in range(1, epochs + 1):
        net.train()
        pairs = _batch_pairs(lib, list(rng.permutation(tr)), hard_tr, rng, aug_src=aug_src)
        order = rng.permutation(len(pairs))
        tl, n = 0.0, 0
        for b0 in range(0, len(order), batch):
            opt.zero_grad()
            loss = 0.0
            for k in order[b0:b0 + batch]:
                q, j, y = pairs[k]
                X, qm = pair_input(q, lib.frames(j))
                logit = net(torch.from_numpy(X)[None], torch.tensor([qm], dtype=torch.float32))
                loss = loss + F.binary_cross_entropy_with_logits(logit, torch.tensor([y]))
            loss = loss / len(order[b0:b0 + batch])
            loss.backward(); opt.step()
            tl += float(loss) * len(order[b0:b0 + batch]); n += len(order[b0:b0 + batch])
        sv = _scores(net, lib, val_pairs)
        auc = roc_auc_score([y for *_, y in sv], [p for p, *_ in sv])
        rec = {"epoch": ep, "loss": tl / n, "val_auc": float(auc), "sec": time.time() - t0}
        hist.append(rec)
        log(f"эпоха {ep}/{epochs}  loss {rec['loss']:.3f}  val ROC-AUC {auc:.3f} (Qmax {auc_q:.3f})  ({rec['sec'] / 60:.1f} мин)")
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log("Ерте тоқтату")
                break
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    torch.save(best_state, out_dir / "model.pt")
    meta = {"epochs_run": len(hist), "batch": batch, "lr": lr, "seed": seed, "history": hist,
            "best_val_auc": best, "qmax_val_auc": float(auc_q), "n_train_songs": len(tr), "n_val_songs": len(va),
            "audio_aug": audio_aug,
            "params": sum(p.numel() for p in net.parameters()), "train_time_sec": time.time() - t0}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Сақталды: {out_dir}")
    return meta


def load(model_dir: Path = MODEL_DIR) -> VerifierNet | None:
    if not (model_dir / "model.pt").exists():
        return None
    net = VerifierNet()
    net.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    return net.eval()


@torch.no_grad()
def verify(net: VerifierNet, lib: m.Library, C: np.ndarray, tracks: list[int]) -> list[float]:
    """Сұраныс хромасы C және кандидат тректер → әрқайсысы көшірме болу ықтималдығы."""
    out = []
    for t in tracks:
        X, qm = pair_input(C, lib.frames(t))
        out.append(float(torch.sigmoid(net(torch.from_numpy(X)[None], torch.tensor([qm], dtype=torch.float32)))))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Плагиатты нейрондық тексеру")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=12); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--audio-aug", action="store_true", help="сұраныстардың жартысы шу/кодек/lowpass/жаңғырықпен бұзылады")
    t.add_argument("--out", default=str(MODEL_DIR))
    t.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train(m.Library.load(), epochs=a.epochs, seed=a.seed, audio_aug=a.audio_aug, out_dir=Path(a.out))
