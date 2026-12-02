"""ЖИ детекторын дыбыс бұзылуына төзімді етіп оқыту (толқын деңгейіндегі аугментация).

Мәселе (models_ai_noaug/robustness.json): бұрынғы SpecCNN таза дыбыста ≈ 100 % береді, бірақ ақ шу (SNR 20 дБ),
MP3 64 кбит/с не 4 кГц lowpass қосылса, дәлдігі 50 %-ға түседі: барлық ЖИ әндерін «нақты» деп атайды.
Яғни модель музыканы емес, генератордың жоғары жиіліктегі нәзік артефактілерін үйренген, ал олар
кез келген қайта кодтауда жоғалады.

Шешім: оқыту кезінде әр train трегінің бұзылған нұсқалары қосылады. Әр нұсқада кездейсоқ 1–3 бұзылу:
  шу       — ақ шу, SNR 10…40 дБ;
  mp3      — 32…128 кбит/с қайта кодтау;
  lowpass  — 3…7,5 кГц-тен жоғары жиіліктерді кесу;
  pitch    — тон −2,5…+2,5 жартылай тон;
  speed    — жылдамдық 0,88…1,12 (тон да өзгереді).
Бұзылған нұсқалардың спектрограммалары бір рет есептеліп, кэшке сақталады (.aug_cache_*.npz).
Әр эпохада сегменттердің жартысы таза, жартысы бұзылған нұсқалардан алынады. Эпохадағы сегмент саны
бұрынғы оқытудағыдай, сондықтан салыстыру әділ: архитектура, эпоха саны және есептеу көлемі бірдей,
айырмасы тек деректерде.

Тест үшін маңызды: тест тректері ешқашан аугментацияға кірмейді. ai_robust.py оларды өз бұзылуларымен
тексереді, оның ішінде оқытуда мүлде болмаған екі бұзылу бар: AAC кодек пен жаңғырық (reverb).

    python -m src.ai_augment --out models_ai_aug --epochs 2
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import butter, fftconvolve, sosfiltfilt
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from .dataset import MAX_SEGMENTS, SpecDataset, build_cache, scan_folder, split_by_track
from .features import CLIP_LEN, SpecConfig, log_mel
from .model import build_model, count_params
from .train import evaluate

AUG_VERSION = 1      # бұзылу тізбегі өзгерсе, кэш қайта есептелуі үшін


# ───────────────────────── бұзылулар (ai_robust.py да осыларды қолданады) ─────────────────────────
def noise(y, rng, snr_db=20.0):
    return (y + rng.normal(0, np.sqrt(np.mean(y ** 2) / 10 ** (snr_db / 10)), len(y))).astype(np.float32)


def lowpass(y, sr, hz=4000.0):
    return sosfiltfilt(butter(8, hz, fs=sr, output="sos"), y).astype(np.float32)


def _codec(y, sr, fmt, codec, bitrate, rate=None):
    """Толқынды кодекпен кодтап, қайта оқиды (mp3 / aac). rate — кодектің жиілігі (opus т.б. үшін)."""
    rate = rate or sr
    buf = io.BytesIO()
    with av.open(buf, "w", format=fmt) as out:
        st = out.add_stream(codec, rate=rate, layout="mono")
        st.bit_rate = bitrate
        x = np.clip(y, -1, 1)
        if rate != sr:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=rate)
        fs = st.codec_context.frame_size or len(x)       # aac 1024 үлгілік кадрлар сұрайды
        for s in range(0, len(x), fs):
            frame = av.AudioFrame.from_ndarray(x[None, s:s + fs].astype(np.float32), format="flt", layout="mono")
            frame.sample_rate = rate
            for p in st.encode(frame):
                out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    buf.seek(0)
    with av.open(buf) as f:
        res = av.AudioResampler(format="flt", layout="mono", rate=sr)
        parts = [r.to_ndarray().reshape(-1) for fr in f.decode(audio=0) for r in res.resample(fr)]
    return np.concatenate(parts).astype(np.float32)


def mp3(y, sr, bitrate=64_000):
    return _codec(y, sr, "mp3", "libmp3lame", bitrate)


def aac(y, sr, bitrate=96_000):
    return _codec(y, sr, "adts", "aac", bitrate)


def pitch(y, sr, steps=2.0):
    import librosa
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=steps).astype(np.float32)


def speed(y, sr, rate=1.1):
    import librosa
    return librosa.resample(y, orig_sr=sr, target_sr=int(sr / rate)).astype(np.float32)


def reverb(y, sr, rt60=0.6, wet=0.35, seed=0):
    """Синтетикалық бөлме жаңғырығы: экспоненциал сөнетін шу импульсі (RT60 секунд)."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)          # −60 дБ RT60-та
    ir = ir / np.sqrt(np.sum(ir ** 2))
    w = fftconvolve(y, ir)[:len(y)]
    return ((1 - wet) * y + wet * w / max(np.abs(w).max(), 1e-9) * np.abs(y).max()).astype(np.float32)


def peak_norm(y):
    return (y / max(float(np.max(np.abs(y))), 1e-9)).astype(np.float32)


def random_chain(y, sr, rng) -> tuple[np.ndarray, str]:
    """Кездейсоқ 1–3 бұзылу. Тәртібі шынайы: алдымен тон/жылдамдық, соңында кодек."""
    ops = list(rng.choice(["noise", "mp3", "lowpass", "pitch", "speed"], size=int(rng.integers(1, 4)), replace=False))
    order = ["pitch", "speed", "lowpass", "noise", "mp3"]
    desc = []
    for op in sorted(ops, key=order.index):
        if op == "pitch":
            st = float(rng.uniform(0.5, 2.5)) * float(rng.choice([-1, 1]))
            y = pitch(y, sr, st); desc.append(f"pitch{st:+.1f}")
        elif op == "speed":
            r = float(rng.uniform(0.88, 1.12))
            y = speed(y, sr, r); desc.append(f"speed{r:.2f}")
        elif op == "lowpass":
            hz = float(rng.uniform(3000, 7500))
            y = lowpass(y, sr, hz); desc.append(f"lp{hz / 1000:.1f}k")
        elif op == "noise":
            snr = float(rng.uniform(10, 40))
            y = noise(y, rng, snr); desc.append(f"snr{snr:.0f}")
        else:
            br = int(rng.choice([32, 48, 64, 96, 128]))
            y = mp3(y, sr, br * 1000); desc.append(f"mp3_{br}k")
    return peak_norm(y), "+".join(desc)


def segments(y: np.ndarray, cfg: SpecConfig) -> np.ndarray:
    """dataset._segments-тегідей: 3 с сегменттер, ең көбі 10, float16 log-mel."""
    segs = []
    for s in range(0, len(y), CLIP_LEN):
        piece = y[s:s + CLIP_LEN]
        if len(piece) < CLIP_LEN // 2 and segs:
            break
        if len(piece) < CLIP_LEN:
            piece = np.pad(piece, (0, CLIP_LEN - len(piece)))
        segs.append(log_mel(piece.astype(np.float32), cfg).astype(np.float16))
        if len(segs) >= MAX_SEGMENTS:
            break
    return np.stack(segs)


def _job(args):
    path, file_i, n_var, seed, cfg_dict = args
    import warnings
    warnings.filterwarnings("ignore")
    cfg = SpecConfig(**cfg_dict)
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        rng = np.random.default_rng([seed, file_i])
        out = []
        for _ in range(n_var):
            z, desc = random_chain(y, sr, rng)
            out.append((segments(z, cfg), desc))
        return file_i, out, None
    except Exception as e:
        return file_i, [], f"{type(e).__name__}: {e}"


def build_aug_cache(items, files: list[int], n_var: int, cfg: SpecConfig, data_dir, seed=0, workers=8, log=print):
    key = hashlib.md5(json.dumps([AUG_VERSION, cfg.to_dict(), n_var, seed, [items[i][0] for i in files]],
                                 sort_keys=True).encode()).hexdigest()[:10]
    cache = Path(data_dir) / f".aug_cache_{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        log(f"Бұзылған нұсқалар кэштен жүктелді ({len(z['file_idx'])} сегмент)")
        return z["specs"], z["file_idx"], json.loads(str(z["desc"]))
    specs, fidx, desc, t0 = [], [], {}, time.time()
    jobs = [(items[i][0], i, n_var, seed, cfg.to_dict()) for i in files]
    with ProcessPoolExecutor(workers) as ex:
        for k, (i, out, err) in enumerate(ex.map(_job, jobs, chunksize=4), 1):
            if err:
                log(f"  өткізілді: {Path(items[i][0]).name} ({err})")
            for arr, d in out:
                specs.append(arr); fidx += [i] * len(arr)
            desc[str(i)] = [d for _, d in out]
            if k % 200 == 0:
                log(f"  {k}/{len(jobs)} трек бұзылды ({time.time() - t0:.0f} с)")
    specs = np.concatenate(specs)
    fidx = np.array(fidx, dtype=np.int32)
    np.savez(cache, specs=specs, file_idx=fidx, desc=json.dumps(desc))
    log(f"Дайын: {len(fidx)} бұзылған сегмент ({time.time() - t0:.0f} с)")
    return specs, fidx, desc


# ───────────────────────── оқыту ─────────────────────────
def train(data_dir="data/ai_detect", out_dir="models_ai_aug", epochs=2, lr=2e-3, batch=32, n_var=2,
          seed=0, workers=8, arch="speccnn", widths=(32, 64, 128, 128), log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SpecConfig()
    classes, items = scan_folder(data_dir)
    specs, file_idx, bad = build_cache(items, cfg, data_dir, workers=workers, log=log)
    split = split_by_track(items, seed=seed)
    p2i = {p: i for i, (p, _) in enumerate(items)}
    labels = {i: c for i, (_, c) in enumerate(items)}
    sets = {k: {p2i[p] for p, _ in v} for k, v in split.items()}
    aug_files = sorted(sets["train"] | sets["val"])                  # тест тректері мұнда жоқ
    a_specs, a_idx, a_desc = build_aug_cache(items, aug_files, n_var, cfg, data_dir, seed, workers, log)

    tr_clean = SpecDataset(specs, file_idx, labels, sets["train"], train=True, augment=True, seed=seed)
    tr_aug = SpecDataset(a_specs, a_idx, labels, sets["train"], train=True, augment=True, seed=seed + 1)
    va_clean = SpecDataset(specs, file_idx, labels, sets["val"])
    va_aug = SpecDataset(a_specs, a_idx, labels, sets["val"])
    ds_tr = ConcatDataset([tr_clean, tr_aug])
    # жартысы таза, жартысы бұзылған; эпохадағы сегмент саны бұрынғы оқытудағыдай
    weights = np.r_[np.full(len(tr_clean), 0.5 / len(tr_clean)), np.full(len(tr_aug), 0.5 / len(tr_aug))]
    n_epoch = len(tr_clean)
    sampler = WeightedRandomSampler(torch.tensor(weights), num_samples=n_epoch, replacement=False,
                                    generator=torch.Generator().manual_seed(seed))
    dl = DataLoader(ds_tr, batch_size=batch, sampler=sampler, drop_last=True)
    log(f"Кластар: {classes} · train таза {len(tr_clean)} + бұзылған {len(tr_aug)} сегмент · "
        f"эпохада {n_epoch} · val таза {len(va_clean)} / бұзылған {len(va_aug)}")

    model = build_model(arch, len(classes), widths=widths)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    total = max(1, epochs * len(dl))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)                 # кластар тең (ai_data теңестіреді)

    best, best_state, hist, t1 = -1.0, None, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for b, (x, y) in enumerate(dl, 1):
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
            if b % 50 == 0:
                log(f"  эпоха {ep}: {b}/{len(dl)} батч · loss {tl / tn:.3f} · acc {tc / tn:.3f} "
                    f"({(time.time() - t1) / 60:.1f} мин)")
        ev_c, ev_a = evaluate(model, va_clean, classes), evaluate(model, va_aug, classes)
        score = 0.5 * (ev_c["segment"]["macro_f1"] + ev_a["segment"]["macro_f1"])
        rec = {"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn,
               "val_loss": ev_c["loss"], "val_acc": ev_c["segment"]["accuracy"], "val_f1": ev_c["segment"]["macro_f1"],
               "val_track_acc": ev_c["track"]["accuracy"],
               "val_aug_loss": ev_a["loss"], "val_aug_acc": ev_a["segment"]["accuracy"],
               "val_aug_f1": ev_a["segment"]["macro_f1"], "score": score, "sec": time.time() - t1}
        hist.append(rec)
        log(f"эпоха {ep}/{epochs}  loss {rec['train_loss']:.3f}  val таза acc {rec['val_acc']:.3f}  "
            f"val бұзылған acc {rec['val_aug_acc']:.3f}  ({rec['sec'] / 60:.1f} мин)")
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ds_te = SpecDataset(specs, file_idx, labels, sets["test"])
    val, val_aug, test = evaluate(model, va_clean, classes), evaluate(model, va_aug, classes), evaluate(model, ds_te, classes)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    meta = {"arch": arch, "classes": classes, "cfg": cfg.to_dict(), "widths": list(widths), "params": count_params(model),
            "data_dir": str(data_dir), "n_files": len(items), "bad_files": bad,
            "tracks": {k: len(v) for k, v in sets.items()},
            "n_train": n_epoch, "n_train_aug_pool": len(tr_aug), "n_val": len(va_clean), "n_test": len(ds_te),
            "epochs": epochs, "epochs_run": len(hist), "lr": lr, "batch": batch, "augment": True,
            "wave_augment": {"variants_per_track": n_var, "version": AUG_VERSION, "mix": "50 % таза / 50 % бұзылған",
                             "ops": "шу SNR 10–40 дБ, mp3 32–128 кбит/с, lowpass 3–7,5 кГц, тон ±0,5–2,5, жылдамдық 0,88–1,12"},
            "train_time_sec": time.time() - t1, "history": hist, "val": val, "val_aug": val_aug, "test": test,
            "val_acc": val["segment"]["accuracy"], "val_loss": val["loss"], "confusion": test["track"]["confusion"],
            "test_files": [p for p, _ in split["test"]]}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    run = Path("models_runs") / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(data_dir).name}_{arch}_waveaug"
    run.mkdir(parents=True, exist_ok=True)
    (run / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"TEST (таза): трек acc {test['track']['accuracy']:.3f} · сақталды: {out}")
    return meta


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторын толқындық аугментациямен оқыту")
    ap.add_argument("--data", default="data/ai_detect")
    ap.add_argument("--out", default="models_ai_aug")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--variants", type=int, default=2, help="әр тректің бұзылған нұсқалары")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0, help="torch ағындары (0 — әдепкі)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    train(a.data, a.out, a.epochs, a.lr, n_var=a.variants, seed=a.seed, workers=a.workers,
          log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
