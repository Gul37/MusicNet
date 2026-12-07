"""Каверлерді әуен сызығы (F0) арқылы табу: Demucs вокалды бөледі → YIN әуен сызығын алады → «әуен хромасы».

Мәселе: chroma (matching.chroma) барлық аспаптардың гармониясын ұстайды. Кавердің аранжировкасы басқа болса,
гармония да өзгереді, ал плагиаттың мәні — әуен. Сондықтан:
  1) Demucs (htdemucs, Défossez 2021) — тректен вокалды бөледі (CPU-да ≈ 0,5× нақты уақыт);
  2) YIN (de Cheveigné & Kawahara, 2002) — вокалдың негізгі жиілігі (F0), 16 мс қадам; вокал энергиясы
     аз кадрлар «әуен жоқ» деп белгіленеді;
  3) әуен хромасы — әр 0,37 с кадрда (matching.FRAME_SEC) дыбысталған ноталардың 12 класқа бөлінуі
     (октаваға тәуелсіз, жартытон бойынша Гаусс тегістеу). Әуен жоқ кадрлар салыстыруға қатыспайды.
Содан кейін classical Qmax механизмі (OTI → cross-recurrence → Qmax) әуен хромасына қолданылады.

Бағалау — Covers80 стандартты хаттамасы (Ellis, 2007): list2-дегі 80 кавер сұраныс, list1-дегі 80 түпнұсқа
кандидат, бүкіл трек ↔ бүкіл трек. Әдістер: chroma Qmax, әуен Qmax және екеуінің бірігуі.

Әр ән бөлек кэшке сақталады (data/covers80_f0/), сондықтан үзілсе де қайта іске қосқанда жалғасады:
    python -m src.melody_f0 extract --covers data/covers80
    python -m src.melody_f0 evaluate --covers data/covers80
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np

from . import matching as m

CACHE = Path("data/covers80_f0")
F0_SR, F0_HOP = 16000, 256                 # 16 мс
FMIN, FMAX = 80.0, 1000.0
VOICE_DB = 35.0                            # тректегі ең қатты вокалдан 35 дБ-ден тыныш кадр — вокал жоқ
MIN_VOICED = 0.25                          # 0,37 с кадрдың кемінде 25 %-ында вокал болса ғана жарамды


# ───────────────────────── 1–2: вокал және F0 ─────────────────────────
_MODEL = None


def _demucs():
    global _MODEL
    if _MODEL is None:
        from demucs.pretrained import get_model
        _MODEL = get_model("htdemucs")
        _MODEL.eval()
    return _MODEL


def middle(n: int, sr: int, crop: float | None) -> slice:
    """Ұзындығы n үлгі сигналдың ортасындағы crop секунд (crop=None — бүкіл сигнал)."""
    if not crop or n <= crop * sr:
        return slice(0, n)
    a = int((n - crop * sr) / 2)
    return slice(a, a + int(crop * sr))


def vocals(path: str | Path, max_sec: float = m.MAX_SEC, crop: float | None = None) -> np.ndarray:
    """Тректің вокалы (моно, F0_SR); crop берілсе — тек ортасындағы crop секунд."""
    import torch
    from demucs.apply import apply_model
    model = _demucs()
    try:
        y, _ = librosa.load(str(path), sr=model.samplerate, mono=False, duration=max_sec)
    except Exception:    # M4A сияқты libsndfile оқымайтын форматтар — FFmpeg/PyAV арқылы (моно)
        from .features import load_uploaded_audio
        with open(path, "rb") as fh:
            y = load_uploaded_audio(fh, sr=model.samplerate, duration_sec=max_sec)
    y = np.stack([y, y]) if y.ndim == 1 else y[:2]
    y = np.ascontiguousarray(y[:, middle(y.shape[1], model.samplerate, crop)])
    with torch.no_grad():
        out = apply_model(model, torch.from_numpy(y).float()[None], split=True, overlap=0.1, progress=False)
    v = out[0, model.sources.index("vocals")].mean(0).numpy()
    return librosa.resample(v, orig_sr=model.samplerate, target_sr=F0_SR).astype(np.float32)


def f0_track(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """YIN F0 (Гц) және вокал бар/жоқ маскасы, қадам F0_HOP/F0_SR."""
    f0 = librosa.yin(v, fmin=FMIN, fmax=FMAX, sr=F0_SR, frame_length=1024, hop_length=F0_HOP)
    rms = librosa.feature.rms(y=v, frame_length=1024, hop_length=F0_HOP)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    n = min(len(f0), len(db))
    voiced = (db[:n] > db.max() - VOICE_DB) & (rms[:n] > 1e-3)
    return f0[:n].astype(np.float32), voiced


def cache_path(path: Path, crop: float | None = None) -> Path:
    d = CACHE if not crop else CACHE.with_name(f"{CACHE.name}_{int(crop)}")
    return d / f"{path.parent.name}__{path.stem}.npz"


def _from_full(path: Path, crop: float) -> dict | None:
    """Бүкіл трек бұрын өңделген болса, оның ортасын қиып алады (Demucs қайта іске қосылмайды)."""
    full = cache_path(path)
    if not full.exists():
        return None
    z = np.load(full)
    s = middle(int(round(float(z["dur"]) * F0_SR)), F0_SR, crop)
    a, b = s.start // F0_HOP, s.stop // F0_HOP                       # үлгі → F0 кадры
    return {"f0": z["f0"][a:b], "voiced": z["voiced"][a:b], "dur": (s.stop - s.start) / F0_SR}


def extract(paths: list[Path], log=print, crop: float | None = None) -> None:
    cache_path(paths[0], crop).parent.mkdir(parents=True, exist_ok=True)
    todo = [p for p in paths if not cache_path(p, crop).exists()]
    log(f"F0: барлығы {len(paths)} ән, дайын {len(paths) - len(todo)}, қалды {len(todo)}"
        f"{f' (әр әннің ортасындағы {crop:.0f} с)' if crop else ''}")
    t0, done_sec = time.time(), 0.0
    for k, p in enumerate(todo, 1):
        r = _from_full(p, crop) if crop else None
        if r is None:
            try:
                v = vocals(p, crop=crop)
            except Exception as e:                                   # бір бұзық файл бүкіл жұмысты тоқтатпасын
                log(f"  ! {p.name}: оқылмады ({type(e).__name__}) — өткізілді")
                continue
            f0, voiced = f0_track(v)
            r = {"f0": f0, "voiced": voiced, "dur": len(v) / F0_SR}
        f0, voiced = r["f0"], r["voiced"]
        tmp = cache_path(p, crop).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, f0=f0, voiced=voiced, hop_sec=F0_HOP / F0_SR, dur=r["dur"])
        tmp.replace(cache_path(p, crop))                             # толық жазылған соң ғана
        done_sec += r["dur"]
        el = time.time() - t0
        log(f"  {k}/{len(todo)} · {p.parent.name} · вокал {voiced.mean():.0%} · {el / 60:.0f} мин өтті"
            f"{_eta(el, k, len(todo))} · {done_sec / el:.2f}× нақты уақыт")


def _eta(el: float, k: int, n: int) -> str:
    return f" · қалды ≈ {el / k * (n - k) / 60:.0f} мин"


# ───────────────────────── 3: әуен хромасы ─────────────────────────
def melody_chroma(f0: np.ndarray, voiced: np.ndarray, hop_sec: float) -> tuple[np.ndarray, np.ndarray]:
    """F0 → (12, T) әуен хромасы matching.FRAME_SEC кадрларымен және жарамды кадрлар маскасы."""
    t = np.arange(len(f0)) * hop_sec
    T = int(np.ceil(t[-1] / m.FRAME_SEC)) + 1 if len(t) else 1
    M = np.zeros((12, T), np.float32)
    frac = np.zeros(T, np.float32)
    k = np.minimum((t / m.FRAME_SEC).astype(int), T - 1)
    pc = np.mod(69 + 12 * np.log2(np.maximum(f0, 1e-3) / 440.0), 12)
    bins = np.arange(12)
    for i in np.nonzero(voiced)[0]:
        d = np.abs(bins - pc[i])
        d = np.minimum(d, 12 - d)                                     # дөңгелек қашықтық (жартытон)
        M[:, k[i]] += np.exp(-0.5 * (d / 0.5) ** 2)
    np.add.at(frac, k, voiced.astype(np.float32))
    cnt = np.bincount(k, minlength=T).astype(np.float32)
    valid = frac / np.maximum(cnt, 1) >= MIN_VOICED
    M /= np.maximum(np.linalg.norm(M, axis=0, keepdims=True), 1e-8)
    M[:, ~valid] = 0
    return M, valid


def load_melody(path: Path, crop: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(cache_path(path, crop))
    return melody_chroma(z["f0"], z["voiced"], float(z["hop_sec"]))


def melody_qmax(Mq, vq, Mr, vr) -> float:
    """Әуен хромасындағы Qmax: OTI → embed → өзара жақын көршілер (жарамсыз кадрлар алынып тасталады) → Qmax."""
    eq = _valid_embed(vq)
    er = _valid_embed(vr)
    if eq.sum() < 8 or er.sum() < 8:
        return 0.0
    Qe = m.embed(Mq)
    best = 0.0
    for shift in m.oti(Mq, Mr):
        Re = m.embed(np.roll(Mr, shift, axis=0))
        Qv, Rv = Qe[eq], Re[er]                                        # тек әуені бар кадрлар
        B = np.zeros((len(Qe), len(Re)), np.uint8)
        B[np.ix_(eq, er)] = m.cross_recurrence(Qv, Rv)
        best = max(best, float(m.qmax(B)[0]))
    return best


def _valid_embed(valid: np.ndarray) -> np.ndarray:
    n = len(valid) - m.EMBED + 1
    if n <= 0:
        return np.zeros(0, bool)
    return np.sum([valid[k:k + n] for k in range(m.EMBED)], axis=0) >= 2


def chroma_qmax(Cq: np.ndarray, Cr: np.ndarray) -> float:
    Qe = m.embed(Cq)
    return max(float(m.qmax(m.cross_recurrence(Qe, m.embed(np.roll(Cr, s, axis=0))))[0]) for s in m.oti(Cq, Cr))


# ───────────────────────── 4: Covers80 бағалау ─────────────────────────
def _rank_metrics(S: np.ndarray) -> dict:
    """S (80 сұраныс × 80 кандидат), дұрыс жауап — диагональ. Top-1, top-10, MRR (= MAP, бір дұрыс жауап)."""
    ranks = np.array([int((S[i] > S[i, i]).sum()) + 1 for i in range(len(S))])
    return {"top1": float((ranks == 1).mean()), "top10": float((ranks <= 10).mean()), "mrr": float((1 / ranks).mean()),
            "mean_rank": float(ranks.mean())}


def _ranks(S: np.ndarray) -> np.ndarray:
    return np.array([int((S[i] > S[i, i]).sum()) + 1 for i in range(len(S))])


def significance(Sc: np.ndarray, Sm: np.ndarray, n_boot: int = 5000) -> dict:
    """Жұптасқан тесттер (бір 80 сұраныс): top-1 — McNemar (дәл биномдық), MRR айырмасы — bootstrap 95 % CI."""
    from scipy.stats import binomtest
    R = {"chroma": _ranks(Sc), "melody": _ranks(Sm), "fusion": _ranks(_z(Sc) + _z(Sm))}
    out = {}
    for a, b in (("melody", "chroma"), ("fusion", "chroma"), ("fusion", "melody")):
        ra, rb = R[a], R[b]
        wa, wb = int(((ra == 1) & (rb != 1)).sum()), int(((rb == 1) & (ra != 1)).sum())
        d = 1 / ra - 1 / rb
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        out[f"{a}_vs_{b}"] = {"wins": wa, "losses": wb,
                              "mcnemar_p": float(binomtest(wa, wa + wb, 0.5).pvalue) if wa + wb else 1.0,
                              "d_mrr": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def _z(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-6)


def _chroma(path: Path, crop: float | None) -> np.ndarray:
    y = m.load(str(path))
    return m.chroma(y[middle(len(y), m.SR, crop)])                  # әуенмен бірдей кесінді


def evaluate(pairs, log=print, crop: float | None = None) -> dict:
    t0 = time.time()
    orig, cov = [o for o, _ in pairs], [c for _, c in pairs]
    log("Chroma есептелуде…")
    Co = [_chroma(p, crop) for p in orig]
    Cc = [_chroma(p, crop) for p in cov]
    Mo = [load_melody(p, crop) for p in orig]
    Mc = [load_melody(p, crop) for p in cov]
    n = len(pairs)
    Sc, Sm = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Sc[i, j] = chroma_qmax(Cc[i], Co[j])
            Sm[i, j] = melody_qmax(*Mc[i], *Mo[j])
        if (i + 1) % 10 == 0:
            log(f"  {i + 1}/{n} сұраныс ({time.time() - t0:.0f} с)")
    res = {"chroma_qmax": _rank_metrics(Sc), "melody_qmax": _rank_metrics(Sm),
           "fusion_z": _rank_metrics(_z(Sc) + _z(Sm))}
    best_w = max(np.linspace(0, 1, 11), key=lambda w: _rank_metrics(w * _z(Sc) + (1 - w) * _z(Sm))["mrr"])
    res["fusion_best_weight_on_test"] = {"w_chroma": float(best_w), **_rank_metrics(best_w * _z(Sc) + (1 - best_w) * _z(Sm))}
    res["significance"] = significance(Sc, Sm)
    res["voiced_share"] = float(np.mean([v.mean() for _, v in Mo + Mc]))
    res["n"] = n
    res["crop_sec"] = crop
    res["minutes"] = (time.time() - t0) / 60
    np.savez_compressed(Path("results") / f"covers80_scores{_suffix(crop)}.npz", chroma=Sc, melody=Sm)
    return res


def _suffix(crop: float | None) -> str:
    return f"_{int(crop)}s" if crop else ""


def main():
    from .plagiarism_eval import covers_pairs
    ap = argparse.ArgumentParser(description="Каверлерді әуен сызығы арқылы табу (Demucs + YIN)")
    ap.add_argument("cmd", choices=["extract", "evaluate", "extract-lib"])
    ap.add_argument("--dirs", nargs="+", default=["data/kz_covers", "data/library"],
                    help="extract-lib: қай қалталардағы әндерден әуен алынады (кезекпен)")
    ap.add_argument("--covers", default="data/covers80")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--crop", type=float, default=None, help="тек әр әннің ортасындағы осынша секунд (жылдам нұсқа)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    log = lambda s: print(s, flush=True)
    if a.cmd == "extract-lib":
        # Қазақ каверлері және кітапхана: алдымен кавер жұптарына қатысатын әндер (ертең жартылай болса да
        # бағалауға жетеді), содан кейін кітапхананың қалғаны. Әр ән бөлек сақталады — тоқтаса, жалғасады.
        from .kz_covers_eval import LIBRARY_PAIRS, PAIRS
        files = m.audio_files(a.dirs)
        first = set(PAIRS) | set(PAIRS.values()) | {x for pr in LIBRARY_PAIRS for x in pr}
        order = {Path(d).resolve(): i for i, d in enumerate(a.dirs)}
        files = sorted(files, key=lambda p: (p.stem not in first, order.get(p.parent.resolve(), 9), p.name))
        extract(files, log, a.crop)
        log("Дайын.")
        return
    pairs = covers_pairs(Path(a.covers))
    if a.cmd == "extract":
        extract([p for pair in pairs for p in pair], log, a.crop)
        log("Дайын.")
    else:
        res = evaluate(pairs, log, a.crop)
        Path("results").mkdir(exist_ok=True)
        out = Path("results") / f"covers80_melody{_suffix(a.crop)}.json"
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        for k in ("chroma_qmax", "melody_qmax", "fusion_z", "fusion_best_weight_on_test"):
            r = res[k]
            log(f"{k:28} top-1 {r['top1']:.1%} · top-10 {r['top10']:.1%} · MRR {r['mrr']:.3f}")
        log(f"Вокал бар кадрлар: {res['voiced_share']:.0%} · сақталды: {out}")


if __name__ == "__main__":
    main()
