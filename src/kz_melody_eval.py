"""Әуен сызығы (Demucs → YIN) қазақ каверлерінің түпнұсқасын табуға көмектесе ме — бүкіл кітапханаға қарсы.

Әр сұраныс (32 кавер/нұсқа, src.kz_covers_eval) кітапхананың барлық 526 әнімен салыстырылады, әр әннің ортасындағы
120 с (әуен кэші сол бөлікке есептелген; chroma да сол бөліктен алынады — әділ салыстыру үшін):
  chroma  — гармония Qmax (сайттағы классикалық белгі);
  melody  — әуен хромасындағы Qmax (вокал Demucs-пен бөлінген);
  fusion  — екеуінің z-ұпайларының қосындысы (салмақ тексеру деректерінде таңдалмайды, 1:1 — Covers80-дегідей).
Сайттағы жүйенің (VerifierNet) нәтижесі results/kz_covers_eval.json-нан алынып, қатар көрсетіледі.
Сондай-ақ «сайт + әуен»: сайттың 50 кандидатын (results/kz_fusion_queries.json) калибрленген логит пен әуеннің
z-ұпайы бойынша қайта реттеу. Теріс сұраныстар (түпнұсқасы жоқ 26 кавер) — жалған дабылды бағалауға.

    python -m src.kz_melody_eval        → results/kz_melody_eval.json, results/kz_melody_scores.npz
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import matching as m
from . import melody_f0 as mf
from .kz_covers_eval import COVERS, LIBRARY, PAIRS, queries

CROP = 120.0
OUT = Path("results/kz_melody_eval.json")
SCORES = Path("results/kz_melody_scores.npz")
PARTIAL = Path("results/kz_melody_scores.partial.npz")


def _frames_mid(C: np.ndarray, crop: float = CROP) -> np.ndarray:
    return C[:, mf.middle(C.shape[1], 1 / m.FRAME_SEC, crop)]


def _query_chroma(path: Path) -> np.ndarray:
    y = m.load(str(path))
    return m.chroma(y[mf.middle(len(y), m.SR, CROP)])


def _z(row: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = row[mask]
    return (row - v.mean()) / max(v.std(), 1e-6)


def _rank(score: np.ndarray, mask: np.ndarray, true: int) -> int:
    return int((score[mask] > score[true]).sum()) + 1


def _summ(ranks: list[int | None]) -> dict:
    r = [k or 10 ** 6 for k in ranks]
    return {"top1": float(np.mean([k == 1 for k in r])), "top5": float(np.mean([k <= 5 for k in r])),
            "top10": float(np.mean([k <= 10 for k in r])), "mrr": float(np.mean([1 / k for k in r])),
            "median_rank": float(np.median(r))}


def scores(log=print) -> dict:
    """Барлық сұраныс × кітапхана: chroma және әуен Qmax матрицалары (бір рет есептеледі, кэшке сақталады)."""
    lib = m.Library.load()
    files = {p.stem: p for p in m.audio_files([str(LIBRARY)])}
    lib_paths = [files[n] for n in lib.names]
    missing = [p.name for p in lib_paths if not mf.cache_path(p, CROP).exists()]
    if missing:
        raise SystemExit(f"Әуені алынбаған {len(missing)} ән бар (мыс. {missing[0]}) — алдымен extract-lib.")
    pos = [(p, o) for p, o in queries()]
    neg = sorted(p for p in COVERS.glob("*.mp3") if p.stem not in PAIRS)
    Q = [(p, lib.names.index(o)) for p, o in pos] + [(p, None) for p in neg]
    log(f"{len(pos)} оң + {len(neg)} теріс сұраныс × {len(lib.names)} кітапхана әні")
    Cr = [_frames_mid(lib.frames(i)) for i in range(len(lib.names))]
    Mr = [mf.load_melody(p, CROP) for p in lib_paths]
    Sc = np.zeros((len(Q), len(Cr)), np.float32)
    Sm = np.zeros_like(Sc)
    done = 0
    if PARTIAL.exists():                                                # үзілген жерінен жалғастыру
        z = np.load(PARTIAL)
        if z["chroma"].shape == Sc.shape:
            done = int(z["done"])
            Sc[:done], Sm[:done] = z["chroma"][:done], z["melody"][:done]
            log(f"Жалғасуда: {done}/{len(Q)} сұраныс дайын")
    t0 = time.time()
    for i in range(done, len(Q)):
        p = Q[i][0]
        Cq, Mq = _query_chroma(p), mf.load_melody(p, CROP)
        for j in range(len(Cr)):
            Sc[i, j] = mf.chroma_qmax(Cq, Cr[j])
            Sm[i, j] = mf.melody_qmax(*Mq, *Mr[j])
        tmp = PARTIAL.with_name("kz_melody_scores.tmp.npz")
        np.savez_compressed(tmp, chroma=Sc, melody=Sm, done=i + 1)
        tmp.replace(PARTIAL)
        el, k = time.time() - t0, i + 1 - done
        log(f"  {i + 1}/{len(Q)} {p.stem[:40]} · {el / 60:.0f} мин · қалды ≈ {el / k * (len(Q) - i - 1) / 60:.0f} мин")
    self_idx = np.array([lib.names.index(p.stem) if p.parent == LIBRARY else -1 for p, _ in Q])
    true = np.array([-1 if t is None else t for _, t in Q])
    np.savez_compressed(SCORES, chroma=Sc, melody=Sm, true=true, self_idx=self_idx,
                        queries=json.dumps([p.stem for p, _ in Q], ensure_ascii=False))
    PARTIAL.unlink(missing_ok=True)
    return load_scores()


def load_scores() -> dict:
    z = np.load(SCORES)
    return {"chroma": z["chroma"], "melody": z["melody"], "true": z["true"], "self_idx": z["self_idx"],
            "queries": json.loads(str(z["queries"]))}


def site_plus_melody(S: dict) -> list[int | None]:
    """Сайттың 50 кандидатын (калибрленген логит) әуеннің z-ұпайымен бірге қайта реттеу (салмақ 1:1)."""
    from . import verifier as vf
    from .calibration import apply_platt
    site = json.loads((vf.MODEL_DIR / "calibration.json").read_text(encoding="utf-8"))["verifier"]["params"]
    fq = {q["query"]: q for q in json.loads(Path("results/kz_fusion_queries.json").read_text(encoding="utf-8"))}
    ranks = []
    for i, name in enumerate(S["queries"]):
        t = S["true"][i]
        if t < 0:
            continue
        q = fq.get(name)
        if q is None or not q["cands"]:
            ranks.append(None)
            continue
        X = np.array([[c["logit"]["models_verifier"], c.get("qmax_win", c["qmax"]) / vf.QMAX_SCALE] for c in q["cands"]])
        p = apply_platt(site, X)
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))          # калибрленген логит
        mel = np.array([S["melody"][i, c["track"]] for c in q["cands"]])
        fused = (lp - lp.mean()) / max(lp.std(), 1e-6) + (mel - mel.mean()) / max(mel.std(), 1e-6)
        order = [q["cands"][k]["track"] for k in np.argsort(-fused)]
        ranks.append(order.index(t) + 1 if t in order else None)
    return ranks


def thresholds(S: dict, values=(6.0, 7.0, 8.0)) -> list[dict]:
    """Сайттағы шешім ережесі (әуен z ≥ шек): анықтау — түпнұсқа 1-орында әрі z ≥ шек (оң сұраныстар);
    жалған дабыл — түпнұсқасы жоқ кавердің кез келген әні z ≥ шек (теріс сұраныстар) не оң сұраныста бөгде ән z ≥ шек."""
    n_lib = S["melody"].shape[1]
    out = []
    for thr in values:
        det, fa_neg, fa_pos = [], [], []
        for i, t in enumerate(S["true"]):
            mask = np.ones(n_lib, bool)
            if S["self_idx"][i] >= 0:
                mask[S["self_idx"][i]] = False
            z = np.where(mask, _z(S["melody"][i], mask), -np.inf)
            if t >= 0:
                det.append(bool(z.argmax() == t and z[t] >= thr))
                fa_pos.append(bool((np.delete(z, t) >= thr).any()))
            else:
                fa_neg.append(bool(z.max() >= thr))
        out.append({"z": thr, "detection": float(np.mean(det)), "false_alarm_neg": float(np.mean(fa_neg)),
                    "false_alarm_pos": float(np.mean(fa_pos))})
    return out


def evaluate(S: dict) -> dict:
    n_lib = S["chroma"].shape[1]
    out = {"crop_sec": CROP, "library_size": n_lib}
    R = {"chroma": [], "melody": [], "fusion": []}
    neg_max = {"chroma": [], "melody": [], "fusion": []}
    pos_true = {"chroma": [], "melody": [], "fusion": []}
    for i, t in enumerate(S["true"]):
        mask = np.ones(n_lib, bool)
        if S["self_idx"][i] >= 0:
            mask[S["self_idx"][i]] = False                                 # сұраныстың өзі кандидат емес
        zc, zm = _z(S["chroma"][i], mask), _z(S["melody"][i], mask)
        sc = {"chroma": zc, "melody": zm, "fusion": zc + zm}
        for k, v in sc.items():
            if t >= 0:
                R[k].append(_rank(v, mask, t))
                pos_true[k].append(float(v[t]))
            else:
                neg_max[k].append(float(v[mask].max()))
    out["n_pos"], out["n_neg"] = len(R["chroma"]), len(neg_max["chroma"])
    for k in R:
        out[k] = _summ(R[k])
        # бөлу қабілеті: шын түпнұсқаның z-ұпайы теріс сұраныстағы ең үздік бөгде әннің z-ұпайынан жоғары ма
        out[k]["pos_true_z_median"] = float(np.median(pos_true[k]))
        out[k]["neg_best_z_median"] = float(np.median(neg_max[k]))
    out["thresholds"] = thresholds(S)
    out["site_plus_melody"] = _summ(site_plus_melody(S))
    site = json.loads(Path("results/kz_covers_eval.json").read_text(encoding="utf-8"))
    out["site_verifier"] = site["verifier"]
    # жұптасқан тест (бір 32 сұраныс): әуен ↔ сайттағы VerifierNet, top-1 бойынша McNemar дәл тесті
    from scipy.stats import binomtest
    site_rank = {r["query"]: r["rank"] for r in site["rows"]}
    pos_q = [q for q, t in zip(S["queries"], S["true"]) if t >= 0]
    a = [R["melody"][k] == 1 for k in range(len(pos_q))]
    b = [site_rank.get(q) == 1 for q in pos_q]
    wa, wb = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    out["melody_vs_site"] = {"wins": wa, "losses": wb,
                             "mcnemar_p": float(binomtest(wa, wa + wb, 0.5).pvalue) if wa + wb else 1.0}
    out["per_query"] = [{"query": q, "chroma": R["chroma"][k], "melody": R["melody"][k], "fusion": R["fusion"][k]}
                        for k, q in enumerate([q for q, t in zip(S["queries"], S["true"]) if t >= 0])]
    return out


def main(log=print) -> dict:
    S = load_scores() if SCORES.exists() else scores(log)
    out = evaluate(S)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("site_verifier", "chroma", "melody", "fusion", "site_plus_melody"):
        r = out[k]
        log(f"{k:18} top-1 {r['top1']:.1%} · top-5 {r['top5']:.1%} · MRR {r['mrr']:.3f}")
    return out


if __name__ == "__main__":
    main(lambda s: print(s, flush=True))
