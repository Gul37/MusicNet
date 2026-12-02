"""Covers80: бүкіл тректі сұраныс ету (сайттағыдай) ↔ 30 с үзінді.

plagiarism_eval.py Covers80-де кавердің кездейсоқ 30 с үзіндісін сұрайды: ол түпнұсқаның басқа бөлігіне
(кіріспе, соло) түсуі мүмкін. Сайт жүктелген тректі толық тексереді, сондықтан мұнда сұраныс — кавердің бүкіл
тректі (10 минутқа дейін), теріс сұраныстар да бүкіл трек. VerifierNet сайттағыдай Qmax сәйкестігінің
айналасындағы 30 с терезені көреді. Калибрлеу — plagiarism_eval.py-дың val сұраныстарынан (қайта есептелмейді).

    python -m src.covers_eval --sonics C:/.../archive --covers data/covers80
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import calibration as cal
from . import matching as m
from . import melody_net as mn
from . import plagiarism_eval as pe
from . import verifier as vf

COVERS_INDEX = Path("data/covers80_index.npz")


def covers_library(lib: m.Library, pairs, log=print) -> m.Library:
    """Кітапхана + Covers80 түпнұсқалары (list1); бір рет құрылып, кэшке сақталады."""
    if COVERS_INDEX.exists():
        try:
            lc = m.Library.load(COVERS_INDEX)
            if lc.names[:len(lib.names)] == lib.names and len(lc.names) == len(lib.names) + len(pairs):
                log("Covers80 кітапханасы кэштен жүктелді")
                return lc
        except Exception as e:                    # мыс. компьютер жазу кезінде өшіп, файл бүлінген
            log(f"Кэш бүлінген ({type(e).__name__}), қайта құрылады")
    lc = lib.merged(m.build_from_files([o for o, _ in pairs], log=log))
    tmp = COVERS_INDEX.with_name(COVERS_INDEX.stem + ".tmp.npz")
    lc.save(tmp)
    tmp.replace(COVERS_INDEX)                     # толық жазылған соң ғана орнына қойылады
    return lc


def main():
    ap = argparse.ArgumentParser(description="Covers80: бүкіл трек сұраныс")
    ap.add_argument("--sonics", default=None)
    ap.add_argument("--covers", default="data/covers80")
    ap.add_argument("--verifiers", nargs="+", default=["models_verifier_v1", "models_verifier"])
    ap.add_argument("--n-neg", type=int, default=100)
    ap.add_argument("--max-sec", type=float, default=600.0)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    lib = m.Library.load()
    nets = {Path(d).name: vf.load(Path(d)) for d in a.verifiers}
    # калибрлеу: plagiarism_eval-дың val сұраныстары; логит кілттері сол кездегі папка атауларымен сақталған
    saved = json.loads((pe.RESULTS / "plagiarism_queries.json").read_text(encoding="utf-8"))["val"]
    rename = {"models_verifier_v1": "models_verifier", "models_verifier": "models_verifier_aug"}
    calibs = {cf: {"qmax": cal.fit_platt(*pe.pairs(saved, cf, "qmax")),
                   **{k: cal.fit_platt(*pe.pairs(saved, cf, rename.get(k, k))) for k in nets}} for cf in pe.CONFIGS}

    pairs = pe.covers_pairs(Path(a.covers))
    lc = covers_library(lib, pairs, log)
    idx = mn.MelodyIndex(mn.load_model(), lc, cache=None, log=log)
    orig = {p: len(lib.names) + i for i, (p, _) in enumerate(pairs)}
    split = json.loads((mn.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))["split"]
    _, neg = pe.queries(lib, set(split["test"]), np.random.default_rng(0), Path(a.sonics) if a.sonics else None, a.n_neg)
    t0 = time.time()
    Q = pe.collect(lc, idx, nets, [(c, orig[o]) for o, c in pairs], neg, np.random.default_rng(3), log, "covers-full",
                   modify=False, seg_sec=a.max_sec, window=True)
    rep = pe.evaluate_split(Q, calibs)
    ranks = []
    for q in Q:
        if q["true"] is not None:
            r = [c["track"] for c in q["cands"]]
            ranks.append(r.index(q["true"]) + 1 if q["true"] in r else None)
    found = [r for r in ranks if r is not None]
    rep["qmax_rank"] = {"mrr": float(np.mean([1 / r if r else 0.0 for r in ranks])),
                        **{f"top{k}": float(np.mean([bool(r and r <= k) for r in ranks])) for k in (1, 5, 10)}}
    out = {"query": "full track", "max_sec": a.max_sec, "pairs": len(pairs), "library": len(lc.names),
           "minutes": (time.time() - t0) / 60, "covers_full": rep}
    (pe.RESULTS / "covers_full.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (pe.RESULTS / "covers_full_queries.json").write_text(json.dumps(Q), encoding="utf-8")
    log(f"\n== Covers80, бүкіл трек == іріктеу recall: желі {rep['shortlist_recall']['net']:.1%} · классикалық "
        f"{rep['shortlist_recall']['classic']:.1%} · біріктірілген {rep['shortlist_recall']['union']:.1%}")
    log(f"Qmax рейтингі: top-1 {rep['qmax_rank']['top1']:.1%} · top-5 {rep['qmax_rank']['top5']:.1%} · "
        f"MRR {rep['qmax_rank']['mrr']:.3f}")
    for config in pe.CONFIGS:
        for key, v in rep[config].items():
            log(f"  {config:12} {key:22} top-1 {v['top1']:.1%} · AUC {v['roc_auc']:.3f} · TPR {v['tpr']:.1%} · "
                f"FPR {v['fpr']:.1%}")
    log(f"Сақталды: {pe.RESULTS / 'covers_full.json'} ({out['minutes']:.0f} мин)")


if __name__ == "__main__":
    main()
