"""Qmax пен VerifierNet бағаларын біріктіру салмақтарын нақты қазақ каверлерінде тексеру (k-fold).

Сайттағы ықтималдық — логистикалық біріктіру: p = σ(w1·VerifierNet логиті + w2·Qmax_терезе/50 + b). Салмақтар
жасанды бұрмаланған көшірмелерде (validation) табылған. Нақты каверде аранжировка, әнші, темп өзгереді, сондықтан
бұл салмақтар қазақ каверлеріне сай келмеуі мүмкін (мыс. «Ризамын»: бүкіл тректің Qmax-ы түпнұсқаны 1-орынға
қояды, ал VerifierNet 39-орынға түсіреді). Мұнда үшінші белгі — бүкіл тректің Qmax-ы — қосылып, салмақтар:
  1) collect  — әр сұраныстың 50 кандидатына (логит, Qmax_терезе, Qmax_бүкіл) жиналады: 32 оң сұраныс
               (src.kz_covers_eval.PAIRS) + теріс сұраныстар (түпнұсқасы кітапханада жоқ қазақ каверлері);
  2) cv       — әнге қарай топталған k-fold: салмақтар жасанды validation жұптары + оқыту бөлігіндегі қазақ
               сұраныстарында табылып, тек тексеру бөлігінде бағаланады; Covers80 мен жасанды test-те де тексеріледі.

    python -m src.kz_fusion collect     → results/kz_fusion_queries.json
    python -m src.kz_fusion cv          → results/kz_fusion.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import calibration as cal
from . import matching as m
from . import melody_net, plagiarism, verifier as vf
from .kz_covers_eval import COVERS, PAIRS, queries

RESULTS = Path("results")
QFILE = RESULTS / "kz_fusion_queries.json"
OUT = RESULTS / "kz_fusion.json"
KEY = "models_verifier"


def negatives() -> list[Path]:
    """Түпнұсқасы кітапханада жоқ қазақ каверлері — теріс сұраныстар (жалған дабылды өлшеу үшін)."""
    return sorted(p for p in COVERS.glob("*.mp3") if p.stem not in PAIRS)


def collect(log=print) -> None:
    lib = m.Library.load()
    idx = melody_net.MelodyIndex(melody_net.load_model(), lib, log=log)
    net = vf.load()
    Q = json.loads(QFILE.read_text(encoding="utf-8")) if QFILE.exists() else []
    done = {q["query"] for q in Q}
    todo = [(p, o) for p, o in queries()] + [(p, None) for p in negatives()]
    t0 = time.time()
    for i, (path, orig) in enumerate(todo, 1):
        if path.stem in done:
            continue
        y = m.load(str(path))
        res = m.check(lib, y, net_index=idx, n_similar=plagiarism.N_VERIFY)
        true = lib.names.index(orig) if orig else None
        C = m.chroma(y)
        cands = []
        for s in sorted(res["similar"], key=lambda r: -r["score"]):
            center = int(round((s["query_sec"] + s["span_sec"] / 2) / m.FRAME_SEC))
            Cw, _ = plagiarism._window(C, center)
            logit, qw = plagiarism.features(net, lib, Cw, s["track"])
            cands.append({"track": s["track"], "qmax": s["score"], "qmax_win": qw, "logit": {KEY: logit},
                          "label": int(s["track"] == true), "in_net": True, "in_cl": True})
        Q.append({"query": path.stem, "song": orig or path.stem, "true": true,
                  "true_in_union": any(c["label"] for c in cands), "true_in_net": None, "true_in_cl": None,
                  "cands": cands})
        tmp = QFILE.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(Q, ensure_ascii=False), encoding="utf-8")
        tmp.replace(QFILE)
        log(f"  {i}/{len(todo)} {path.stem[:40]} · {time.time() - t0:.0f} с")


# ───────────────────────── біріктіру және бағалау ─────────────────────────
def feats(c: dict, kind: str) -> list[float]:
    qw = c.get("qmax_win", c["qmax"]) / vf.QMAX_SCALE
    if kind == "site":                                        # сайттағыдай: [логит, Qmax_терезе]
        return [c["logit"][KEY], qw]
    return [c["logit"][KEY], qw, c["qmax"] / vf.QMAX_SCALE]   # + бүкіл тректің Qmax-ы


def fit(Qs: list[list[dict]], kind: str) -> dict:
    X, y = [], []
    for Q in Qs:
        for q in Q:
            for c in q["cands"][:plagiarism.N_VERIFY]:
                X.append(feats(c, kind)); y.append(c["label"])
    return cal.fit_platt(np.array(X), np.array(y))


def metrics(Q: list[dict], params: dict, kind: str) -> dict:
    """top-1, MRR, анықтау (шын түпнұсқа 1-орында және p ≥ 0,5), жалған дабыл (теріс сұраныста p ≥ 0,5)."""
    pos, neg = [q for q in Q if q["true"] is not None], [q for q in Q if q["true"] is None]
    ranks, det, fa = [], [], []
    for q in Q:
        cs = q["cands"][:plagiarism.N_VERIFY]
        if not cs:
            (ranks.append(None), det.append(False)) if q["true"] is not None else fa.append(False)
            continue
        p = cal.apply_platt(params, np.array([feats(c, kind) for c in cs]))
        order = np.argsort(-p)
        if q["true"] is None:
            fa.append(bool(p.max() >= plagiarism.DECISION))
            continue
        lab = np.array([c["label"] for c in cs])[order]
        r = int(np.argmax(lab)) + 1 if lab.any() else None
        ranks.append(r)
        det.append(bool(r == 1 and p[order[0]] >= plagiarism.DECISION))
    out = {"n_pos": len(pos), "n_neg": len(neg),
           "top1": float(np.mean([r == 1 for r in ranks])) if ranks else None,
           "top5": float(np.mean([bool(r and r <= 5) for r in ranks])) if ranks else None,
           "mrr": float(np.mean([1 / r if r else 0.0 for r in ranks])) if ranks else None,
           "detected": float(np.mean(det)) if det else None}
    if fa:
        out["false_alarm"] = float(np.mean(fa))
    return out


def _rename(Q: list[dict]) -> None:
    """plagiarism_queries.json-дағы ескі атау: models_verifier_aug = қазіргі models_verifier. VerifierNet тек Qmax
    бойынша алғашқы 50 кандидатты тексерген — логиті жоқ кандидаттар алынады (сайттағыдай)."""
    for q in Q:
        q["cands"] = [dict(c, logit={KEY: c["logit"]["models_verifier_aug"]}) for c in q["cands"]
                      if "models_verifier_aug" in c["logit"]]


def _external(name: str) -> list[dict]:
    """Covers80 (бүкіл трек) және жасанды test сұраныстары — басқа жинақтарда нашарламағанын тексеру үшін."""
    if name == "covers80":
        Q = json.loads((RESULTS / "covers_full_queries.json").read_text(encoding="utf-8"))
    else:
        Q = json.loads((RESULTS / "plagiarism_queries.json").read_text(encoding="utf-8"))["test"]
        _rename(Q)
    return [q for q in Q if q["cands"] or q["true"] is None]


def cv(k: int = 4, seed: int = 0, log=print) -> dict:
    Q = json.loads(QFILE.read_text(encoding="utf-8"))
    val = json.loads((RESULTS / "plagiarism_queries.json").read_text(encoding="utf-8"))["val"]
    _rename(val)
    site = json.loads((vf.MODEL_DIR / "calibration.json").read_text(encoding="utf-8"))["verifier"]["params"]
    # әнге қарай топтау: бір әннің барлық нұсқасы (мыс. «Көршінің қызы» екі кавері) бір бөлікке түседі
    songs = sorted({q["song"] for q in Q})
    rng = np.random.default_rng(seed)
    fold = {s: i % k for i, s in enumerate(rng.permutation(songs))}
    pred = {"site": [], "refit_site": [], "refit_full": []}
    for f in range(k):
        tr = [q for q in Q if fold[q["song"]] != f]
        te = [q for q in Q if fold[q["song"]] == f]
        models = {"site": (site, "site"), "refit_site": (fit([val, tr], "site"), "site"),
                  "refit_full": (fit([val, tr], "full"), "full")}
        for name, (params, kind) in models.items():
            pred[name].append((te, params, kind))
    out = {"folds": k, "n_queries": len(Q), "cv": {}}
    for name, parts in pred.items():
        # бөліктердің нәтижесін сұраныс саны бойынша салмақтап біріктіру
        rows = [(metrics(te, p, kd), te) for te, p, kd in parts]
        agg = {}
        for key in ("top1", "top5", "mrr", "detected", "false_alarm"):
            num = den = 0.0
            for r, te in rows:
                n = r["n_neg"] if key == "false_alarm" else r["n_pos"]
                if r.get(key) is not None and n:
                    num += r[key] * n; den += n
            agg[key] = num / den if den else None
        out["cv"][name] = agg
    final = {"site": (site, "site"), "refit_full": (fit([val, Q], "full"), "full"),
             "refit_site": (fit([val, Q], "site"), "site")}
    out["external"] = {ds: {name: metrics(_external(ds), p, kd) for name, (p, kd) in final.items()}
                       for ds in ("covers80", "synthetic")}
    out["final_params"] = {name: p for name, (p, _) in final.items()}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in out.items() if k != "final_params"}, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "cv"])
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    collect(log) if a.cmd == "collect" else cv(log=log)
