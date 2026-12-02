"""Плагиат тексеруін бағалау және калибрлеу.

Үш сұрақ бір өтуде тексеріледі:
  1) іріктеу: тек MelodyNet (50) ↔ MelodyNet ∪ классикалық chroma (50 + 60);
  2) VerifierNet қанша кандидатты тексереді: Qmax бойынша үздік 10 ↔ 50;
  3) VerifierNet нұсқалары (--verifiers): мыс. хрома аугментациясы ↔ + дыбыс аугментациясы.

Деректер:
  test — MelodyNet test әндерінің 30 с үзіндісі (тон ±1–3, темп 0,9–1,1, шу SNR 20 дБ) + кітапханада жоқ
         100 ән (GTZAN + SONICS). melody_net.evaluate-тегідей seed, сондықтан бұрынғы сандармен салыстырылады;
  val  — MelodyNet val әндері (әрқайсысынан 2 сұраныс) + басқа 100 бөтен ән. Калибрлеу (Platt) мен
         модель/баптау таңдау тек осында;
  covers (--covers берілсе) — Covers80 (Ellis, 2007): 80 әннің басқа орындаушы жазған нұсқасы. Кітапханаға
         түпнұсқалар (list1) қосылады, сұраныс — кавердің (list2) 30 с үзіндісі. Шынайы плагиатқа ең жақын тест:
         аранжировка, дауыс, аспаптар басқа. Модельдер бұл деректі ешқашан көрмеген; калибрлеу де val-дан.

Сұраныс деңгейіндегі метрикалар (ең жоғары бағалы кандидат): top-1, ROC-AUC, TPR/FPR (шекте).

    python -m src.plagiarism_eval --sonics C:/.../archive --verifiers models_verifier models_verifier_aug \
        --covers data/covers80
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from . import calibration as cal
from . import matching as m
from . import melody_net as mn
from . import plagiarism as pl
from . import verifier as vf

K_NET, K_CLASSIC = mn.SHORTLIST_K, m.SHORTLIST
FRAC_TOP = 5
CONFIGS = {                                    # (іріктеу, VerifierNet тексеретін кандидаттар)
    "classic_top10": ("classic", 10),          # тек классикалық chroma іріктеуі (салыстыру үшін)
    "net_top10": ("net", 10),                  # бұрынғы баптау
    "net_top50": ("net", 50),
    "union_top10": ("union", 10),
    "union_top50": ("union", 50),              # жаңа баптау
}
RESULTS = Path("results")


# ───────────────────────── сұраныстар ─────────────────────────
def queries(lib, split_names, rng, sonics, n_neg, per_song=1, exclude_neg=frozenset()):
    """melody_net.evaluate-тегі тәртіппен: алдымен теріс файлдар таңдалады, содан кейін оң/теріс үзінділер."""
    name_to_idx = {n: i for i, n in enumerate(lib.names)}
    files = {m.track_name(p): p for p in m.audio_files(["data/library"])}
    pos = [(files[n], name_to_idx[n]) for n in sorted(split_names) if n in files and n in name_to_idx]
    gtz = [p for p in m.audio_files(["data/gtzan"]) if p.name not in exclude_neg]
    neg = [gtz[i] for i in rng.choice(len(gtz), n_neg // 2, replace=False)]
    if sonics is not None and (sonics / "fake_songs").exists():
        fs = [p for p in sorted((sonics / "fake_songs").glob("*_0.mp3")) if p.name not in exclude_neg]
        neg += [fs[i] for i in rng.choice(len(fs), n_neg - len(neg), replace=False)]
    return pos * per_song, neg


@torch.no_grad()
def _logit(net, X, q):
    return float(net(torch.from_numpy(X)[None], torch.tensor([q], dtype=torch.float32)))


def run_query(lib, index, nets: dict, y, true: int | None, window: bool = False) -> dict:
    """Біріктірілген іріктеудегі әр кандидат: Qmax, қай іріктеуден келгені, әр VerifierNet логиті.
    window=True (ұзын сұраныс): VerifierNet сайттағыдай Qmax сәйкестігінің айналасындағы 30 с терезені көреді."""
    C = m.chroma(y)
    t0 = time.time()
    net_c = index.shortlist(C, K_NET)
    cl_c = m.chroma_shortlist(lib, C, K_CLASSIC)
    union = net_c + [c for c in cl_c if c not in set(net_c)]
    mel = m.melody(lib, y, top=len(union), candidates=union)          # Qmax бойынша сұрыпталған
    t_q = time.time() - t0
    in_net, in_cl = set(net_c), set(cl_c)
    need = ({r["track"] for r in mel[:50]} | {r["track"] for r in [r for r in mel if r["track"] in in_net][:50]}
            | {r["track"] for r in [r for r in mel if r["track"] in in_cl][:10]})
    Qe = m.embed(C)
    long_query = window and C.shape[1] > vf.Q_FRAMES
    cands = []
    for rank, r in enumerate(mel):
        c = {"track": r["track"], "qmax": r["score"], "in_net": r["track"] in in_net, "in_cl": r["track"] in in_cl,
             "label": int(r["track"] == true), "logit": {}}
        if r["track"] in need:
            if long_query:                                          # plagiarism.assess-тегідей
                center = int(round((r["query_sec"] + r["span_sec"] / 2) / m.FRAME_SEC))
                Cw, _ = pl._window(C, center)
                X, q = vf.pair_input(Cw, lib.frames(r["track"]))
            else:
                Re = m.embed(np.roll(lib.frames(r["track"]), r["transpose"] % 12, axis=0))
                B = m.cross_recurrence(Qe, Re)
                X, q = np.stack([Qe @ Re.T, B.astype(np.float32)]).astype(np.float32), r["score"]
            c["logit"] = {k: _logit(net, X, q) for k, net in nets.items()}
            c["qmax_win"] = q
        if rank < FRAC_TOP or c["label"]:
            _, Bf = pl._best_shift(C, lib.frames(r["track"]))
            c["fraction"] = pl.copied_segments(Bf)["fraction"]
        cands.append(c)
    return {"true": true, "true_in_net": true in in_net if true is not None else None,
            "true_in_union": true in set(union) if true is not None else None,
            "true_in_cl": true in in_cl if true is not None else None,
            "cands": cands, "sec_qmax": t_q, "sec_total": time.time() - t0}


def collect(lib, index, nets, pos, neg, rng, log, tag, modify=True, seg_sec: float = 30.0, window: bool = False):
    out = []
    for k, (path, true) in enumerate(pos):
        y = mn._segment(path, rng, seg_sec)
        if y is None:
            continue
        if modify:
            y, _ = mn._modify(y, rng)
        out.append(run_query(lib, index, nets, y, true, window))
        if (k + 1) % 20 == 0:
            log(f"  {tag} оң {k + 1}/{len(pos)}")
    for k, path in enumerate(neg):
        y = mn._segment(path, rng, seg_sec)
        if y is None:
            continue
        out.append(run_query(lib, index, nets, y, None, window))
        if (k + 1) % 20 == 0:
            log(f"  {tag} теріс {k + 1}/{len(neg)}")
    return out


# ───────────────────────── баптаулар мен метрикалар ─────────────────────────
def pool(q: dict, config: str) -> list[dict]:
    """Баптау бойынша VerifierNet тексеретін кандидаттар (Qmax бойынша сұрыпталған)."""
    src, k = CONFIGS[config]
    cs = [c for c in q["cands"] if src == "union" or c["in_" + ("net" if src == "net" else "cl")]]
    return cs[:k]


def _x(c, key):
    q = c.get("qmax_win", c["qmax"]) / vf.QMAX_SCALE        # ұзын сұраныста — сайттағыдай 30 с терезенің Qmax-ы
    return [c["logit"][key], q] if key != "qmax" else [q]


def pairs(Q, config, key):
    X, y = [], []
    for q in Q:
        for c in pool(q, config):
            X.append(_x(c, key)); y.append(c["label"])
    return np.array(X), np.array(y)


def query_metrics(Q, config, score_fn, thr) -> dict:
    """Сұраныс деңгейі: ең жоғары бағалы кандидат. Оң сұраныс дұрыс = сол кандидат шын көзі және баға ≥ шек."""
    ok, ps, ns = [], [], []
    for q in Q:
        cs = pool(q, config)
        if not cs:
            (ns if q["true"] is None else ps).append(0.0)
            if q["true"] is not None:
                ok.append(False)
            continue
        s = [score_fn(c) for c in cs]
        b = int(np.argmax(s))
        if q["true"] is None:
            ns.append(s[b])
        else:
            hit = cs[b]["label"] == 1
            ok.append(hit)
            ps.append(s[b] if hit else 0.0)                           # melody_net.evaluate-тегідей
    ok, ps, ns = np.array(ok), np.array(ps), np.array(ns)
    return {"top1": float(ok.mean()),
            "roc_auc": float(roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(ns))], np.r_[ps, ns])),
            "tpr": float((ok & (ps >= thr)).mean()), "fpr": float((ns >= thr).mean()), "threshold": thr,
            "n_pos": int(len(ps)), "n_neg": int(len(ns))}


def evaluate_split(Q, calibs) -> dict:
    """Барлық баптау × (Qmax ≥ 30, калибрленген Qmax, әр VerifierNet) метрикалары және калибрлеу сапасы."""
    out = {"shortlist_recall": {
        "net": float(np.mean([q["true_in_net"] for q in Q if q["true"] is not None])),
        "union": float(np.mean([q["true_in_union"] for q in Q if q["true"] is not None])),
        "classic": float(np.mean([q["true_in_cl"] for q in Q if q["true"] is not None]))}}
    for config in CONFIGS:
        res = {"qmax_thr": query_metrics(Q, config, lambda c: c["qmax"], m.MELODY_THRESHOLD)}
        for key, params in calibs[config].items():
            f = (lambda c, p=params, k=key: float(cal.apply_platt(p, np.array([_x(c, k)]))[0]))
            res[key] = query_metrics(Q, config, f, pl.DECISION)
            X, y = pairs(Q, config, key)
            res[key]["calibration"] = cal.reliability(cal.apply_platt(params, X), y)
            res[key]["pair_auc"] = float(roc_auc_score(y, cal.apply_platt(params, X))) if 0 < y.sum() < len(y) else None
        out[config] = res
    pos = [c["fraction"] for q in Q for c in q["cands"] if c["label"] == 1 and "fraction" in c]
    neg = [max([c.get("fraction", 0.0) for c in q["cands"][:FRAC_TOP]] or [0.0]) for q in Q if q["true"] is None]
    out["copied_fraction"] = {"min_run_frames": pl.MIN_RUN, "density": pl.DENSITY,
                              "pos_mean": float(np.mean(pos)) if pos else None,
                              "neg_mean": float(np.mean(neg)), "neg_p95": float(np.quantile(neg, 0.95))}
    out["sec_per_query"] = float(np.mean([q["sec_total"] for q in Q]))
    return out


# ───────────────────────── Covers80 ─────────────────────────
def covers_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Covers80: coversongs/covers32k/<ән>/ ішінде екі нұсқа; list1.list / list2.list олардың ретін береді."""
    base = next(p for p in [root / "coversongs" / "covers32k", root / "covers32k", root] if (p / "list1.list").exists())
    l1 = [ln.strip() for ln in (base / "list1.list").read_text(encoding="utf-8").splitlines() if ln.strip()]
    l2 = [ln.strip() for ln in (base / "list2.list").read_text(encoding="utf-8").splitlines() if ln.strip()]
    find = lambda s: next(iter(base.glob(s + ".*")))
    return [(find(a), find(b)) for a, b in zip(l1, l2)]


def main():
    ap = argparse.ArgumentParser(description="Плагиат: іріктеу, VerifierNet және калибрлеу бағалауы")
    ap.add_argument("--sonics", default=None)
    ap.add_argument("--n-neg", type=int, default=100)
    ap.add_argument("--verifiers", nargs="+", default=[str(vf.MODEL_DIR)])
    ap.add_argument("--covers", default=None, help="Covers80 папкасы (шынайы кавер тесті)")
    ap.add_argument("--deploy-config", default="union_top50")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    sonics = Path(a.sonics) if a.sonics else None
    lib = m.Library.load()
    index = mn.MelodyIndex(mn.load_model(), lib, log=log)
    nets = {Path(d).name: vf.load(Path(d)) for d in a.verifiers}
    nets = {k: v for k, v in nets.items() if v is not None}
    split = json.loads((mn.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))["split"]
    t0 = time.time()

    rng = np.random.default_rng(0)                                     # melody_net.evaluate-тегі seed
    pos_te, neg_te = queries(lib, set(split["test"]), rng, sonics, a.n_neg)
    test = collect(lib, index, nets, pos_te, neg_te, rng, log, "test")
    rng = np.random.default_rng(1)
    pos_va, neg_va = queries(lib, set(split["val"]), rng, sonics, a.n_neg, per_song=2,
                             exclude_neg=frozenset(p.name for p in neg_te))
    val = collect(lib, index, nets, pos_va, neg_va, rng, log, "val")
    log(f"Сұраныстар: test {len(test)} · val {len(val)} ({(time.time() - t0) / 60:.1f} мин)")

    # калибрлеу: әр баптау мен әр модель үшін тек val жұптарында
    calibs = {config: {key: cal.fit_platt(*pairs(val, config, key)) for key in ["qmax", *nets]} for config in CONFIGS}
    report = {"configs": {k: {"shortlist": s, "verify_top": n} for k, (s, n) in CONFIGS.items()},
              "verifiers": list(nets), "val": evaluate_split(val, calibs), "test": evaluate_split(test, calibs)}

    covers = None
    if a.covers:
        cp = covers_pairs(Path(a.covers))
        lib_c = lib.merged(m.build_from_files([o for o, _ in cp], log=log))
        idx_c = mn.MelodyIndex(mn.load_model(), lib_c, cache=None, log=log)
        orig_idx = {p: len(lib.names) + i for i, (p, _) in enumerate(cp)}
        rng = np.random.default_rng(2)
        covers = collect(lib_c, idx_c, nets, [(c, orig_idx[o]) for o, c in cp], neg_te, rng, log, "covers",
                         modify=False)
        report["covers"] = evaluate_split(covers, calibs)
        report["covers_info"] = {"pairs": len(cp), "library": len(lib_c.names)}

    # таңдау тек val бойынша: ROC-AUC ең жоғары VerifierNet (сайтқа қойылатын баптауда)
    best = max(nets, key=lambda k: report["val"][a.deploy_config][k]["roc_auc"])
    report["chosen_on_val"] = {"config": a.deploy_config, "verifier": best}
    for d in a.verifiers:
        k = Path(d).name
        if k in nets:
            c = calibs[a.deploy_config]
            (Path(d) / "calibration.json").write_text(json.dumps({
                "decision": pl.DECISION, "fit_on": "validation pairs", "config": a.deploy_config,
                "qmax": {"params": c["qmax"], "features": ["qmax/50"]},
                "verifier": {"params": c[k], "features": ["verifier_logit", "qmax/50"]}}, ensure_ascii=False, indent=1),
                encoding="utf-8")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "plagiarism_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / "plagiarism_queries.json").write_text(json.dumps({"test": test, "val": val, "covers": covers}),
                                                     encoding="utf-8")

    for part in ("val", "test", "covers"):
        if part not in report:
            continue
        r = report[part]
        log(f"\n== {part} == іріктеу recall: тек желі {r['shortlist_recall']['net']:.1%} · біріктірілген "
            f"{r['shortlist_recall']['union']:.1%}")
        for config in CONFIGS:
            for key, v in r[config].items():
                ece = f" · ECE {v['calibration']['ece']:.3f}" if "calibration" in v else ""
                log(f"  {config:12} {key:22} top-1 {v['top1']:.1%} · AUC {v['roc_auc']:.3f} · TPR {v['tpr']:.1%} · "
                    f"FPR {v['fpr']:.1%}{ece}")
        cf = r["copied_fraction"]
        log(f"  сәйкес бөлік: көшірме {cf['pos_mean']:.1%} · бөтен {cf['neg_mean']:.1%} (p95 {cf['neg_p95']:.1%}) · "
            f"{r['sec_per_query']:.1f} с/сұраныс")
    log(f"\nVal бойынша таңдалған VerifierNet: {best} ({a.deploy_config}) · сақталды: {RESULTS / 'plagiarism_eval.json'}")


if __name__ == "__main__":
    main()
