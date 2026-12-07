"""Ablation кестесі: барлық тәжірибенің нәтижелерін бір жерге жинау (results/ablation.json,
docs/ablation.md және results/*.png графиктері). Жоқ нәтиже файлы өткізіліп жіберіледі.

    python -m src.ablation
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path("results")
DOC = Path("docs/ablation.md")


def _j(path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pct(v) -> str:
    return "—" if v is None else f"{v:.1%}"


def _pv(p: float) -> str:
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}"


def _f3(v) -> str:
    return "—" if v is None else f"{v:.3f}"


VERIFIER_NAMES = {"models_verifier": "VerifierNet (хрома аугм.)",
                  "models_verifier_aug": "VerifierNet (+ дыбыс аугм.)"}


def plag_rows(pe: dict, split: str) -> list[dict]:
    """results/plagiarism_eval.json → кесте жолдары: іріктеу әдістері және VerifierNet нұсқалары."""
    r = pe[split]
    # уақыт барлық баптау үшін бірге өлшенген, сондықтан жеке жолға жазылмайды
    row = lambda name, v: {"method": name, "top1": v["top1"], "roc_auc": v["roc_auc"], "tpr": v["tpr"], "fpr": v["fpr"],
                           "sec": None, "ece": (v.get("calibration") or {}).get("ece")}
    out = [row("тек классикалық chroma → Qmax ≥ 30", r["classic_top10"]["qmax_thr"]),
           row("MelodyNet іріктеу → Qmax ≥ 30 (hybrid@50)", r["net_top10"]["qmax_thr"]),
           row("MelodyNet ∪ классикалық → Qmax ≥ 30", r["union_top10"]["qmax_thr"])]
    for v in pe["verifiers"]:
        name = VERIFIER_NAMES.get(v, v)
        out.append(row(f"MelodyNet → {name}, 10 кандидат", r["net_top10"][v]))
        out.append(row(f"MelodyNet ∪ классикалық → {name}, 50 кандидат", r["union_top50"][v]))
    return out


# covers_eval.py верификатор папкаларының қазіргі атауларымен жазады; plagiarism_eval.json — бұрынғы атаулармен
FULL_TO_EVAL = {"models_verifier_v1": "models_verifier", "models_verifier": "models_verifier_aug"}


def covers_full_rows(short: dict, full: dict) -> dict:
    """Covers80: кавердің 30 с үзіндісі (plagiarism_eval) ↔ бүкіл трек (covers_eval), union_top50 баптауы."""
    f, s = full["covers_full"]["union_top50"], short["union_top50"]
    pick = lambda v: {k: v[k] for k in ("top1", "tpr", "fpr")}
    rows = [{"method": "Qmax ≥ 30", "short": pick(s["qmax_thr"]), "full": pick(f["qmax_thr"])}]
    for k, old in FULL_TO_EVAL.items():
        if k in f and old in s:
            rows.append({"method": f"{VERIFIER_NAMES[old]} + Platt", "short": pick(s[old]), "full": pick(f[k])})
    return {"rows": rows, "recall_short": short["shortlist_recall"], "recall_full": full["covers_full"]["shortlist_recall"],
            "qmax_rank": full["covers_full"]["qmax_rank"], "minutes": full["minutes"]}


def collect() -> dict:
    out: dict = {}
    # 1) ЖИ детекторы: аугментацияға дейін / кейін
    old, new = _j("models_ai_noaug/robustness.json"), _j("models_ai/robustness.json")
    if old and new and "per_track" in new:
        rows = []
        for d in new["results"]:
            o = old["results"].get(d, {})
            rows.append({"distortion": d, "unseen": d in new.get("unseen", []),
                         "logreg_acc": o.get("logreg", {}).get("accuracy"),
                         "noaug_acc": o.get("cnn", {}).get("accuracy"), "noaug_auc": o.get("cnn", {}).get("roc_auc"),
                         "aug_acc": new["results"][d]["cnn"]["accuracy"], "aug_auc": new["results"][d]["cnn"]["roc_auc"]})
        out["ai_robustness"] = rows
    # 2) калибрлеу
    ai_cal, pl = _j("models_ai/calibration.json"), _j("models_verifier/eval.json")
    if ai_cal:
        out["ai_calibration"] = {"ece_raw": ai_cal["test_raw"]["ece"], "ece_cal": ai_cal["test_cal"]["ece"],
                                 "brier_raw": ai_cal["test_raw"]["brier"], "brier_cal": ai_cal["test_cal"]["brier"],
                                 "raw": ai_cal["test_raw"], "cal": ai_cal["test_cal"]}
    if pl:
        c = pl["calibration"]
        out["plag_calibration"] = {"verifier_raw": c["verifier_raw"]["test"], "qmax": c["qmax"]["test"],
                                   "verifier": c["verifier"]["test"]}
    # 3) плагиат әдістері
    mel = _j("models_melody/eval.json")
    if mel:
        rows = [{"method": "classical (chroma + Qmax ≥ 30)", "top1": mel["classical"]["top1"],
                 "roc_auc": mel["classical"]["roc_auc"], "tpr": mel["classical"]["tpr_at_thr"],
                 "fpr": mel["classical"]["fpr_at_thr"], "sec": mel["classical"]["sec_per_query"]},
                {"method": "CNN (MelodyNet) ғана", "top1": mel["cnn"]["top1"], "roc_auc": mel["cnn"]["roc_auc"],
                 "tpr": mel["cnn"]["tpr_at_fpr5"], "fpr": 0.05, "sec": mel["cnn"]["sec_per_query"]},
                {"method": "hybrid@50 (CNN → Qmax ≥ 30)", "top1": mel["hybrid"]["top1"],
                 "roc_auc": mel["hybrid"]["roc_auc"], "tpr": mel["hybrid"]["tpr_at_thr"],
                 "fpr": mel["hybrid"]["fpr_at_thr"], "sec": mel["hybrid"]["sec_per_query"]}]
        pe = _j("results/plagiarism_eval.json")
        if pe:                                    # жаңа бағалау (іріктеуді біріктіру, 50 кандидат, VerifierNet нұсқалары)
            rows = rows[:2] + plag_rows(pe, "test")
            out["shortlist_recall"] = {s: pe[s]["shortlist_recall"] for s in ("test", "covers") if s in pe}
            out["copied_fraction"] = pe["test"]["copied_fraction"]
            if "covers" in pe:
                out["plagiarism_covers"] = plag_rows(pe, "covers")
                out["covers_info"] = pe["covers_info"]
                full = _j("results/covers_full.json")
                if full:
                    out["covers_full"] = covers_full_rows(pe["covers"], full)
            ch = pe["chosen_on_val"]
            out["plag_chosen"] = ch
            out["plag_calibration"] = {s: {"verifier": pe[s][ch["config"]][ch["verifier"]]["calibration"],
                                           "qmax": pe[s][ch["config"]]["qmax"]["calibration"]}
                                       for s in ("test", "covers") if s in pe}
        elif pl:
            names = {"qmax_calib": "hybrid@50 + калибрленген Qmax (p ≥ 0,5)",
                     "verifier_calib": "hybrid@50 + VerifierNet + калибрлеу (p ≥ 0,5)"}
            for k, v in pl["methods"].items():
                if k in names:
                    rows.append({"method": names[k], "top1": v["top1"], "roc_auc": v["roc_auc"], "tpr": v["tpr"],
                                 "fpr": v["fpr"], "sec": pl["sec_per_query"]})
            out["copied_fraction"] = pl["copied_fraction"]
        out["plagiarism"] = rows
    melody = [r for r in (_j(p) for p in sorted(RES.glob("covers80_melody*.json"))) if r]   # бүкіл трек және/не қиылған
    if melody:
        out["covers_melody"] = melody
    kzm = _j("results/kz_melody_eval.json")          # қазақ каверлері: вокал әуені бүкіл кітапханаға қарсы
    if kzm:
        out["kz_melody"] = {k: v for k, v in kzm.items() if k != "per_query"}
    # 4) Grad-CAM
    cam = _j("results/gradcam_ai.json")
    if cam:
        out["gradcam"] = {d: {"ai": v["ai"]["high_share"], "real": v["real"]["high_share"]} for d, v in cam["models"].items()}
        out["gradcam_uniform"] = cam["band_share_uniform"]
    # 6) архитектуралар (python -m src.arch_compare)
    arch = _j("results/arch_compare.json")
    if arch:
        out["architectures"] = {"n_test": arch["n_test"], "max_sec": arch["max_sec"], "probe": arch.get("probe"),
                                "rows": [{k: v[k] for k in ("name", "family", "params", "epochs_run", "train_min",
                                                            "test_track_acc", "test_macro_f1", "sec_per_track")}
                                         | {"key": key, "mcnemar": v.get("mcnemar_vs_speccnn")}
                                         for key, v in arch["models"].items()]}
    # 5) жанр: SpecAugment
    g_aug, g_no = _j("models/meta.json"), _j("models_noaug/meta.json")
    if g_aug and g_no:
        out["genre_specaugment"] = [{"variant": n, "track_acc": m["test"]["track"]["accuracy"],
                                     "macro_f1": m["test"]["track"]["macro_f1"],
                                     "segment_acc": m["test"]["segment"]["accuracy"]}
                                    for n, m in (("SpecAugment бар", g_aug), ("аугментациясыз", g_no))]
    return out


def _plag_table(rows: list[dict]) -> list[str]:
    L = ["| Әдіс | Top-1 | ROC-AUC | TPR | FPR | с/сұраныс |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['method']} | {_pct(r['top1'])} | {_f3(r['roc_auc'])} | {_pct(r['tpr'])} | {_pct(r['fpr'])} | "
                 f"{'—' if r['sec'] is None else format(r['sec'], '.2f')} |")
    return L


def markdown(a: dict) -> str:
    L = ["# Ablation: тәжірибелер нәтижесі", "",
         "Бұл файлды `python -m src.ablation` жасайды. Барлық сан — test бөлігінде. Модель таңдау, калибрлеу және "
         "«сәйкес бөлік» баптаулары validation бөлігінде жасалған (ерекшелік — төмендегі ескертулерде).", ""]
    if "ai_robustness" in a:
        L += ["## 1. ЖИ детекторы: толқындық аугментация", "",
              "274 тест трегі (137 ЖИ, 137 адам). `*` — оқыту аугментациясында болмаған бұзылу.", "",
              "| Бұзылу | LogReg (baseline) | SpecCNN аугментациясыз | SpecCNN + толқындық аугментация | AUC: дейін → кейін |",
              "|---|---|---|---|---|"]
        for r in a["ai_robustness"]:
            L.append(f"| {r['distortion']}{' *' if r['unseen'] else ''} | {_pct(r['logreg_acc'])} | {_pct(r['noaug_acc'])} | "
                     f"**{_pct(r['aug_acc'])}** | {_f3(r['noaug_auc'])} → {_f3(r['aug_auc'])} |")
        L += ["", "![](../results/ai_robustness.png)", ""]
    if "gradcam" in a:
        L += ["## 2. Grad-CAM: модель қай жиіліктерге қарайды", "",
              f"Назардың 4 кГц-тен жоғары mel-жолақтарға түсетін үлесі (жолақтардың {a['gradcam_uniform']:.0%}-ы осы "
              "аймақта; біркелкі назар осы үлесті береді).", "",
              "| Модель | ЖИ тректері | Адам тректері |", "|---|---|---|"]
        for d, v in a["gradcam"].items():
            L.append(f"| {d} | {_pct(v['ai'])} | {_pct(v['real'])} |")
        L += ["", "![](../results/gradcam_profile.png)", ""]
    if "plagiarism" in a:
        L += ["## 3. Плагиат: іздеу және тексеру әдістері", "",
              "Синтетикалық тест: кітапхананың test әндерінің 30 с үзіндісі (тон ±1–3, темп 0,9–1,1, шу 20 дБ) + "
              "кітапханада жоқ 100 ән. Шек: Qmax ≥ 30 не калибрленген ықтималдық ≥ 0,5.", ""]
        L += _plag_table(a["plagiarism"])
        rec = a.get("shortlist_recall", {}).get("test")
        if rec:
            L += ["", f"Іріктеу recall (дұрыс ән кандидаттар тізіміне кірді): тек MelodyNet {_pct(rec['net'])}, "
                  f"тек классикалық {_pct(rec['classic'])}, біріктірілген **{_pct(rec['union'])}**."]
        if "copied_fraction" in a:
            c = a["copied_fraction"]
            L += ["", f"«Сәйкес бөлік» көрсеткіші (≥ {c['min_run_frames']} кадр ≈ {c['min_run_frames'] * 0.37:.0f} с диагональ, тығыздық "
                  f"{c['density']:.0%}): нағыз көшірмеде орташа **{_pct(c['pos_mean'])}**, кітапханада жоқ әнде "
                  f"орташа {_pct(c['neg_mean'])} (95-перцентиль {_pct(c['neg_p95'])})."]
        L.append("")
    if "plagiarism_covers" in a:
        info = a["covers_info"]
        L += ["## 3a. Шынайы каверлер: Covers80", "",
              f"Covers80 (Ellis, 2007): {info['pairs']} әннің басқа орындаушы жазған нұсқасы. Түпнұсқалар кітапханаға қосылды "
              f"(барлығы {info['library']} ән), сұраныс — кавердің 30 с үзіндісі (өзгертусіз); теріс сұраныстар "
              "синтетикалық тесттегідей. Модельдер мен калибрлеу бұл деректерді көрмеген.", ""]
        L += _plag_table(a["plagiarism_covers"])
        rec = a.get("shortlist_recall", {}).get("covers")
        if rec:
            L += ["", f"Іріктеу recall: тек MelodyNet {_pct(rec['net'])}, тек классикалық {_pct(rec['classic'])}, "
                  f"біріктірілген **{_pct(rec['union'])}**."]
        L.append("")
    if "covers_full" in a:
        c = a["covers_full"]
        L += ["### 3b. Covers80: 30 с үзінді ↔ бүкіл трек", "",
              "Сайт жүктелген тректі толық тексереді, сондықтан сұраныс ретінде кавердің бүкіл трегі (10 мин дейін) де "
              "тексерілді; VerifierNet Qmax сәйкестігінің айналасындағы 30 с терезені көреді. Баптау: MelodyNet ∪ классикалық, "
              "50 кандидат; калибрлеу синтетикалық validation сұраныстарынан.", "",
              "| Әдіс | Top-1: 30 с | Top-1: бүкіл трек | TPR / FPR: 30 с | TPR / FPR: бүкіл трек |", "|---|---|---|---|---|"]
        for r in c["rows"]:
            s, f = r["short"], r["full"]
            L.append(f"| {r['method']} | {_pct(s['top1'])} | **{_pct(f['top1'])}** | {_pct(s['tpr'])} / {_pct(s['fpr'])} | "
                     f"{_pct(f['tpr'])} / {_pct(f['fpr'])} |")
        rs, rf, q = c["recall_short"], c["recall_full"], c["qmax_rank"]
        L += ["", f"Іріктеу recall (біріктірілген): 30 с — {_pct(rs['union'])}, бүкіл трек — {_pct(rf['union'])}. "
              f"Тек Qmax рейтингі (шексіз): top-1 {_pct(q['top1'])}, top-5 {_pct(q['top5'])}, MRR {q['mrr']:.3f}.", ""]
    if "covers_melody" in a:
        names = {"chroma_qmax": "chroma → Qmax (барлық аспап)", "melody_qmax": "вокал әуені (Demucs + YIN) → Qmax",
                 "fusion_z": "бірігу: z(chroma) + z(әуен), тең салмақ"}
        n = a["covers_melody"][0]["n"]
        L += ["### 3c. Вокалды бөлу және әуен сызығы (F0)", "",
              f"Covers80 стандартты хаттамасы: {n} кавер сұраныс ↔ {n} түпнұсқа (кітапханасыз, тек осы {n} кандидат), "
              "сондықтан сандар 3a/3b кестелерімен тікелей салыстырылмайды. Әр кестеде chroma мен әуен бірдей кесіндіде "
              "есептелген.", ""]
        for mm in a["covers_melody"]:
            crop = mm.get("crop_sec")
            span = f"әр әннің ортасындағы {crop / 60:.0f} мин" if crop else "бүкіл трек ↔ бүкіл трек"
            L += [f"**{span}** (вокал бар кадрлар: {mm['voiced_share']:.0%})", "",
                  "| Әдіс | Top-1 | Top-10 | MRR | Орташа орын |", "|---|---|---|---|---|"]
            for k, name in names.items():
                r = mm[k]
                L.append(f"| {name} | {_pct(r['top1'])} | {_pct(r['top10'])} | {r['mrr']:.3f} | {r['mean_rank']:.1f} |")
            b = mm.get("fusion_best_weight_on_test")
            if b and abs(b["w_chroma"] - 0.5) < 1e-6:
                L += ["", "Тең салмақ (0,5) алдын ала бекітілген; test-тегі ең жақсы салмақ та 0,5 болып шықты, сондықтан "
                      "бірігу нәтижесі test-ке бапталмаған."]
            elif b:
                L += ["", f"Ең жақсы салмақ (w_chroma = {b['w_chroma']:.1f}) осы {n} сұраныста таңдалды — бұл жоғарғы шекара, "
                      f"адал баға емес: top-1 {_pct(b['top1'])}, MRR {b['mrr']:.3f}."]
            sig = mm.get("significance")
            if sig:
                label = {"melody_vs_chroma": "әуен ↔ chroma", "fusion_vs_chroma": "бірігу ↔ chroma",
                         "fusion_vs_melody": "бірігу ↔ әуен"}
                L += ["", "Жұптасқан тесттер (бір 80 сұраныс): top-1 — McNemar дәл тесті, MRR айырмасы — bootstrap 95 % CI.", "",
                      "| Салыстыру | Тек біріншісі тапты / тек екіншісі | McNemar p | ΔMRR [95 % CI] |", "|---|---|---|---|"]
                for k, s in sig.items():
                    L.append(f"| {label.get(k, k)} | {s['wins']} / {s['losses']} | {s['mcnemar_p']:.3f} | "
                             f"{s['d_mrr']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] |")
            L.append("")
    if "kz_melody" in a:
        k = a["kz_melody"]
        L += ["### 3d. Қазақ каверлері: вокал әуені бүкіл кітапханаға қарсы", "",
              f"{k['n_pos']} оң сұраныс (кавер не басқа нұсқа, түпнұсқасы кітапханада) және {k['n_neg']} теріс сұраныс "
              f"(түпнұсқасы кітапханада жоқ кавер), әрқайсысы кітапхананың барлық {k['library_size']} әнімен "
              f"салыстырылды; әр әннің ортасындағы {k['crop_sec'] / 60:.0f} мин. Ұпай — z (сұраныстың барлық әнге "
              "қатысты ерекшелігі).", "",
              "| Әдіс | Top-1 | Top-5 | MRR |", "|---|---|---|---|"]
        rows = [("сайттағы жүйе (MelodyNet ∪ chroma → VerifierNet)", k["site_verifier"]),
                ("chroma → Qmax", k["chroma"]), ("вокал әуені (Demucs + YIN) → Qmax", k["melody"]),
                ("бірігу: z(chroma) + z(әуен)", k["fusion"]),
                ("сайттың 50 кандидаты + әуен (қайта реттеу)", k["site_plus_melody"])]
        best = max(r["top1"] for _, r in rows)
        for name, r in rows:
            v = _pct(r["top1"])
            L.append(f"| {name} | {'**' + v + '**' if r['top1'] == best else v} | {_pct(r['top5'])} | {r['mrr']:.3f} |")
        s = k.get("melody_vs_site")
        if s:
            pv = s["mcnemar_p"]
            pt = f"p = {pv:.4f}" if pv >= 1e-4 else f"p = {pv:.1e}, айырма статистикалық мәнді"
            L += ["", f"Әуен ↔ сайттағы жүйе (бір {k['n_pos']} сұраныс, McNemar дәл тесті): тек әуен тапты — "
                  f"{s['wins']}, тек сайт тапты — {s['losses']} ({pt})."]
        if k.get("thresholds"):
            L += ["", "Шешім ережесі «әуен z ≥ шек» (сайттағы «сәйкес келеді» хабары):", "",
                  "| Шек | Анықтау (түпнұсқа 1-орында, z ≥ шек) | Жалған дабыл: түпнұсқасы жоқ кавер | "
                  "Жалған дабыл: бөгде ән (оң сұраныста) |", "|---|---|---|---|"]
            for r in k["thresholds"]:
                L.append(f"| z ≥ {r['z']:.0f} | {_pct(r['detection'])} | {_pct(r['false_alarm_neg'])} | "
                         f"{_pct(r['false_alarm_pos'])} |")
            L += ["", "Шек (z ≥ 8) осы деректерде таңдалды — бөлек test жинағы жоқ, сондықтан жалған дабылдың 0 %-ы "
                  "оптимистік баға. Әуен мен chroma-ны біріктіру мұнда пайда бермеді (chroma қазақ каверлерінде тым "
                  "әлсіз), сондықтан сайтта әуен бөлек тексеріс ретінде көрсетіледі.", ""]
    if "ai_calibration" in a or "plag_calibration" in a:
        L += ["## 4. Ықтималдықты калибрлеу (Platt scaling)", "", "| Модель | ECE дейін | ECE кейін | Brier дейін | Brier кейін |",
              "|---|---|---|---|---|"]
        if "ai_calibration" in a:
            c = a["ai_calibration"]
            better = c["ece_cal"] < c["ece_raw"]
            L.append(f"| ЖИ детекторы (8 жағдай біріктірілген) | {_f3(c['ece_raw'])} | "
                     f"{'**' if better else ''}{_f3(c['ece_cal'])}{'**' if better else ''} | "
                     f"{_f3(c['brier_raw'])} | {_f3(c['brier_cal'])} |")
        if "plag_calibration" in a:
            ch = a.get("plag_chosen", {})
            for split, c in a["plag_calibration"].items():
                tag = "синтетикалық test" if split == "test" else "Covers80"
                L.append(f"| Плагиат, {tag}: {VERIFIER_NAMES.get(ch.get('verifier'), '')} + Platt | — | "
                         f"**{_f3(c['verifier']['ece'])}** | — | {_f3(c['verifier']['brier'])} |")
                L.append(f"| Плагиат, {tag}: тек Qmax + Platt | — | {_f3(c['qmax']['ece'])} | — | {_f3(c['qmax']['brier'])} |")
        if "plag_calibration" in a:
            L += ["", "Плагиат ECE-і жұптар бойынша есептеледі (әр сұраныстың 50 кандидаты); жұптардың басым көпшілігі айқын "
                  "теріс (ықтималдығы ≈ 0), сондықтан ECE өте кіші шығады, ал 0,2–0,8 аралығында мысал аз — reliability "
                  "графигінің ортасы осы себепті секірмелі. Шешімге маңыздысы — шектегі TPR/FPR (3-кесте)."]
        L += ["", "![](../results/reliability_ai.png) ![](../results/reliability_plagiarism.png)", ""]
    if "genre_specaugment" in a:
        L += ["## 5. Жанр моделі (GTZAN): SpecAugment", "", "| Нұсқа | Трек acc | macro-F1 | 3 с сегмент acc |",
              "|---|---|---|---|"]
        for r in a["genre_specaugment"]:
            L.append(f"| {r['variant']} | {_pct(r['track_acc'])} | {_f3(r['macro_f1'])} | {_pct(r['segment_acc'])} |")
        L.append("")
    if "architectures" in a:
        ar = a["architectures"]
        L += ["## 6. Терең оқыту архитектуралары (GTZAN жанры)", "",
              f"Бір тапсырма, бір train/val/test бөлуі (seed 0), бірдей {ar['n_test']} test трегі; әр модель шикі "
              f"аудиодан өз кірісін есептейді, трек бағасы — алғашқы {ar['max_sec']:.0f} с бойынша. Нөлден оқытылған "
              "үш модельдің параметр саны шамалас (0,4–0,6 M), аугментациясы, эпоха саны мен оптимизаторы бірдей "
              "(Transformer үшін lr = 1e-3, қалғандары 2e-3). McNemar — SpecCNN-мен жұптасқан тест "
              "(«тек осы модель дұрыс / тек SpecCNN дұрыс» тректер). Оқыту уақыты бір ноутбукта, бірақ әртүрлі қуат "
              "режимінде өлшенді (CRNN оқытуының бір бөлігі батареяда, процессор шектелген кезде өтті), сондықтан ол тек "
              "шамалы бағдар; жылдамдықты салыстыруға «мс / 30 с» бағаны дұрысырақ.", "",
              "| Архитектура | Түрі | Параметр | Эпоха | Оқыту, мин | Test acc (трек) | macro-F1 | мс / 30 с | ↔ SpecCNN |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in ar["rows"]:
            mc = r["mcnemar"]
            vs = "—" if mc is None else f"{mc['only_this']}/{mc['only_base']}, {_pv(mc['p'])}"
            L.append(f"| {r['name']} | {r['family'][0]} | {r['params'] / 1e6:.2f} M | {r['epochs_run']} | "
                     f"{r['train_min']:.0f} | **{_pct(r['test_track_acc'])}** | {_f3(r['test_macro_f1'])} | "
                     f"{r['sec_per_track'] * 1000:.0f} | {vs} |")
        if ar.get("probe"):
            p = ar["probe"]
            L += ["", f"EfficientAT қатырылған (frozen) + логистикалық регрессия: {_pct(p['mean'])} ± {_pct(p['std'])} "
                  f"({p['seeds']} түрлі бөлу)."]
        L += ["", "![](../results/arch_curves.png)", "", "![](../results/arch_confusion.png)", ""]
    L += notes(a)
    return "\n".join(L)


def notes(a: dict) -> list[str]:
    """Нәтижелерді түсіндіру және адал ескертулер (сандар ablation.json-нан алынады)."""
    L = ["## Қорытынды және ескертулер", ""]
    rob = {r["distortion"]: r for r in a.get("ai_robustness", [])}
    if rob:
        seen = [r for r in rob.values() if r["distortion"] != "clean" and not r["unseen"]]
        L.append(f"- **ЖИ детекторы.** Аугментациясыз модель шу, lowpass, MP3, тон не жылдамдық өзгерсе ≈ 50 %-ға түседі "
                 f"(барлық ЖИ әнін «нақты» дейді). Толқындық аугментациядан кейін бұл бұзылуларда "
                 f"{min(r['aug_acc'] for r in seen):.0%}–{max(r['aug_acc'] for r in seen):.0%}, таза дыбыста "
                 f"{rob['clean']['aug_acc']:.0%}. Ең әлсіз жері — жылдамдық (speed1.1): AUC {rob['speed1.1']['aug_auc']:.2f} "
                 "болса да, 0,5 шегінде SONICS әндерінің көбі «нақты» болып қалады.")
        if any(r["unseen"] for r in rob.values()):
            L.append("- AAC 96 кбит/с пен жаңғырық (оқытуда болмаған бұзылулар) аугментациясыз модельді де бұзбады, "
                     "сондықтан олар «көрмеген бұзылуға төзімділікті» дәлелдемейді: бұл тексеру үшін қиынырақ бұзылу керек.")
    if "gradcam" in a:
        g = list(a["gradcam"].values())
        L.append(f"- **Grad-CAM.** Аугментациясыз модель «ЖИ» шешімінде назарының {g[0]['ai']:.0%}-ын 4 кГц-тен жоғары "
                 f"жолақтарға аударады (біркелкі назарда {a['gradcam_uniform']:.0%}) — болжам расталды. Аугментациядан кейін бұл "
                 f"үлес тек {g[-1]['ai']:.0%}-ға түсті: таза дыбыста модель әлі де жоғары жиіліктерге қарайды; төзімділік "
                 "жоғары жиіліктер жоғалғанда қолданылатын қосымша белгілерден келеді.")
    if "ai_calibration" in a:
        c = a["ai_calibration"]
        if c["ece_cal"] >= c["ece_raw"]:
            L.append(f"- **ЖИ калибрлеуі пайда бермеді** (ECE {c['ece_raw']:.3f} → {c['ece_cal']:.3f}): модель онсыз да "
                     "шамамен калибрленген (сәл сенімсіз), ал validation-дағы кездейсоқ бұзылулар test-тегі бекітілген "
                     "бұзылулардан өзгеше. Сайт калибрлеусіз ықтималдықты көрсетеді. Бұл шешім test нәтижесіне қарап "
                     "қабылданғанын ескеру керек.")
    for key, tag in (("plagiarism", "синтетикалық тест"), ("plagiarism_covers", "Covers80")):
        rows = [r for r in a.get(key, []) if "→" in r["method"]]
        if len(rows) > 3:
            base = next(r for r in rows if "hybrid@50" in r["method"])
            best = max(rows, key=lambda r: (r["roc_auc"], r["top1"]))
            L.append(f"- **Плагиат, {tag}.** Бұрынғы hybrid@50: top-1 {base['top1']:.1%}, ROC-AUC {base['roc_auc']:.3f}. "
                     f"Ең жақсысы — «{best['method']}»: top-1 {best['top1']:.1%}, ROC-AUC {best['roc_auc']:.3f}, "
                     f"TPR {best['tpr']:.1%} / FPR {best['fpr']:.1%}.")
    if "plagiarism_covers" in a:
        best = max(a["plagiarism_covers"], key=lambda r: r["top1"])
        rec = a.get("shortlist_recall", {}).get("covers", {})
        L.append(f"- **Шынайы каверлер — жүйенің негізгі шектеуі.** Covers80-де ең жақсы top-1 тек {best['top1']:.1%} "
                 f"(синтетикалық тестте 92 %). Себебі: кавердің аранжировкасы, дауысы, тональдігі мен құрылымы басқа, ал "
                 f"30 с үзінді түпнұсқаның басқа бөлігіне сәйкес келуі мүмкін; MelodyNet каверлердің тек "
                 f"{_pct(rec.get('net'))}-ын 50 кандидатқа енгізеді (біріктірілген іріктеу — {_pct(rec.get('union'))}). "
                 "ROC-AUC 0,5-тен төмен шығатыны — метриканың ерекшелігі: дұрыс ән бірінші орынға шықпаса, сұраныс бағасы 0 "
                 "деп есептеледі (melody_net.evaluate-тегідей), ал каверлердің көбі солай.")
        if "covers_full" in a:
            r = a["covers_full"]["rows"]
            L.append(f"- **Бүкіл трек сұраныс** 30 с үзіндіге қарағанда аз ғана көмектесті (top-1 "
                     f"{max(x['short']['top1'] for x in r):.1%} → {max(x['full']['top1'] for x in r):.1%}): мәселе "
                     "үзіндінің ұзындығында емес, chroma белгісінің өзінде — ол аранжировка өзгергенде әуенді жоғалтады.")
        for mm in a.get("covers_melody", []):
            c, me, f = mm["chroma_qmax"], mm["melody_qmax"], mm["fusion_z"]
            s = mm.get("significance", {})
            fc, mc = s.get("fusion_vs_chroma"), s.get("melody_vs_chroma")
            L.append(f"- **Вокал әуені (Demucs + YIN) көмектесті.** Covers80-де (80 ↔ 80) top-1: chroma {c['top1']:.1%} → "
                     f"әуен {me['top1']:.1%} → бірігу **{f['top1']:.1%}** (MRR {c['mrr']:.3f} → {f['mrr']:.3f}). "
                     + (f"Бірігу ↔ chroma айырмасы статистикалық мәнді (McNemar p = {fc['mcnemar_p']:.3f}, ΔMRR 95 % CI "
                        f"[{fc['ci95'][0]:+.3f}, {fc['ci95'][1]:+.3f}]); тек әуен ↔ chroma — мәнді емес (p = {mc['mcnemar_p']:.2f}), "
                        "яғни екі белгі бірін-бірі толықтырады. " if fc and mc else "")
                     + "Шектеу: 80 сұраныс аз, әр әннің тек ортасындағы 2 минуты алынды; әуен вокалсыз (аспаптық) "
                     "каверлерде жұмыс істемейді; Demucs CPU-да ән басына ≈ 1–2 мин.")
        if "kz_melody" in a:
            k = a["kz_melody"]
            L.append(f"- **Қазақ каверлерінде әуен ең үлкен жақсарту берді.** Кітапхананың барлық {k['library_size']} "
                     f"әніне қарсы top-1: сайттағы жүйе {k['site_verifier']['top1']:.1%}, chroma {k['chroma']['top1']:.1%} "
                     f"→ әуен **{k['melody']['top1']:.1%}**. Сондықтан кітапхананың әуені алдын ала есептеліп (CPU-да "
                     "≈ 10–15 сағ), сайтқа «Әуен бойынша тексеру», «Неліктен ұқсас?» және микрофонмен іздеу ретінде қосылды. "
                     f"Шектеу: {k['n_pos']} оң сұраныс аз, шек сол деректерде таңдалды; вокалсыз нұсқаларда және ән "
                     f"құрылымы қатты өзгерген каверлерде ({k['n_pos'] - round(k['n_pos'] * k['melody']['top1'])} сұраныс) әуен табылмады.")
        L.append("- Келесі жақсарту жолдары: әуен белгісін сайттың автоматты іріктеу кезеңіне енгізу (қазір — батырма "
                 "арқылы ≈ 1 мин); кавер-деректерде (SHS100K, Da-TACOS) оқыту; қазақ каверлерінің бөлек test жинағын жинау.")
    if "plag_chosen" in a:
        ch = a["plag_chosen"]
        L.append(f"- Сайтқа қойылған баптау **validation бойынша** таңдалды: {ch['config']}, "
                 f"{VERIFIER_NAMES.get(ch['verifier'], ch['verifier'])}.")
    if "copied_fraction" in a:
        c = a["copied_fraction"]
        L.append(f"- **«Сәйкес бөлік».** Алғашқы нұсқада (Qmax-тың тығыз матрицасы) бөтен әннің де ≈ 70 %-ы «сәйкес» шықты. "
                 f"Сирек матрица мен ≈ 9 с шек validation әндерінде таңдалды; test-те көшірмеде {c['pos_mean']:.0%}, бөтен әнде "
                 f"{c['neg_mean']:.1%} (бірақ 95-перцентиль {c['neg_p95']:.0%}: кейбір бөтен әндерде ұзын ортақ аккорд тізбектері бар). "
                 "Сондықтан бұл көрсеткіш тек ықтималдығы жоғары кандидатқа қосымша түсіндірме ретінде көрсетіледі.")
    if "genre_specaugment" in a:
        L.append("- **Жанр моделі.** SpecAugment GTZAN-да айырма бермеді (82,7 % ↔ 83,3 %, бір seed; айырма шу деңгейінде).")
    if "architectures" in a:
        R = {r["key"]: r for r in a["architectures"]["rows"]}
        best = max(R.values(), key=lambda r: r["test_track_acc"])
        sig = [r for r in R.values() if r["mcnemar"] and r["mcnemar"]["p"] < 0.05]
        cnn = R.get("speccnn")
        side = lambda r: "жоғары" if cnn and r["test_track_acc"] > cnn["test_track_acc"] else "төмен"
        L.append(f"- **Архитектуралар.** Ең жоғары test дәлдігі — {best['name']} ({best['test_track_acc']:.1%}). "
                 + ("SpecCNN-нен статистикалық мәнді айырмасы барлар: "
                    + ", ".join(f"{r['name']} ({side(r)}, {_pv(r['mcnemar']['p'])})" for r in sig)
                    + ". Қалған айырмалар 150 тректе кездейсоқ болуы мүмкін."
                    if sig else "Ешбір модель SpecCNN-нен статистикалық мәнді ерекшеленбеді (p ≥ 0,05): "
                                "айырмалар 150 тректе кездейсоқ болуы мүмкін."))
        if "transformer" in R and cnn:
            tr = R["transformer"]
            why = ("Transformer-де CNN-нің «жергілікті үлгі» мен «жылжуға тұрақтылық» болжамдары (inductive bias) жоқ, "
                   "сондықтан 700 тректік GTZAN сияқты шағын деректе оған көбірек дерек не алдын ала оқыту керек."
                   if tr["test_track_acc"] < cnn["test_track_acc"] else
                   "Шағын деректе де Transformer CNN-нен қалмады: патчтар мен аугментация оның inductive bias "
                   "жетіспеушілігін ішінара толтырады.")
            L.append(f"- **Transformer ↔ CNN.** Нөлден оқытылған Transformer {tr['test_track_acc']:.1%}, SpecCNN "
                     f"{cnn['test_track_acc']:.1%}. {why}")
        if "efficientat" in R and cnn:
            e = R["efficientat"]
            gain = e["test_track_acc"] - cnn["test_track_acc"]
            L.append(f"- **Transfer learning.** AudioSet-те алдын ала оқытылған EfficientAT GTZAN-ға бейімделгенде "
                     f"{e['test_track_acc']:.1%} берді (SpecCNN-ге қарағанда {gain:+.1%}); параметрі "
                     f"{e['params'] / 1e6:.1f} M, 30 с трекке {e['sec_per_track'] * 1000:.0f} мс "
                     f"(SpecCNN: {cnn['params'] / 1e6:.2f} M, {cnn['sec_per_track'] * 1000:.0f} мс).")
    L.append("")
    return L


def figures(a: dict) -> None:
    from .plots import fig_cam_profile, fig_reliability, fig_robustness
    import matplotlib.pyplot as plt
    if "ai_robustness" in a:
        rows = {r["distortion"]: {"LogReg": r["logreg_acc"] or 0.0, "SpecCNN": r["noaug_acc"],
                                  "SpecCNN + aug": r["aug_acc"]} for r in a["ai_robustness"]}
        f = fig_robustness(rows, [r["distortion"] for r in a["ai_robustness"] if r["unseen"]])
        f.savefig(RES / "ai_robustness.png", dpi=150); plt.close(f)
    cam = _j("results/gradcam_ai.json")
    if cam:
        f = fig_cam_profile(cam["mel_hz"], {f"{d} · ЖИ": v["ai"]["profile"] for d, v in cam["models"].items()},
                            cam["high_hz"])
        f.savefig(RES / "gradcam_profile.png", dpi=150); plt.close(f)
    if "ai_calibration" in a:
        c = a["ai_calibration"]
        f = fig_reliability({"softmax": c["raw"], "Platt": c["cal"]}, "ЖИ детекторы")
        f.savefig(RES / "reliability_ai.png", dpi=150); plt.close(f)
    if "plag_calibration" in a:
        curves = {}
        for split, c in a["plag_calibration"].items():
            tag = "test" if split == "test" else "Covers80"
            curves[f"Qmax · {tag}"] = c["qmax"]
            curves[f"Verifier · {tag}"] = c["verifier"]
        f = fig_reliability(curves, "Плагиат")
        f.savefig(RES / "reliability_plagiarism.png", dpi=150); plt.close(f)


def main():
    RES.mkdir(exist_ok=True)
    a = collect()
    (RES / "ablation.json").write_text(json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")
    figures(a)
    DOC.parent.mkdir(exist_ok=True)
    DOC.write_text(markdown(a), encoding="utf-8")
    print(f"Сақталды: {RES / 'ablation.json'}, {DOC}; бөлімдер: {', '.join(a)}")


if __name__ == "__main__":
    main()
