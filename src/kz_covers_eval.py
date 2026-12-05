"""Қазақ каверлеріндегі плагиат тексерісі: сайттағы жүйе кавердің түпнұсқасын кітапханадан таба ма.

Жұптар (кавер → кітапханадағы түпнұсқа не басқа нұсқа) төменде PAIRS-те; олар файл атауы бойынша табылып,
қолмен тексерілді. Аудио файлдар git-ке жүктелмейді (авторлық құқық): каверлер data/kz_covers/, түпнұсқалар
data/library/ ішінде. Кітапханадағы екі нұсқасы да бар әндер (LIBRARY_PAIRS) екі бағытта тексеріледі — сұраныс
әннің өзі кітапханада болғандықтан, дыбыс саусақ ізі оны «сол жазба» деп тауып, салыстырудан шығарады.

Метрикалар: top-1 / top-5 (түпнұсқа ұқсас әндер тізімінде нешінші), MRR, анықтау (түпнұсқаның p ≥ 0,5) және
жалған дабыл (басқа әннің p ≥ 0,5). Әр сұраныс үшін екі реттеу: Qmax (chroma, классикалық) және VerifierNet-тің
калибрленген ықтималдығы (сайттағы соңғы шешім).

    python -m src.kz_covers_eval      → results/kz_covers_eval.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import matching as m
from . import melody_net, plagiarism, verifier

COVERS = Path("data/kz_covers")
LIBRARY = Path("data/library")
OUT = Path("results/kz_covers_eval.json")

PAIRS = {
    "Bol Janimda (cover Toregali) - Auka": "Toregali_Toreali_Bol_zanymda_Toi_xit",
    "Gashygym (Cover) - Qanay": "Gashygym - Урумбаев Махмуд",
    "Janze (cover) - Мұса Бауыржанұлы": "Janze - Хамдам Собиров",
    "Kelem deshi (cover) - Arsen": "Qanat_Umbetov_Aliia_Abiken_Kelem_desi",
    "SEN KELERSIN cover - Auka & Gadilbek Zhanay": "Сен келерсiң бір күні - МузАрт тобы",
    "Umytar Emespin (Cover) - Alikhan Maks": "Ұмытар емеспін - Назар Серик, Байділдә Әбділдаев",
    "Õmir Õzen (Cover) - Shahrizada": "Ómіr-Ózen - Taspay",
    "Баяноммай (cover Тото) - Акмаль Холходжаев": "Баяноммай - Тото",
    "Ер махаббат (Cover) - Jakenzo": "Ер махаббат - Ерлан Тагман",
    "Жаным деші (cover) - Айша Байбосынова": "Жаным деші - Гүлнұр Мамбеталиева",
    "Зимние Ливни (cover) - Азиз Балтабекұлы": "Зимние ливни - Дана Кентай",
    "Кездесерміз біз әлі! (cover) - Бақытбек Мейрамбекұлы": "Кездесерміз біз әлі! - Жаңабай Өтегенов",
    "Кездесу мен қоштасу (cover) - Толағай Қарасаев": "Кездесу мен қоштасу - Құрмаш Махан",
    "Келші кұланға - Досымжан Таңатаров": "Келші Құланға - Беркут, Аиша",
    "Коз мончогум (COVER) - Айгерим Эшим": "Көз моншағым-ай - Рахымжан Жақайым",
    "Көршінің қызы (cover) - Arsen": "Көршінің қызы - Тоқтар Серіков",
    "Көршінің қызы (cover) - Дос тобы": "Көршінің қызы - Тоқтар Серіков",
    "Ләйләм менің (cover) - Үкітай Ерниязов": "Ләйләм менің - Әбдіжаппар Әлқожа",
    "Миллион Қыздар (cover) - Серік Исахан": "Миллион қыздар - Ақылбек Жеменей",
    "На белом покрывале января (қазақша cover) - Дамир Сансызбай":
        "На белом покрывале января - С. Васюта и гр. Сладкий сон",
    "Перзент парызы(кавер) - Димаш Оспан": "Перзент Парызы - Алтынай Жорабаева",
    "Сүйікті етші (Cover) - QARAKESEK": "Сүйікті етші (2018) - Мейрамбек Бесбаев & Kanat Umbetov",
    "Таптым ау сені (cover) - Ernar Amandyq & Ақбота Керімбекова": "Таптым-Ау Сені - Kazybek Kuraiysh",
    "Таңғы елес (cover by Айгүл Иманбаева) - Leyla": "Таңғы елес (жаңа нұсқа) - Айгүл Иманбаева",
    "Шағала (cover) - Ақтөре Сыздық": "Шағала - Мұрат Әбділда",
    "Қара күз (cover) - Ержан Қайратұлы": "Saiat_Medeuov_Qara_kuz",
    "Қой күрсінбе (Cover) - Абай Бегей": "QOI, KURSINBE - Мархаба Сәби",
    "Қызыл өрік (кавер) - Abik Jeksen": "Aqylbek_Zemenei_Qyzyl_orik",
}
LIBRARY_PAIRS = [("Sadraddin_Qolymnan_usta", "Қолымнан ұста - RAMANTAY, BAKONAY"),
                 ("КешYOU - Ризамын", "Zhanar_Dugalova_Rizamyn_Turkvizyon")]


def queries() -> list[tuple[Path, str]]:
    q = [(COVERS / f"{c}.mp3", o) for c, o in PAIRS.items()]
    for a, b in LIBRARY_PAIRS:
        for x, y in ((a, b), (b, a)):
            q.append((next(p for p in LIBRARY.iterdir() if p.stem == x), y))
    return q


def rank_of(rows: list[dict], name: str) -> int | None:
    names = [r["name"] for r in rows]
    return names.index(name) + 1 if name in names else None


def summarize(rows: list[dict], key: str) -> dict:
    ranks = [r[key] for r in rows]
    n = len(ranks)
    return {"top1": sum(1 for k in ranks if k == 1) / n, "top5": sum(1 for k in ranks if k and k <= 5) / n,
            "mrr": float(np.mean([1 / k if k else 0.0 for k in ranks]))}


def main(log=print) -> dict:
    lib = m.Library.load()
    net_m = melody_net.load_model()
    idx = melody_net.MelodyIndex(net_m, lib, log=log) if net_m is not None else None
    net_v = verifier.load()
    calib = plagiarism.load_calibration(verifier.MODEL_DIR / "calibration.json")
    rows, t0 = [], time.time()
    for i, (path, orig) in enumerate(queries(), 1):
        assert orig in lib.names, f"түпнұсқа кітапханада жоқ: {orig}"
        y = m.load(str(path))
        res = m.check(lib, y, net_index=idx, n_similar=plagiarism.N_VERIFY)
        by_qmax = sorted(res["similar"], key=lambda r: -r["score"])
        r_qmax = rank_of(by_qmax, orig)
        plagiarism.assess(lib, y, res, net_v, calib, n_show=plagiarism.N_VERIFY)
        hit = next((s for s in res["similar"] if s["name"] == orig), None)
        false = [s for s in res["similar"] if s["name"] != orig and (s.get("p_copy") or 0) >= plagiarism.DECISION]
        rows.append({"query": path.stem, "original": orig, "self_match": (res["match"] or {}).get("name"),
                     "rank_qmax": r_qmax, "rank": rank_of(res["similar"], orig),
                     "p_original": None if hit is None else round(float(hit["p_copy"]), 4),
                     "top": [(s["name"], round(float(s.get("p_copy") or 0), 4)) for s in res["similar"][:3]],
                     "false_alarms": [(s["name"], round(float(s["p_copy"]), 4)) for s in false]})
        log(f"  {i}/{len(queries())} {path.stem[:40]}: орын {rows[-1]['rank']} (Qmax {r_qmax}), "
            f"p={rows[-1]['p_original']} · {time.time() - t0:.0f} с")
    found = [r for r in rows if (r["p_original"] or 0) >= plagiarism.DECISION]
    out = {"n_queries": len(rows), "library_size": len(lib.names), "decision": plagiarism.DECISION,
           "qmax": summarize(rows, "rank_qmax"), "verifier": summarize(rows, "rank"),
           "detected": len(found) / len(rows),
           "false_alarm_queries": sum(1 for r in rows if r["false_alarms"]) / len(rows),
           "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--classic", type=int, default=None, help="классикалық chroma іріктеуінің өлшемі (әдепкі SHORTLIST)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.classic:
        m.SHORTLIST = a.classic
    if a.out:
        OUT = Path(a.out)
    main(lambda s: print(s, flush=True))
