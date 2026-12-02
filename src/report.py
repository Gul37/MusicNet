"""Талдау нәтижесін жүктеп алуға арналған файлдар.

CSV — машинаға оқуға арналған бір кесте: әр 3 секунд бір жол, ал жанр, дыбыс класы, ЖИ ықтималдығы,
аспаптар және плагиат (бұл бөлік қай әннің қай секундына сәйкес) — бағандар. Бір файлға екі кесте
салынбайды: Excel-дің сүзгісі мен сұрыптауы бұзылады; трек деңгейіндегі қорытынды PDF пен тарихта.

PDF — адамға арналған есеп:
  1-бет: барлық талдаудың қорытындысы (жанр, дыбыс класы, аспаптар, түпнұсқалық, ЖИ), спектрограмма;
  2-бет: уақыт бойынша өзгеріс (жанр, ЖИ ықтималдығы, аспаптар);
  3-бет: плагиат пен ЖИ толық (ұқсас әндер кестесі, сәйкес аралықтар), әдіс және шектеулер.
"""
from __future__ import annotations

import csv
import io
import textwrap
from datetime import datetime

import librosa.display
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from . import plagiarism
from .features import CLIP_SEC, SR, SpecConfig, log_mel
from .i18n import cname, iname, ilevel, t
from .plots import GOLD, INK, MUTED, OLIVE, OLIVE_CMAP, SAND, SPEC_CMAP, WINE, WINE_CMAP, mark_hits, plt

A4 = (8.27, 11.69)


def mmss(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 60}:{sec % 60:02d}"


def fmt_p(p: float) -> str:
    """Ықтималдық пайызбен; 0 мен 100 %-ға дөңгелектенбейді (модель ешқашан толық сенімді емес)."""
    if p > 0.99:
        return ">99%"
    if p < 0.01:
        return "<1%"
    return f"{p:.0%}"


# ───────────────────────── мәтіндік қорытындылар (PDF пен сайт тарихы бірдей қолданады) ─────────────────────────
def originality_text(summ: dict | None) -> str:
    if summ is None:
        return "—"
    s = summ["status"]
    if s == "no_library":
        return t("кітапхана жоқ", "нет библиотеки", "no library")
    if s == "match":
        head = t(f"кітапханада бар: «{summ['song']}» (сол жазбаның өзі не толық көшірмесі)",
                 f"есть в библиотеке: «{summ['song']}» (та же запись или её полная копия)",
                 f"in the library: “{summ['song']}” (the same recording or a full copy)")
        rest = summ.get("others")
        return head if not rest else head + t("; басқа әндермен: ", "; с другими песнями: ", "; vs other songs: ")             + originality_text(rest)
    if s == "suspect":
        p = f" — {fmt_p(summ['p'])}" if summ.get("p") is not None else ""
        return t(f"плагиатқа күдікті: «{summ['song']}»{p}", f"подозрение на плагиат: «{summ['song']}»{p}",
                 f"possible plagiarism: “{summ['song']}”{p}")
    if summ.get("p") is not None:
        p = fmt_p(summ["p"])
        return t(f"ұқсас ән жоқ — плагиат ықтималдығы {p} (ең жақыны: «{summ['song']}»)",
                 f"похожих песен нет — вероятность плагиата {p} (ближайшая: «{summ['song']}»)",
                 f"no similar song — plagiarism probability {p} (closest: “{summ['song']}”)")
    return t("ұқсас ән жоқ", "похожих песен нет", "no similar song")


def ai_text(p: float | None) -> str:
    if p is None:
        return "—"
    verdict = t("ЖИ жасаған болуы мүмкін", "возможно, создано ИИ", "possibly AI-made") if p >= 0.5 else \
        t("адам жазғанға ұқсайды", "похоже на работу человека", "looks human-made")
    return f"{fmt_p(p)} — {verdict}"


# ───────────────────────── CSV ─────────────────────────
def _instr_at(A: dict, sec: float) -> np.ndarray | None:
    """sec (талданған бөліктің басынан) уақытын қамтитын 10 с аспап терезесінің ықтималдықтары."""
    starts = A.get("instr_starts")
    if A.get("instr_P") is None or starts is None or not len(starts):
        return None
    i = int(np.argmin([abs(s + 5.0 - sec) for s in starts]))
    return A["instr_P"][i]


def segments_csv(A: dict, genre_classes: list[str], sound_classes: list[str] | None, offset: float = 0.0) -> bytes:
    """Бір кесте: әр 3 секундтық бөліктің барлық талдауы. Excel дұрыс ашуы үшін UTF-8 BOM-мен."""
    P = A["genre_seg"]
    Pc = A.get("class_seg") if sound_classes else None
    check = A.get("check") or {}
    ai_seg = ((check.get("ai_detail") or {}).get("seg")) or []
    rows_i = [r for r in A.get("instr_rows") or [] if r["level"] != "weak"] or (A.get("instr_rows") or [])[:5]
    plag = plagiarism.segment_matches(check, len(P), CLIP_SEC)

    head = ["start_sec", "end_sec", "genre"] + [f"p_{c}" for c in genre_classes]
    if Pc is not None:
        head += ["sound_class"] + [f"p_{c}" for c in sound_classes]
    head += ["ai_prob"] if ai_seg else []
    head += [f"instr_{r['label']}" for r in rows_i]
    head += ["plagiarism_song", "plagiarism_song_sec"] if check.get("suspects") else []

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(head)
    for i, p in enumerate(P):
        row = [round(offset + i * CLIP_SEC, 2), round(offset + (i + 1) * CLIP_SEC, 2), genre_classes[int(p.argmax())]]
        row += [round(float(v), 4) for v in p]
        if Pc is not None:
            row += ([sound_classes[int(Pc[i].argmax())]] + [round(float(v), 4) for v in Pc[i]]) if i < len(Pc) \
                else [""] * (len(sound_classes) + 1)
        if ai_seg:
            row.append(round(float(ai_seg[i]), 4) if i < len(ai_seg) else "")
        if rows_i:
            pi = _instr_at(A, (i + 0.5) * CLIP_SEC)
            row += [round(float(pi[r["index"]]), 4) if pi is not None else "" for r in rows_i]
        if check.get("suspects"):
            m = plag[i]
            row += [m[0], round(m[1], 1)] if m else ["", ""]
        w.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


# ───────────────────────── PDF ─────────────────────────
def _bars(ax, names, probs, top=None, color=WINE):
    order = np.argsort(-probs)[:top] if top else np.arange(len(names))
    best = int(np.argmax(probs))
    cols = [color if i == best else SAND for i in order]
    ax.barh([names[i] for i in order], probs[order], color=cols, height=0.6)
    for j, v in enumerate(probs[order]):
        ax.text(v + 0.01, j, f"{v:.0%}", va="center", fontsize=7, color=MUTED)
    ax.set_xlim(0, 1.15)
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=7)


def _para(fig, x, y, text, width=95, size=9, color=INK, weight="normal", step=0.0165) -> float:
    """Ұзын мәтінді жолдарға бөліп жазады; келесі бос орынның y-ін қайтарады."""
    for line in textwrap.wrap(text, width):
        fig.text(x, y, line, fontsize=size, color=color, fontweight=weight)
        y -= step
    return y - step * 0.4


def _page_check(pdf, check: dict, start: float) -> None:
    """3-бет: плагиат пен ЖИ толық."""
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.955, t("Плагиат және ЖИ", "Плагиат и ИИ", "Plagiarism & AI"), fontsize=14, fontweight="bold",
             color=INK)
    y = 0.92
    summ = plagiarism.summary(check)
    y = _para(fig, 0.07, y, t("Түпнұсқалық: ", "Оригинальность: ", "Originality: ") + originality_text(summ),
              size=10.5, weight="bold", color=WINE if summ and "suspect" in (summ["status"], (summ.get("others") or {}).get("status")) else INK)
    if check.get("match"):
        m = check["match"]
        y = _para(fig, 0.07, y, t(f"Жүктелген жазба «{m['name']}» әнінің {mmss(m['offset_sec'])} секундынан басталатын "
                                  f"бөлігімен бірдей ({m['hits']} сәйкес дыбыстық белгі).",
                                  f"Запись совпадает с фрагментом песни «{m['name']}» начиная с {mmss(m['offset_sec'])} "
                                  f"({m['hits']} совпадающих меток).",
                                  f"The recording matches “{m['name']}” from {mmss(m['offset_sec'])} "
                                  f"({m['hits']} matching landmarks)."))
    for s in check.get("suspects", []):
        share = s.get("copied_fraction")
        txt = t(f"«{s['name']}»: көшірме болу ықтималдығы {fmt_p(s['p_copy'])}"
                + (f", тректің {share:.0%}-ының әуені сәйкес." if share else "."),
                f"«{s['name']}»: вероятность копии {fmt_p(s['p_copy'])}"
                + (f", совпадает мелодия {share:.0%} трека." if share else "."),
                f"“{s['name']}”: copy probability {fmt_p(s['p_copy'])}"
                + (f", {share:.0%} of the track's melody matches." if share else ".")) \
            if s.get("p_copy") is not None else f"«{s['name']}» · Qmax {s['score']:.0f}"
        y = _para(fig, 0.07, y, txt)
        parts = [c for c in s.get("copied") or [] if c["dur_sec"] >= 8]
        if parts:
            y = _para(fig, 0.09, y, t("Сәйкес аралықтар (бұл тректе → сол әнде): ",
                                      "Совпадающие фрагменты (этот трек → та песня): ",
                                      "Matching parts (this track → that song): ")
                      + "; ".join(f"{mmss(start + c['query_sec'])}–{mmss(start + c['query_sec'] + c['dur_sec'])} → "
                                  f"{mmss(c['ref_sec'])}–{mmss(c['ref_sec'] + c['dur_sec'])}" for c in parts),
                      size=8.5, color=MUTED)

    sim = check.get("similar") or []
    if sim:
        y -= 0.01
        fig.text(0.07, y, t("Әуені ең ұқсас әндер", "Самые похожие по мелодии", "Closest melodies"), fontsize=11,
                 fontweight="bold", color=INK)
        y -= 0.012
        cols = [t("Ән", "Песня", "Song"), t("Көшірме", "Копия", "Copy"), "Qmax",
                t("Бұл тректе", "В этом треке", "In this track"), t("Сол әнде", "В той песне", "In that song")]
        cells = [[textwrap.shorten(s["name"], 38, placeholder="…"),
                  "—" if s.get("p_copy") is None else fmt_p(s["p_copy"]), f"{s['score']:.0f}",
                  f"{mmss(start + s['query_sec'])}–{mmss(start + s['query_sec'] + s['span_sec'])}",
                  f"{mmss(s['ref_sec'])}–{mmss(s['ref_sec'] + s['span_sec'])}"] for s in sim]
        h = 0.02 * (len(cells) + 1)
        ax = fig.add_axes([0.07, y - h, 0.86, h])
        ax.axis("off")
        tab = ax.table(cellText=cells, colLabels=cols, loc="upper left", cellLoc="left", colLoc="left",
                       colWidths=[0.40, 0.13, 0.09, 0.19, 0.19], bbox=[0, 0, 1, 1])
        tab.auto_set_font_size(False)
        tab.set_fontsize(8)
        for (r, _), cell in tab.get_celld().items():
            cell.set_edgecolor(SAND)
            cell.set_text_props(color=INK, fontweight="bold" if r == 0 else "normal")
        y -= h + 0.025
        y = _para(fig, 0.07, y, t(f"Кітапханада {check.get('library_size', 0)} ән бар. Бұл — техникалық ұқсастық бағасы, "
                                  "плагиат туралы заңдық қорытынды емес.",
                                  f"В библиотеке {check.get('library_size', 0)} песен. Это техническая оценка сходства, "
                                  "а не юридическое заключение о плагиате.",
                                  f"The library has {check.get('library_size', 0)} songs. This is a technical similarity "
                                  "score, not a legal finding of plagiarism."), size=8, color=MUTED)

    y -= 0.015
    fig.text(0.07, y, t("ЖИ детекторы", "Детектор ИИ", "AI detector"), fontsize=11, fontweight="bold", color=INK)
    y -= 0.025
    y = _para(fig, 0.07, y, t("ЖИ ықтималдығы: ", "Вероятность ИИ: ", "AI probability: ") + ai_text(check.get("ai")),
              size=10.5, weight="bold", color=WINE if (check.get("ai") or 0) >= 0.5 else OLIVE)
    seg = (check.get("ai_detail") or {}).get("seg") or []
    if seg:
        hi = [i for i, v in enumerate(seg) if v >= 0.5]
        y = _para(fig, 0.07, y, t(f"3 секундтық {len(seg)} бөліктің {len(hi)}-і ЖИ-ге ұқсайды.",
                                  f"{len(hi)} из {len(seg)} трёхсекундных фрагментов похожи на ИИ.",
                                  f"{len(hi)} of {len(seg)} three-second pieces look AI-made."))

    y -= 0.02
    fig.text(0.07, y, t("Әдіс және шектеулер", "Метод и ограничения", "Method and limitations"), fontsize=11,
             fontweight="bold", color=INK)
    y -= 0.025
    notes = [t("Плагиат: MelodyNet (CNN) мен классикалық chroma әдісі кітапханадан әуені ең жақын әндерді бірге іріктейді, "
               "Qmax олардың қай секундта сәйкес келетінін табады, VerifierNet (CNN) Qmax бойынша үздік 50 әнді «көшірме ме?» "
               "деп бағалайды; баға validation деректерінде калибрленген ықтималдыққа айналады (тестте ECE 0,001).",
               "Плагиат: MelodyNet (CNN) и классический chroma-метод вместе отбирают самые близкие по мелодии песни, Qmax "
               "находит совпадающие секунды, VerifierNet (CNN) оценивает 50 лучших по Qmax «копия ли это»; оценка "
               "откалибрована на валидации (ECE на тесте 0,001).",
               "Plagiarism: MelodyNet (CNN) and the classical chroma method shortlist the closest melodies together, Qmax "
               "finds the matching seconds, VerifierNet (CNN) scores the top 50 by Qmax for “is it a copy?”; the score is "
               "calibrated on validation data (test ECE 0.001)."),
             t("Жүйе сол жазбаның өзгертілген нұсқасын (тон, темп, шу, кодек) жақсы табады: тестте 92 %. Басқа орындаушы "
               "басқа аранжировкада жазған каверді әлсіз табады: Covers80 тестінде 27 %. «Ұқсас ән жоқ» деген нәтиже "
               "плагиат жоқ дегенді білдірмейді.",
               "Система хорошо находит изменённую версию той же записи (тон, темп, шум, кодек): 92 % на тесте. Кавер в "
               "другой аранжировке другим исполнителем находит слабо: 27 % на Covers80. «Похожих песен нет» не означает, "
               "что плагиата нет.",
               "The system finds a modified version of the same recording well (pitch, tempo, noise, codec): 92 % on the "
               "test. It finds a cover by another artist in a different arrangement poorly: 27 % on Covers80. “No similar "
               "song” does not mean there is no plagiarism."),
             t("«Сәйкес бөлік» тек күдікті әнге беріледі: кейбір бөтен әндерде де ұзын ортақ аккорд тізбектері болады.",
               "«Совпадающая часть» даётся только для подозрительной песни: у чужих песен тоже бывают длинные общие "
               "последовательности аккордов.",
               "The matching share is given only for a suspected song: unrelated songs can share long chord sequences."),
             t("ЖИ: SpecCNN шу, MP3, жиілік кесу, тон мен жылдамдық өзгерген дыбыста да оқытылған. Тестте таза дыбыста 100 %, "
               "бұзылған дыбыста 58–86 %; жылдамдығы өзгертілген тректе ең әлсіз.",
               "ИИ: SpecCNN обучен и на искажённом звуке (шум, MP3, срез частот, тон, скорость). На тесте: чистый звук "
               "100 %, искажённый 58–86 %; слабее всего на треках с изменённой скоростью.",
               "AI: the SpecCNN was also trained on distorted audio (noise, MP3, low-pass, pitch, speed). Test: 100 % on "
               "clean audio, 58–86 % on distorted audio; weakest when the speed is changed.")]
    for n in notes:
        y = _para(fig, 0.07, y, "• " + n, size=8.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def analysis_pdf(A: dict, name: str, duration: float, start: float, end: float,
                 genre_classes: list[str], sound_classes: list[str] | None, cfg: SpecConfig,
                 mark_drums: bool = False) -> bytes:
    y = A["y16"]
    P = A["genre_seg"]
    p = P.mean(0)
    k = int(p.argmax())
    check = A.get("check")
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ── 1-бет: барлық талдаудың қорытындысы және спектрограмма ──
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.955, "MusicNet", fontsize=22, fontweight="bold", color=WINE)
        fig.text(0.07, 0.93, t("Музыкалық тректі талдау есебі", "Отчёт об анализе музыкального трека",
                               "Music track analysis report"), fontsize=11, color=INK)
        meta = [
            (t("Файл", "Файл", "File"), name),
            (t("Күні", "Дата", "Date"), datetime.now().strftime("%d.%m.%Y %H:%M")),
            (t("Ұзақтығы", "Длительность", "Duration"), f"{duration:.0f} s"),
            (t("Талданған бөлік", "Анализируемый фрагмент", "Analysed part"), f"{start:.0f}–{end:.0f} s"),
        ]
        for i, (key, val) in enumerate(meta):
            fig.text(0.07, 0.895 - i * 0.02, f"{key}:", fontsize=9, color=MUTED)
            fig.text(0.30, 0.895 - i * 0.02, val, fontsize=9, color=INK)

        lines = [(t("Жанр", "Жанр", "Genre"), f"{cname(genre_classes[k])} ({p[k]:.0%})")]
        if sound_classes and "class_seg" in A:
            pc = A["class_seg"].mean(0)
            kc = int(pc.argmax())
            lines.append((t("Дыбыс класы", "Класс звука", "Sound class"), f"{cname(sound_classes[kc])} ({pc[kc]:.0%})"))
        hits = A.get("drums") if mark_drums else None
        if hits is not None:
            lines.append((t("Соққылар", "Удары", "Hits"),
                          str(len(hits["times"])) if len(hits["times"]) else "—"))
        if A.get("instr_rows"):
            top = [r for r in A["instr_rows"] if r["level"] != "weak"][:5] or A["instr_rows"][:3]
            lines.append((t("Аспаптар", "Инструменты", "Instruments"), ", ".join(iname(r["label"]) for r in top)))
        if check is not None:
            lines.append((t("Түпнұсқалық", "Оригинальность", "Originality"),
                          textwrap.shorten(originality_text(plagiarism.summary(check)), 62, placeholder="…")))
            lines.append((t("ЖИ ықтималдығы", "Вероятность ИИ", "AI probability"), ai_text(check.get("ai"))))
        fig.text(0.07, 0.79, t("Нәтиже", "Результат", "Result"), fontsize=12, fontweight="bold", color=INK)
        for i, (key, val) in enumerate(lines):
            fig.text(0.07, 0.765 - i * 0.022, f"{key}:", fontsize=10, color=MUTED)
            fig.text(0.30, 0.765 - i * 0.022, val, fontsize=10, color=INK, fontweight="bold")

        ax = fig.add_axes([0.08, 0.43, 0.86, 0.18])
        S = log_mel(y, cfg)
        librosa.display.specshow(S * 80 - 80, sr=cfg.sr, hop_length=cfg.hop_length, x_axis="time", y_axis="mel",
                                 fmin=cfg.fmin, fmax=cfg.fmax, ax=ax, cmap=SPEC_CMAP)
        ticks = ax.get_xticks()
        ax.set_xticks(ticks, [f"{v + start:.0f}" for v in ticks])
        ax.set_xlim(0, len(y) / SR)
        if hits is not None:
            mark_hits(ax, hits, t("соққы", "удар", "hit"), len(y) / SR)
        ax.set_title(t("Log-mel спектрограмма", "Log-mel спектрограмма", "Log-mel spectrogram"), pad=12)
        ax.set_xlabel(t("Уақыт, с", "Время, с", "Time, s"), fontsize=8)
        ax.set_ylabel("Hz", fontsize=8)

        ax = fig.add_axes([0.2, 0.06, 0.3, 0.3])
        _bars(ax, [cname(c) for c in genre_classes], p, top=10)
        ax.set_title(t("Жанр ықтималдығы", "Вероятность жанра", "Genre probability"))
        if sound_classes and "class_seg" in A:
            ax = fig.add_axes([0.66, 0.18, 0.28, 0.18])
            _bars(ax, [cname(c) for c in sound_classes], A["class_seg"].mean(0), color=GOLD)
            ax.set_title(t("Дыбыс класы", "Класс звука", "Sound class"))
        pdf.savefig(fig)
        plt.close(fig)

        # ── 2-бет: уақыт бойынша өзгеріс: жанр, ЖИ, аспаптар ──
        ai_seg = np.array(((check or {}).get("ai_detail") or {}).get("seg") or [])
        if len(P) > 1 or A.get("instr_rows"):
            fig = plt.figure(figsize=A4)
            fig.text(0.07, 0.955, t("Уақыт бойынша", "Во времени", "Over time"), fontsize=14,
                     fontweight="bold", color=INK)
            ax = fig.add_axes([0.16, 0.7, 0.78, 0.21])
            ax.imshow(P.T, aspect="auto", cmap=WINE_CMAP, vmin=0, vmax=1,
                      extent=[start, start + len(P) * CLIP_SEC, len(genre_classes) - 0.5, -0.5])
            ax.set_yticks(range(len(genre_classes)), [cname(c) for c in genre_classes], fontsize=8)
            ax.set_title(t("Жанр (әр 3 секунд)", "Жанр (каждые 3 секунды)", "Genre (every 3 seconds)"))
            ax.set_xlabel(t("Уақыт, с", "Время, с", "Time, s"), fontsize=8)
            top = 0.62
            if len(ai_seg) > 1:
                ax = fig.add_axes([0.16, 0.5, 0.78, 0.09])
                xs = start + np.arange(len(ai_seg)) * CLIP_SEC
                ax.bar(xs, ai_seg, width=CLIP_SEC * 0.86, align="edge",
                       color=[WINE if v >= 0.5 else OLIVE for v in ai_seg])
                ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
                ax.set(ylim=(0, 1), xlim=(start, xs[-1] + CLIP_SEC))
                ax.set_title(t("ЖИ ықтималдығы (әр 3 секунд)", "Вероятность ИИ (каждые 3 секунды)",
                               "AI probability (every 3 seconds)"))
                ax.tick_params(labelsize=7)
                top = 0.42
            rows = A.get("instr_rows") or []
            if rows:
                h = min(0.03 * len(rows) + 0.02, 0.17)          # графиктің биіктігі аспаптар санына қарай
                ax = fig.add_axes([0.3, top - h, 0.55, h])
                ax.barh([iname(r["label"]) for r in rows][::-1], [r["mean"] for r in rows][::-1],
                        color=[{"clear": WINE, "likely": GOLD}.get(r["level"], SAND) for r in rows][::-1], height=0.6)
                for i, r in enumerate(rows[::-1]):
                    ax.text(r["mean"] + 0.01, i, f"{r['mean']:.0%} · {ilevel(r['level'])}", va="center",
                            fontsize=7, color=MUTED)
                ax.set_xlim(0, max(0.5, max(r["mean"] for r in rows) * 1.5))
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", length=0, labelsize=8)
                ax.set_title(t("Аспаптар", "Инструменты", "Instruments"))
                starts = A.get("instr_starts") or []
                if len(starts) > 1:
                    M = np.stack([A["instr_P"][:, r["index"]] for r in rows])
                    ax = fig.add_axes([0.3, max(0.04, top - 2 * h - 0.08), 0.64, h])
                    c0, c1 = start + starts[0] + 5, start + starts[-1] + 5
                    ax.imshow(M, aspect="auto", cmap=OLIVE_CMAP, vmin=0, vmax=max(0.3, float(M.max())),
                              extent=[c0 - 2.5, c1 + 2.5, len(rows) - 0.5, -0.5])
                    ax.set_yticks(range(len(rows)), [iname(r["label"]) for r in rows], fontsize=8)
                    ax.set_xlabel(t("Уақыт, с", "Время, с", "Time, s"), fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)

        # ── 3-бет: плагиат пен ЖИ толық ──
        if check is not None:
            _page_check(pdf, check, start)
        info = pdf.infodict()
        info["Title"] = f"MusicNet — {name}"
        info["Creator"] = "MusicNet"
    return buf.getvalue()
