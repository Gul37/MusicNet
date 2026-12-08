"""Сайттағы барлық matplotlib графиктері бір стильде.

Түстер .streamlit/config.toml тақырыбымен бірдей: кремді «қағаз» фон, бордо (негізгі түс),
алтын (екінші түс), зәйтүн (дұрыс жауап). Спектрограммалар үшін magma картасы қалды:
оның күлгін-қызғылт сары реңі осы палитрамен үйлеседі.
"""
from __future__ import annotations

import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .features import SpecConfig  # noqa: E402
from .i18n import cname, iname, t  # noqa: E402

INK = "#2A2321"
PAPER = "#FBF8F3"
WINE = "#8C2F39"
GOLD = "#C98B2E"
SAND = "#DDD2C3"
OLIVE = "#5E7D4E"
MUTED = "#7D7068"
TEAL = "#3AAFA9"

SPEC_CMAP = "magma"
WINE_CMAP = LinearSegmentedColormap.from_list("wine", [PAPER, "#EBCFC4", WINE, "#4A1820"])
GOLD_CMAP = LinearSegmentedColormap.from_list("gold", [PAPER, "#EED9B0", GOLD, "#6B4A12"])
OLIVE_CMAP = LinearSegmentedColormap.from_list("olive", [PAPER, "#CEDAC2", OLIVE, "#2F4327"])
# Grad-CAM: әлсіз аймақтар мөлдір, күшті аймақтар көгілдір — спектрограмма астынан көрініп тұрады.
CAM_CMAP = LinearSegmentedColormap.from_list("cam", [(0.23, 0.69, 0.66, 0.0), (0.23, 0.69, 0.66, 0.15),
                                                     (0.23, 0.69, 0.66, 0.8)])

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SAND,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.labelsize": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
})


def _dB() -> str:
    return t("дБ", "дБ", "dB")


def _time() -> str:
    return t("Уақыт, с", "Время, с", "Time, s")


def fig_wave(y, sr, h=1.6, w=10):
    fig, ax = plt.subplots(figsize=(w, h))
    librosa.display.waveshow(y, sr=sr, ax=ax, color=WINE, alpha=0.85)
    ax.set(xlabel=_time(), ylabel=t("Амплитуда", "Амплитуда", "Amplitude"))
    fig.tight_layout()
    return fig


def mark_hits(ax, hits: dict, label: str, duration: float) -> None:
    """Соққыларды спектрограммаға белгілеу: жоғарғы шетте үшбұрыштар, жіңішке сызықтар
    және ең күшті соққыға көрсеткі."""
    times, strength = hits["times"], hits["strength"]
    if len(times) == 0:
        return
    xaxis = ax.get_xaxis_transform()  # x — секунд, y — осьтің үлесі (0..1)
    # бір дюймге 3-тен көп соққы келсе, сызықтар суретті жауып қалады — тек үшбұрыштар қалады
    dense = len(times) > 3 * ax.figure.get_figwidth()
    if not dense:
        ax.vlines(times, 0, 1, transform=xaxis, colors=TEAL, linewidth=0.9, alpha=0.65, linestyles=(0, (3, 2)))
    ax.scatter(times, np.full(len(times), 1.03), transform=xaxis, marker="v", s=12 + 22 * strength,
               color=TEAL, linewidths=0, clip_on=False, zorder=5)
    i = int(np.argmax(strength))
    left = times[i] > 0.7 * duration
    ax.annotate(label, xy=(times[i], 1.0), xycoords=xaxis,
                xytext=(times[i] + (-0.05 if left else 0.05) * duration, 0.72), textcoords=xaxis,
                ha="right" if left else "left", va="center", fontsize=8, color="white", zorder=6,
                bbox=dict(boxstyle="round,pad=0.3", fc=INK, ec=TEAL, lw=0.8, alpha=0.9),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, shrinkA=0, shrinkB=3))


def fig_spec(S, cfg: SpecConfig, kind="mel", cam=None, title="", h=3.0, w=8, colorbar=True, hits=None):
    fig, ax = plt.subplots(figsize=(w, h))
    common = dict(sr=cfg.sr, hop_length=cfg.hop_length, x_axis="time", ax=ax, cmap=SPEC_CMAP)
    if kind == "mel":
        img = librosa.display.specshow(S * 80 - 80, y_axis="mel", fmin=cfg.fmin, fmax=cfg.fmax, **common)
    else:
        img = librosa.display.specshow(S, y_axis="hz", **common)
    if cam is not None:
        ext = [0, S.shape[1] * cfg.hop_length / cfg.sr, *ax.get_ylim()]
        ax.imshow(cam, origin="lower", aspect="auto", extent=ext, cmap=CAM_CMAP, vmin=0, vmax=1)
    if colorbar:
        cb = fig.colorbar(img, ax=ax, format=f"%+.0f {_dB()}", pad=0.01)
        cb.outline.set_visible(False)
    if hits is not None:
        mark_hits(ax, hits, t("соққы", "удар", "hit"), S.shape[1] * cfg.hop_length / cfg.sr)
        title_pad = 12
    else:
        title_pad = 6
    ax.set_title(title, pad=title_pad)
    ax.set_xlabel(_time())
    ax.set_ylabel(t("Жиілік, Гц", "Частота, Гц", "Frequency, Hz"))
    fig.tight_layout()
    return fig


def fig_probs(names, probs, true=None, top=None, w=5):
    order = np.argsort(-probs)[:top] if top else np.arange(len(names))
    best = int(np.argmax(probs))
    cols = [WINE if i == best else SAND for i in order]
    if true is not None and true in order:
        cols[list(order).index(true)] = OLIVE
    fig, ax = plt.subplots(figsize=(w, 0.32 * len(order) + 0.8))
    ax.barh([names[i] for i in order], probs[order], color=cols, height=0.62)
    for i, v in enumerate(probs[order]):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, 1.1)
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(t("Ықтималдық", "Вероятность", "Probability"))
    fig.tight_layout()
    return fig


def fig_compare_probs(names, pa, pb, label_a, label_b, w=8):
    """Екі тректің ықтималдықтарын қатар көрсету."""
    order = np.argsort(-(pa + pb))
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(w, 0.42 * len(order) + 1.0))
    ax.barh(y - 0.2, pa[order], height=0.38, color=WINE, label=label_a)
    ax.barh(y + 0.2, pb[order], height=0.38, color=GOLD, label=label_b)
    ax.set_yticks(y, [names[i] for i in order])
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(t("Ықтималдық", "Вероятность", "Probability"))
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def fig_timeline(names, P, step_sec, title="", cmap=WINE_CMAP, vmax=1.0, offset=0.0):
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(names) + 1.0))
    ax.imshow(P.T, aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
              extent=[offset, offset + P.shape[0] * step_sec, len(names) - 0.5, -0.5])
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(_time())
    ax.set_title(title)
    fig.tight_layout()
    return fig


LEVEL_COLORS = {"clear": WINE, "likely": GOLD, "weak": SAND}


def fig_instruments(rows, level_name):
    fig, ax = plt.subplots(figsize=(5.2, 0.38 * len(rows) + 0.8))
    ax.barh([iname(r["label"]) for r in rows][::-1], [r["mean"] for r in rows][::-1],
            color=[LEVEL_COLORS[r["level"]] for r in rows][::-1], height=0.62)
    for i, r in enumerate(rows[::-1]):
        ax.text(r["mean"] + 0.01, i, f"{r['mean']:.0%} · {level_name(r['level'])}", va="center", fontsize=8,
                color=MUTED)
    ax.set_xlim(0, max(0.5, max(r["mean"] for r in rows) * 1.5))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(t("Ықтималдық (терезелер бойынша орташа)", "Вероятность (среднее по окнам)",
                    "Probability (mean over windows)"))
    fig.tight_layout()
    return fig


def fig_instr_timeline(rows, P, starts, win=10.0, offset=0.0):
    M = np.stack([P[:, r["index"]] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 0.34 * len(rows) + 1.0))
    c0, c1 = offset + starts[0] + win / 2, offset + starts[-1] + win / 2
    ax.imshow(M, aspect="auto", cmap=OLIVE_CMAP, vmin=0, vmax=max(0.3, float(M.max())),
              extent=[c0 - 2.5, c1 + 2.5, len(rows) - 0.5, -0.5])
    ax.set_yticks(range(len(rows)), [iname(r["label"]) for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(t("Уақыт, с (10 с терезенің ортасы)", "Время, с (центр 10-секундного окна)",
                    "Time, s (centre of a 10 s window)"))
    fig.tight_layout()
    return fig


def fig_confusion(cm, classes, title=""):
    cm = np.array(cm)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    labels = [cname(c) for c in classes]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(cmn, cmap=WINE_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else INK)
    ax.set(xlabel=t("Болжам", "Предсказание", "Predicted"), ylabel=t("Шын класс", "Истинный класс", "True class"))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_confusions(cms: dict[str, list], classes, title=""):
    """Бірнеше модельдің шатасу матрицасы қатар (қатарлар бойынша нормаланған, сандар — тректер)."""
    n = len(cms)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), squeeze=False)
    labels = [cname(c) for c in classes]
    for ax, (name, cm) in zip(axes.flat, cms.items()):
        cm = np.array(cm)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap=WINE_CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else INK)
        ax.set_title(f"{name} · {np.trace(cm) / max(cm.sum(), 1):.1%}")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_arch_diagram(rows: list[tuple[str, str, list[str], str]]):
    """Архитектуралар сызбасы: әр жол — (атауы, түрі, қабаттар тізбегі, нәтижесі). Қабаттар солдан оңға."""
    from matplotlib.patches import FancyBboxPatch
    n_max = max(len(r[2]) for r in rows) + 1
    fig, ax = plt.subplots(figsize=(13, 1.55 * len(rows) + 0.3))
    ax.set_xlim(0, 2.3 + 2.15 * n_max)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.axis("off")
    palette = [WINE, GOLD, OLIVE, TEAL]
    for i, (name, kind, blocks, out) in enumerate(rows):
        y = len(rows) - 1 - i
        col = palette[i % len(palette)]
        ax.text(0.05, y + 0.12, name, fontsize=11, fontweight="bold", color=col, va="center")
        ax.text(0.05, y - 0.22, kind, fontsize=7.5, color=MUTED, va="center")
        x = 2.3
        for j, b in enumerate(blocks + [out]):
            last = j == len(blocks)
            box = FancyBboxPatch((x, y - 0.32), 1.85, 0.64, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 fc=col if last else PAPER, ec=col, lw=1.3)
            ax.add_patch(box)
            ax.text(x + 0.925, y, b, ha="center", va="center", fontsize=7.2, wrap=True,
                    color="white" if last else INK)
            if not last:
                ax.annotate("", xy=(x + 2.15, y), xytext=(x + 1.87, y),
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0))
            x += 2.15
    fig.tight_layout()
    return fig


def fig_curves(hist):
    ep = [r["epoch"] for r in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(ep, [r["train_loss"] for r in hist], color=WINE, label="train")
    ax[0].plot(ep, [r["val_loss"] for r in hist], color=GOLD, label="val")
    ax[0].set(title=t("Шығын (loss)", "Потери (loss)", "Loss"), xlabel=t("Эпоха", "Эпоха", "Epoch"))
    ax[0].legend()
    ax[1].plot(ep, [r["train_acc"] for r in hist], color=WINE, label="train acc")
    ax[1].plot(ep, [r["val_acc"] for r in hist], color=GOLD, label=t("val acc (сегмент)", "val acc (сегмент)",
                                                                    "val acc (segment)"))
    if "val_track_acc" in hist[0]:
        ax[1].plot(ep, [r["val_track_acc"] for r in hist], color=OLIVE, label=t("val acc (трек)", "val acc (трек)",
                                                                                "val acc (track)"))
    ax[1].set(title=t("Дәлдік", "Точность", "Accuracy"), xlabel=t("Эпоха", "Эпоха", "Epoch"), ylim=(0, 1))
    ax[1].legend()
    fig.tight_layout()
    return fig


def fig_ai_timeline(p_ai: np.ndarray, step_sec: float = 3.0, offset: float = 0.0, thr: float = 0.5):
    """Әр 3 с сегменттің ЖИ ықтималдығы: шектен жоғары бағандар бордо, төмендері зәйтүн."""
    x = offset + np.arange(len(p_ai)) * step_sec
    fig, ax = plt.subplots(figsize=(10, 2.0))
    ax.bar(x, p_ai, width=step_sec * 0.86, align="edge", color=[WINE if v >= thr else OLIVE for v in p_ai])
    ax.axhline(thr, color=MUTED, lw=0.8, ls="--")
    ax.set(ylim=(0, 1), xlim=(offset, x[-1] + step_sec), xlabel=_time(),
           ylabel=t("ЖИ ықтималдығы", "Вероятность ИИ", "AI probability"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    return fig


def fig_kobyz_timeline(p: np.ndarray, starts: list[float], win_sec: float = 10.0, offset: float = 0.0, thr: float = 0.5):
    """Әр 10 с терезедегі қобыз ықтималдығы (5 с қадам): шектен жоғары — бордо. Терезе ортасында көрсетіледі."""
    hop = starts[1] - starts[0] if len(starts) > 1 else win_sec
    x = offset + np.asarray(starts) + (win_sec - hop) / 2
    fig, ax = plt.subplots(figsize=(10, 2.0))
    ax.bar(x, p, width=hop * 0.86, align="edge", color=[WINE if v >= thr else OLIVE for v in p])
    ax.axhline(thr, color=MUTED, lw=0.8, ls="--")
    ax.set(ylim=(0, 1), xlim=(offset, x[-1] + hop), xlabel=_time(),
           ylabel=t("Қобыз", "Кобыз", "Kobyz"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    return fig


def fig_reliability(curves: dict[str, dict], title=""):
    """Reliability diagram: әр қисық — calibration.reliability() нәтижесі. Диагональ — мінсіз калибрлеу."""
    palette = [MUTED, WINE, GOLD, OLIVE]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=SAND, lw=1.2, ls="--")
    for (name, r), col in zip(curves.items(), palette * 2):
        b = r["bins"]
        ax.plot(b["confidence"], b["accuracy"], "o-", color=col, ms=4, lw=1.6, label=f"{name} · ECE {r['ece']:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=t("Болжанған ықтималдық", "Предсказанная вероятность", "Predicted probability"),
           ylabel=t("Нақты оң үлес", "Фактическая доля", "Observed frequency"))
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def fig_robustness(rows: dict[str, dict[str, float]], unseen=(), title=""):
    """rows: {бұзылу: {модель: дәлдік}} → топтастырылған бағандар. unseen — оқытуда болмаған бұзылулар."""
    names = list(rows)
    models = list(next(iter(rows.values())))
    palette = [SAND, WINE, GOLD, OLIVE]
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for k, (mname, col) in enumerate(zip(models, palette)):
        v = [rows[n][mname] for n in names]
        ax.bar(np.arange(len(names)) + (k - (len(models) - 1) / 2) * w, v, width=w * 0.92, color=col, label=mname)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(names)), [n + (" *" if n in unseen else "") for n in names])
    ax.set(ylim=(0, 1.05), ylabel=t("Дәлдік (трек)", "Точность (трек)", "Accuracy (track)"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models))
    fig.tight_layout()
    return fig


def fig_cam_profile(mel_hz, profiles: dict[str, list[float]], high_hz: float = 4000.0, title=""):
    """Grad-CAM назарының жиілік профилі (уақыт бойынша орташа, қосындысы 1)."""
    palette = [MUTED, WINE, GOLD, OLIVE]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    for (name, p), col in zip(profiles.items(), palette):
        ax.plot(mel_hz, p, color=col, lw=1.8, label=name)
    ax.axvspan(high_hz, mel_hz[-1], color=SAND, alpha=0.35, lw=0)
    ax.set(xscale="log", xlabel=t("Жиілік, Гц", "Частота, Гц", "Frequency, Hz"),
           ylabel=t("Назар үлесі", "Доля внимания", "Attention share"))
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def fig_runs_curves(runs: dict[str, list[dict]], key="val_f1"):
    """Бірнеше оқыту нұсқасының валидациялық қисықтары бір графикте."""
    palette = [WINE, GOLD, OLIVE, TEAL, MUTED, "#3D5A80"]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for (name, hist), col in zip(runs.items(), palette * 3):
        ax.plot([r["epoch"] for r in hist], [r.get(key, np.nan) for r in hist], color=col, label=name)
    ax.set(xlabel=t("Эпоха", "Эпоха", "Epoch"), ylabel=key, ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    return fig


# ───────────────────────── «Модельдер қалай жұмыс істейді» зертханасы ─────────────────────────
def fig_feature_maps(layers: list[dict]):
    """SpecCNN блоктарының белгілер карталары: жол — блок, баған — ең белсенді арналар."""
    k = max(len(l["maps"]) for l in layers)
    fig, axes = plt.subplots(len(layers), k, figsize=(1.55 * k, 1.05 * len(layers) + 0.3), squeeze=False)
    for r, l in enumerate(layers):
        for c in range(k):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c < len(l["maps"]):
                ax.imshow(l["maps"][c], origin="lower", aspect="auto", cmap=SPEC_CMAP)
        h, w = l["size"]
        axes[r, 0].set_ylabel(t(f"{l['block']}-блок\n{h}×{w}", f"Блок {l['block']}\n{h}×{w}",
                                f"Block {l['block']}\n{h}×{w}"), fontsize=8, rotation=0, ha="right", va="center")
    fig.tight_layout(pad=0.3)
    return fig


def fig_sequence(mat: np.ndarray, step: float, title: str, ylabel: str, cmap=WINE_CMAP):
    """(T, C) тізбегі: көлденеңінен уақыт, тігінен белгі нөмірі."""
    fig, ax = plt.subplots(figsize=(9, 2.3))
    m = mat.T
    ax.imshow(m, origin="lower", aspect="auto", cmap=cmap, extent=[0, step * mat.shape[0], 0, m.shape[0]],
              interpolation="nearest")
    ax.set(xlabel=_time(), ylabel=ylabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_attention(spec: np.ndarray, att: np.ndarray, title: str, sec: float = 3.0):
    """Спектрограмма + патч торы + CLS зейіні (ашық аймақ — модель көбірек «қараған» патчтар)."""
    gh, gw = att.shape
    a = (att - att.min()) / (att.max() - att.min() + 1e-9)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.imshow(spec, origin="lower", aspect="auto", cmap="gray_r", extent=[0, sec, 0, spec.shape[0]])
    ax.imshow(a, origin="lower", aspect="auto", cmap=CAM_CMAP, extent=[0, sec * gw * 8 / spec.shape[1], 0, gh * 16],
              vmin=0, vmax=1, interpolation="nearest")
    for i in range(1, gw):
        ax.axvline(sec * i * 8 / spec.shape[1], color=SAND, lw=0.4)
    for j in range(1, gh):
        ax.axhline(j * 16, color=SAND, lw=0.4)
    ax.set(xlabel=_time(), ylabel=t("Mel жолағы", "Mel-полоса", "Mel band"))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_constellation(fp: dict, title: str):
    """Саусақ ізі: спектрограмма, шыңдар (нүктелер) және олардан құралған жұптар (сызықтар)."""
    D, sf, hz = fp["D"], fp["sec_per_frame"], fp["hz_per_bin"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.imshow(D, origin="lower", aspect="auto", cmap="gray_r", extent=[0, D.shape[1] * sf, 0, D.shape[0] * hz],
              vmin=-60, vmax=0)
    f, tt = fp["f"], fp["t"]
    for i, j in fp["pairs"]:
        ax.plot([tt[i] * sf, tt[j] * sf], [f[i] * hz, f[j] * hz], color=GOLD, lw=0.7, alpha=0.8)
    ax.scatter(tt * sf, f * hz, s=9, color=WINE, zorder=3)
    ax.set(xlabel=_time(), ylabel=t("Жиілік, Гц", "Частота, Гц", "Frequency, Hz"))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_chroma(C: np.ndarray, sec_per_frame: float, title: str):
    """Хрома: 12 нота бойынша энергия — әуен мен гармония, тембрге тәуелсіз."""
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.imshow(C, origin="lower", aspect="auto", cmap=GOLD_CMAP, extent=[0, C.shape[1] * sec_per_frame, -0.5, 11.5],
              interpolation="nearest")
    ax.set_yticks(range(12), ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])
    ax.set(xlabel=_time())
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_vector(v: np.ndarray, title: str):
    """Ұзын векторды (embedding) бір жолақ ретінде көрсету."""
    fig, ax = plt.subplots(figsize=(9, 0.9))
    ax.imshow(v[None], aspect="auto", cmap="RdBu_r", vmin=-np.abs(v).max(), vmax=np.abs(v).max())
    ax.set_yticks([])
    ax.set_xlabel(t(f"{len(v)} сан", f"{len(v)} чисел", f"{len(v)} numbers"))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_alignment(B: np.ndarray, frame_sec: float, parts: list[tuple[float, float, float]], ref_name: str, title: str):
    """Плагиатты қатар салыстыру: cross-recurrence матрицасы (тігінен — жүктелген трек, көлденеңінен — кітапхана
    әні). Диагональ сызық — екі әнде бір әуен бір ретпен қайталанады; жақтаулар — сәйкес бөліктер."""
    from matplotlib.patches import Rectangle
    from scipy.ndimage import maximum_filter
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(maximum_filter(B, size=2), origin="lower", aspect="auto", cmap=WINE_CMAP, interpolation="nearest",
              extent=[0, B.shape[1] * frame_sec, 0, B.shape[0] * frame_sec])
    for q0, r0, d in parts:
        ax.add_patch(Rectangle((r0, q0), d, d, fill=False, ec=GOLD, lw=1.8))
        ax.plot([r0, r0 + d], [q0, q0 + d], color=GOLD, lw=1, ls="--")
    ax.set(xlabel=t(f"«{ref_name[:40]}», с", f"«{ref_name[:40]}», с", f"“{ref_name[:40]}”, s"),
           ylabel=t("Жүктелген трек, с", "Загруженный трек, с", "Uploaded track, s"))
    ax.set_title(title)
    fig.tight_layout()
    return fig
