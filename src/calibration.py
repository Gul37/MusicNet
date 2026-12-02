"""Ықтималдықты калибрлеу: модель «73 %» десе, осындай жағдайлардың шынымен ≈ 73 %-ы оң класс болуы керек.

Нейрондық желінің softmax/sigmoid шығысы әдетте тым сенімді (0 не 1-ге жақын), әсіресе таза деректе ≈ 100 %
дәлдікке жеткен модельде. Platt scaling (Platt, 1999): шығыстың логитіне бір өлшемді логистикалық регрессия
p' = σ(a · logit(p) + b) validation бөлігінде оқытылады, сонда ранг (ROC-AUC) өзгермейді, тек шкала түзеледі.
Бірнеше белгі берілсе (мыс. VerifierNet логиті + Qmax), сол логистикалық регрессия көп өлшемді болады.

Сапа өлшемі — ECE (expected calibration error, Guo et al., 2017): ықтималдықтар 10 аралыққа бөлінеді,
әр аралықта орташа болжам мен нақты оң үлестің айырмасы, аралықтағы мысалдар санымен салмақталып қосылады.
Reliability diagram — сол аралықтар бойынша «болжам ↔ нақты үлес» графигі; мінсіз калибрлеуде диагональ.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def fit_platt(X, y, C: float = 1.0) -> dict:
    """X: (N,) не (N, d) белгілер (әдетте логит), y: 0/1. Қайтарады: {"w": [...], "b": ...}.
    C — L2 регуляризация: таза деректе кластар толық бөлінсе де коэффициент шексіз өспейді."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64)
    X = X[:, None] if X.ndim == 1 else X
    lr = LogisticRegression(C=C, max_iter=2000).fit(X, np.asarray(y, dtype=int))
    return {"w": [float(v) for v in lr.coef_[0]], "b": float(lr.intercept_[0])}


def apply_platt(params: dict, X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X[:, None] if X.ndim == 1 else X
    return sigmoid(X @ np.asarray(params["w"]) + params["b"])


def reliability(p, y, bins: int = 10) -> dict:
    """ECE, Brier және reliability diagram нүктелері (тек бос емес аралықтар)."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    conf, acc, cnt, ece = [], [], [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        c, a = float(p[m].mean()), float(y[m].mean())
        conf.append(c); acc.append(a); cnt.append(int(m.sum()))
        ece += m.mean() * abs(c - a)
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2)), "n": int(len(p)),
            "bins": {"confidence": conf, "accuracy": acc, "count": cnt}}
