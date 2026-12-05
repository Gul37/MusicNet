"""«Модельдер қалай жұмыс істейді» зертханасына арналған есептеулер: модельдің ішкі қабаттарынан не көрінеді.

    cnn_maps            — SpecCNN-нің әр конволюциялық блогының шығысы (белгілер картасы)
    crnn_trace          — CRNN: CNN-нен шыққан уақыт тізбегі және BiGRU-дың әр уақыт қадамындағы күйі
    transformer_attention — Transformer: CLS токенінің патчтарға зейіні (соңғы қабат) және attention rollout
    fingerprint_points  — дыбыс саусақ ізінің шыңдары мен жұптары (Shazam әдісі, src.matching.landmarks)

Барлығы бір 3 с спектрограммада (64 mel × 188 кадр) есептеледі — модельдер оқытылған кіріс.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def cnn_maps(model, spec: np.ndarray, k: int = 6) -> list[dict]:
    """SpecCNN: әр блоктан кейінгі карта. Әр қабаттан орташа белсенділігі ең жоғары k арна алынады.
    Қайтарады: [{"block", "channels", "size": (H, W), "maps": (k, H, W)}]."""
    x = torch.from_numpy(spec)[None, None].float()
    out = []
    for i, b in enumerate(model.blocks):
        x = b(x)
        fm = x[0].numpy()
        top = np.argsort(-fm.mean(axis=(1, 2)))[:k]
        out.append({"block": i + 1, "channels": fm.shape[0], "size": fm.shape[1:], "maps": fm[top]})
        if i < len(model.blocks) - 1:
            x = F.max_pool2d(x, 2)
    return out


@torch.no_grad()
def crnn_trace(model, spec: np.ndarray) -> dict:
    """CRNN: конволюциядан кейінгі тізбек (T', C) және BiGRU шығысы (T', 2·hidden), соңғы ықтималдықтар.
    step — тізбектің бір қадамы неше секундқа тең."""
    x = torch.from_numpy(spec)[None, None].float()
    for b, p in zip(model.blocks, model.pools):
        x = F.max_pool2d(b(x), p)
    seq = x.mean(dim=2).transpose(1, 2)                  # (1, T', C)
    h, _ = model.gru(seq)
    v = torch.cat([h.mean(1), h.amax(1)], dim=1)
    probs = torch.softmax(model.fc(v), 1)[0].numpy()
    return {"seq": seq[0].numpy(), "h": h[0].numpy(), "probs": probs, "step": 3.0 / seq.shape[1]}


@torch.no_grad()
def transformer_attention(model, spec: np.ndarray) -> dict:
    """SpecTransformer: әр қабаттың зейін матрицасы (бастар бойынша орташа). CLS → патчтар:
    last — соңғы қабат; rollout — барлық қабаттың көбейтіндісі (Abnar & Zuidema, 2020), қалдық байланыс ескеріледі.
    Патч торы: (n_mels / 16) × (кадрлар / 8) = 4 × 23."""
    x = torch.from_numpy(spec)[None, None].float()
    tok = model.patch(x)                                  # (1, dim, 4, 23)
    gh, gw = tok.shape[2:]
    t = tok.flatten(2).transpose(1, 2)
    t = torch.cat([model.cls.expand(1, -1, -1), t], dim=1) + model.pos[:, :gh * gw + 1]
    attns = []
    for layer in model.encoder.layers:                   # norm_first=True: x + SA(norm1(x)); x + FF(norm2(x))
        z = layer.norm1(t)
        a, w = layer.self_attn(z, z, z, need_weights=True, average_attn_weights=True)
        t = t + layer.dropout1(a)
        t = t + layer._ff_block(layer.norm2(t))
        attns.append(w[0].numpy())                       # (N+1, N+1)
    if model.encoder.norm is not None:
        t = model.encoder.norm(t)
    probs = torch.softmax(model.fc(model.norm(t[:, 0])), 1)[0].numpy()
    roll = np.eye(attns[0].shape[0])
    for a in attns:
        a = 0.5 * a + 0.5 * np.eye(len(a))
        roll = (a / a.sum(-1, keepdims=True)) @ roll
    shape = (gh, gw)
    return {"last": attns[-1][0, 1:].reshape(shape), "rollout": roll[0, 1:].reshape(shape), "probs": probs,
            "grid": shape, "layers": len(attns)}


def fingerprint_points(y22: np.ndarray, max_pairs: int = 60) -> dict:
    """Саусақ ізі: STFT шыңдары (f, t) және олардан құралған жұптардың бір бөлігі (хэштер).
    Әр жұп — (f1, f2, Δt) хэші; кітапханада бірдей хэштер бірдей уақыт ығысуымен көп кездессе — сол жазба."""
    from . import matching as m
    import librosa
    from scipy.ndimage import maximum_filter
    S = np.abs(librosa.stft(y22, n_fft=m.N_FFT, hop_length=m.HOP))[:m.F_MAX_BIN]
    D = librosa.amplitude_to_db(S + 1e-9, ref=np.max)
    peak = (maximum_filter(D, size=m.PEAK_NEIGH) == D) & (D > -60)
    f, t = np.nonzero(peak)
    a = D[f, t]
    sec = t * m.HOP // m.SR
    keep = np.zeros(len(t), bool)
    for s in np.unique(sec):
        idx = np.nonzero(sec == s)[0]
        keep[idx[np.argsort(-a[idx])[:m.PEAKS_PER_SEC]]] = True
    f, t = f[keep], t[keep]
    order = np.lexsort((f, t))
    f, t = f[order], t[order]
    pairs = []
    for i in range(len(t)):
        taken = 0
        for j in range(i + 1, len(t)):
            dt = t[j] - t[i]
            if dt > m.DT_MAX:
                break
            if dt < 1 or abs(int(f[j]) - int(f[i])) > m.DF_MAX:
                continue
            pairs.append((i, j))
            taken += 1
            if taken >= m.FAN_OUT:
                break
    step = max(len(pairs) // max_pairs, 1)
    hashes, _ = m.landmarks(y22)
    return {"D": D, "f": f, "t": t, "pairs": pairs[::step], "n_pairs": len(pairs), "n_hashes": len(hashes),
            "hz_per_bin": m.SR / m.N_FFT, "sec_per_frame": m.HOP / m.SR}
