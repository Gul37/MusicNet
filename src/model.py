"""Log-mel спектрограммаларды жіктейтін шағын CNN."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class SpecCNN(nn.Module):
    """4 конволюциялық блок + глобал пулинг + толық байланысты қабат.

    Кіріс: (B, 1, n_mels, T). Шығыс: (B, n_classes) логиттер.
    """

    def __init__(self, n_classes: int, widths=(16, 32, 64, 96), dropout: float = 0.3):
        super().__init__()
        chans = (1,) + tuple(widths)
        self.blocks = nn.ModuleList(ConvBlock(chans[i], chans[i + 1]) for i in range(len(widths)))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], n_classes)

    def features(self, x):
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i < len(self.blocks) - 1:
                x = F.max_pool2d(x, 2)
        return x  # соңғы конволюциялық карта (Grad-CAM үшін)

    def head(self, fmap):
        v = fmap.mean(dim=(2, 3))
        return self.fc(self.drop(v))

    def forward(self, x):
        return self.head(self.features(x))


class CRNN(nn.Module):
    """CNN + екі бағытты GRU (Choi et al., 2017): конволюция жергілікті тембрді, GRU уақыттағы ретті үйренеді.

    Кіріс: (B, 1, n_mels, T). Үш ConvBlock жиілік осін 64 → 8-ге қысады, уақыт осін 4 есе қысқартады;
    жиілік бойынша орташа алынған (B, T/4, C) тізбегі BiGRU-ға беріледі, шығыстары уақыт бойынша
    орташа және максимум арқылы біріктіріледі.
    """

    def __init__(self, n_classes: int, widths=(32, 64, 128), hidden: int = 96, dropout: float = 0.3):
        super().__init__()
        chans = (1,) + tuple(widths)
        self.blocks = nn.ModuleList(ConvBlock(chans[i], chans[i + 1]) for i in range(len(widths)))
        self.pools = [(2, 2), (2, 2), (2, 1)]
        self.gru = nn.GRU(widths[-1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * hidden, n_classes)

    def forward(self, x):
        for b, p in zip(self.blocks, self.pools):
            x = F.max_pool2d(b(x), p)
        x = x.mean(dim=2).transpose(1, 2)                  # (B, T', C)
        h, _ = self.gru(x)                                 # (B, T', 2·hidden)
        v = torch.cat([h.mean(1), h.amax(1)], dim=1)
        return self.fc(self.drop(v))


class SpecTransformer(nn.Module):
    """Шағын спектрограмма-трансформер (AST идеясы, Gong et al., 2021), нөлден оқытылады.

    Спектрограмма 16 × 8 патчтарға бөлініп (64 mel → 4, 188 кадр → 23), сызықтық проекциямен d өлшемді
    токендерге айналады; CLS токені мен оқытылатын позициялық векторлар қосылады; L қабатты
    Transformer-encoder (көп басты өзіндік зейін) → CLS → толық байланысты қабат.
    """

    def __init__(self, n_classes: int, n_mels: int = 64, n_frames: int = 188, patch=(16, 8),
                 dim: int = 128, depth: int = 4, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.patch = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        n_tok = (n_mels // patch[0]) * (n_frames // patch[1])
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)       # (B, N, dim)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)
        t = self.encoder(t + self.pos[:, :t.shape[1]])
        return self.fc(self.norm(t[:, 0]))


ARCHS = ("speccnn", "crnn", "transformer")


def build_model(arch: str, n_classes: int, widths=(32, 64, 128, 128)) -> nn.Module:
    if arch == "speccnn":
        return SpecCNN(n_classes, widths=widths)
    if arch == "crnn":
        return CRNN(n_classes)
    if arch == "transformer":
        return SpecTransformer(n_classes)
    raise ValueError(f"Белгісіз архитектура: {arch}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
