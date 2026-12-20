"""
EEGNet-8,2 轻量级纯卷积对照模型（按 Lawhern et al., 2018 原文实现）。

输入张量形状: (Batch, 1, 22, 1000)
forward 返回二元组: (flattened_features, logits)，与 Conformer 接口保持完全一致，便于 train.py 统一调度。
"""

import torch
import torch.nn as nn
from torch import Tensor


class EEGNet(nn.Module):
    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 22,
        n_samples: int = 1000,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        # Block 1: 时间卷积 + 深度空间卷积
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout_rate),
        )
        # Block 2: 可分离卷积（深度卷积 + 逐点卷积）
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate),
        )
        # 自动推算展平维度，避免手算出错
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat_dim = self.block2(self.block1(dummy)).view(1, -1).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x: Tensor):
        x = self.block1(x)
        x = self.block2(x)
        feat = x.flatten(start_dim=1)
        logits = self.classifier(feat)
        return feat, logits


if __name__ == "__main__":
    x = torch.randn(4, 1, 22, 1000)
    m = EEGNet()
    feat, logits = m(x)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"EEGNet 输出形状: features={tuple(feat.shape)}, logits={tuple(logits.shape)}")
    print(f"EEGNet 总参数量: {n_params:,}")
    assert logits.shape == (4, 4)
    print("[PASS] EEGNet 校验通过！")
