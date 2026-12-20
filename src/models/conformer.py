"""
EEG Conformer 主模型与去 Transformer 消融模型。

严格复刻官方开源实现 (third_party/EEG-Conformer-official/EEG-Conformer-original/conformer.py)：
- PatchEmbedding:       38,000 参数 (4.8%)  — 局部时空卷积特征提取 + 序列化
- TransformerEncoder:  118,320 参数 (15.0%) — 全局时间依赖自注意力建模
- ClassificationHead:  633,496 参数 (80.2%) — 展平 2440 维 -> 全连接四分类
- 完整 Conformer 总计: 789,816 参数
- 消融版 (w/o Transformer) 总计: 671,496 参数

输入张量形状: (Batch, 1, 22, 1000)
forward 返回二元组: (flattened_features, logits)，其中 logits 形状为 (Batch, 4)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce


class PatchEmbedding(nn.Module):
    """时空卷积模块：先沿时间轴提取局部频域特征，再跨 22 个脑电通道融合空间特征。"""

    def __init__(self, emb_size: int = 40):
        super().__init__()
        self.shallownet = nn.Sequential(
            # 时间卷积：核 (1, 25)，250 Hz 下覆盖 100 ms 局部波形
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            # 空间卷积：核 (22, 1)，将 22 个电极通道压缩为 1
            nn.Conv2d(40, 40, (22, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            # 平均池化：核 (1, 75) 步长 (1, 15)，将时间维 976 压缩为 61 个时间 token
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            # (B, 40, 1, 61) -> (B, 61, 40)
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy = energy.masked_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        res = x
        x = self.fn(x, **kwargs)
        x = x + res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size: int, expansion: int, drop_p: float):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(
        self,
        emb_size: int,
        num_heads: int = 10,
        drop_p: float = 0.5,
        forward_expansion: int = 4,
        forward_drop_p: float = 0.5,
    ):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                    nn.Dropout(drop_p),
                )
            ),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth: int, emb_size: int):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size: int, n_classes: int):
        super().__init__()
        # 保留官方代码中的 clshead 定义（官方 forward 未调用，仅保持参数量与原实现严格一致）
        self.clshead = nn.Sequential(
            Reduce("b n e -> b e", reduction="mean"),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes),
        )
        # 61 个时间 token × 40 维特征 = 2440（仅在输入窗长 1000 点时成立）
        self.fc = nn.Sequential(
            nn.Linear(2440, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: Tensor):
        x = x.contiguous().view(x.size(0), -1)
        out = self.fc(x)
        return x, out


class Conformer(nn.Sequential):
    """完整 EEG Conformer 模型（参数量：789,816）。"""

    def __init__(self, emb_size: int = 40, depth: int = 6, n_classes: int = 4):
        super().__init__(
            PatchEmbedding(emb_size),
            TransformerEncoder(depth, emb_size),
            ClassificationHead(emb_size, n_classes),
        )


class ConformerNoTransformer(nn.Sequential):
    """消融模型：移除 TransformerEncoder，保留 PatchEmbedding + ClassificationHead（参数量：671,496）。"""

    def __init__(self, emb_size: int = 40, n_classes: int = 4):
        super().__init__(
            PatchEmbedding(emb_size),
            ClassificationHead(emb_size, n_classes),
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # 直接运行本文件即可完成前向维度与参数量验收
    x = torch.randn(4, 1, 22, 1000)
    m_full = Conformer()
    m_ablation = ConformerNoTransformer()

    feat_full, logits_full = m_full(x)
    feat_abl, logits_abl = m_ablation(x)

    n_full = count_parameters(m_full)
    n_abl = count_parameters(m_ablation)
    n_patch = count_parameters(m_full[0])
    n_trans = count_parameters(m_full[1])
    n_head = count_parameters(m_full[2])

    print(f"Conformer 输出形状: features={tuple(feat_full.shape)}, logits={tuple(logits_full.shape)}")
    print(f"Ablation  输出形状: features={tuple(feat_abl.shape)}, logits={tuple(logits_abl.shape)}")
    print(f"参数量明细 -> PatchEmbedding: {n_patch:,} ({n_patch/n_full:.1%}) | "
          f"Transformer: {n_trans:,} ({n_trans/n_full:.1%}) | "
          f"ClassificationHead: {n_head:,} ({n_head/n_full:.1%})")
    print(f"总参数量   -> Conformer: {n_full:,} | Ablation: {n_abl:,}")

    assert logits_full.shape == (4, 4) and logits_abl.shape == (4, 4)
    assert n_full == 789816, f"Conformer 参数量不符: {n_full}"
    assert n_abl == 671496, f"Ablation 参数量不符: {n_abl}"
    print("[PASS] 模型维度与参数量全部严格校验通过！")
