"""
EEG Conformer 原版实验复现脚本（BCI Competition IV Dataset 2a）

严格基于官方仓库代码：
    third_party/EEG-Conformer-official/EEG-Conformer-original/conformer.py

【核心算法 100% 保持原版一致】
- 网络结构：PatchEmbedding(emb_size=40) + TransformerEncoder(depth=6, heads=10) + ClassificationHead(2440->256->32->4)
- 数据使用：全部 288 条 Session T 训练（不划验证集），全部 288 条 Session E 每轮测试
- 标准化  ：按全量 Session T 的全局均值与标准差对 T 和 E 进行 Z-score 标准化
- 数据增强：原版 S&R（Segmentation & Reconstruction，每试次切 8 段 × 125 点，同类随机拼接，每 batch 生成 72 条）
- 优化超参：Adam(lr=0.0002, betas=(0.5, 0.999)), batch_size=72, n_epochs=2000, CrossEntropyLoss
- 指标口径：原版 bestAcc（2000 轮中在测试集 E 上的最大值）与 averAcc（2000 轮平均），并额外记录 lastAcc（末轮）

【最小本地工程适配（不改变任何算法逻辑）】
1. 移除官方脚本顶部未使用的 torchsummary / torchvision / vgg19 导入；
2. 数据源对接本地预处理产物 data/processed/A0x{T,E}_{X,y}.npy（同款 cheby2(6, 60, [4, 40]) 滤波）；
3. 支持 --subjects / --epochs / --seed / 断点续跑（已完成被试自动跳过）；
4. 完整留痕：保存逐轮 metrics.csv、summary.json、2000 轮训练曲线图与 9 被试汇总表。
"""

import argparse
import csv
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce
from sklearn.metrics import cohen_kappa_score, f1_score
from torch import Tensor
from torch.backends import cudnn

cudnn.benchmark = False
cudnn.deterministic = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# 以下模型定义 100% 源自官方 conformer.py (lines 68-212)，未做任何结构改动
# ============================================================================

class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        super().__init__()

        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (22, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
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
            energy.mask_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav ", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(
        self,
        emb_size,
        num_heads=10,
        drop_p=0.5,
        forward_expansion=4,
        forward_drop_p=0.5,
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
                    FeedForwardBlock(
                        emb_size, expansion=forward_expansion, drop_p=forward_drop_p
                    ),
                    nn.Dropout(drop_p),
                )
            ),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size, n_classes):
        super().__init__()

        self.clshead = nn.Sequential(
            Reduce("b n e -> b e", reduction="mean"),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes),
        )
        self.fc = nn.Sequential(
            nn.Linear(2440, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, 4),
        )

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        out = self.fc(x)
        return x, out


class Conformer(nn.Sequential):
    def __init__(self, emb_size=40, depth=6, n_classes=4, **kwargs):
        super().__init__(
            PatchEmbedding(emb_size),
            TransformerEncoder(depth, emb_size),
            ClassificationHead(emb_size, n_classes),
        )


# ============================================================================
# 官方 ExP 训练器（100% 保留官方算法，增加完整留痕与断点续跑支持）
# ============================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class OfficialExP:
    def __init__(
        self,
        nsub: int,
        data_dir: Path,
        out_dir: Path,
        n_epochs: int = 2000,
        batch_size: int = 72,
        lr: float = 0.0002,
        device: torch.device = None,
    ):
        self.nSub = nsub
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.c_dim = 4
        self.lr = lr
        self.b1 = 0.5
        self.b2 = 0.999
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.criterion_cls = nn.CrossEntropyLoss().to(self.device)
        self.model = Conformer().to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def interaug(self, timg: np.ndarray, label: np.ndarray):
        """官方 S&R 数据增强（与 conformer.py lines 246-273 完全一致，采用 float32 避免 Windows 内存碎片）"""
        aug_data = []
        aug_label = []
        per_cls = int(self.batch_size / 4)
        for cls4aug in range(4):
            cls_idx = np.where(label == cls4aug)[0]
            tmp_data = timg[cls_idx]
            tmp_label = label[cls_idx]

            tmp_aug_data = np.zeros((per_cls, 1, 22, 1000), dtype=np.float32)
            for ri in range(per_cls):
                for rj in range(8):
                    rand_idx = np.random.randint(0, tmp_data.shape[0], 8)
                    tmp_aug_data[ri, :, :, rj * 125 : (rj + 1) * 125] = tmp_data[
                        rand_idx[rj], :, :, rj * 125 : (rj + 1) * 125
                    ]

            aug_data.append(tmp_aug_data)
            aug_label.append(tmp_label[:per_cls])

        aug_data = np.concatenate(aug_data, axis=0)
        aug_label = np.concatenate(aug_label, axis=0)
        aug_shuffle = np.random.permutation(len(aug_data))
        aug_data = aug_data[aug_shuffle]
        aug_label = aug_label[aug_shuffle]

        aug_data_t = torch.from_numpy(aug_data).to(self.device, dtype=torch.float32)
        aug_label_t = torch.from_numpy(aug_label).to(self.device, dtype=torch.long)
        return aug_data_t, aug_label_t

    def get_source_data(self):
        """
        加载本地预处理好的 A0xT / A0xE（已做官方同款 cheby2(6,60,[4,40]) 滤波），
        并严格执行官方 conformer.py lines 288-315 的全量 Session T 打乱与全局标准化。
        """
        x_train = np.load(self.data_dir / f"A{self.nSub:02d}T_X.npy").astype(np.float32)
        y_train = np.load(self.data_dir / f"A{self.nSub:02d}T_y.npy").astype(np.int64)
        x_test = np.load(self.data_dir / f"A{self.nSub:02d}E_X.npy").astype(np.float32)
        y_test = np.load(self.data_dir / f"A{self.nSub:02d}E_y.npy").astype(np.int64)

        # (288, 22, 1000) -> (288, 1, 22, 1000)
        x_train = np.expand_dims(x_train, axis=1)
        x_test = np.expand_dims(x_test, axis=1)

        shuffle_num = np.random.permutation(len(x_train))
        self.allData = x_train[shuffle_num]
        self.allLabel = y_train[shuffle_num]

        self.testData = x_test
        self.testLabel = y_test

        # 官方全局标准化（仅用 Session T 统计量）
        target_mean = np.mean(self.allData)
        target_std = np.std(self.allData)
        self.allData = ((self.allData - target_mean) / target_std).astype(np.float32)
        self.testData = ((self.testData - target_mean) / target_std).astype(np.float32)

        return self.allData, self.allLabel, self.testData, self.testLabel

    def train(self, seed_n: int, print_every: int = 100):
        img_np, label_np, test_np, test_label_np = self.get_source_data()

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(img_np), torch.from_numpy(label_np)
        )
        dataloader = torch.utils.data.DataLoader(
            dataset=dataset, batch_size=self.batch_size, shuffle=True
        )

        test_data = torch.from_numpy(test_np).to(self.device, dtype=torch.float32)
        test_label = torch.from_numpy(test_label_np).to(self.device, dtype=torch.long)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, betas=(self.b1, self.b2)
        )

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        best_acc = 0.0
        best_epoch = 0
        aver_acc_sum = 0.0
        best_preds = None
        last_preds = None

        metrics_path = self.out_dir / "metrics.csv"
        official_log_path = self.out_dir / f"log_subject{self.nSub}.txt"

        t_start = time.time()
        history_ep, history_tr_acc, history_te_acc = [], [], []
        history_tr_loss, history_te_loss = [], []

        with open(metrics_path, "w", newline="", encoding="utf-8") as f_csv, open(
            official_log_path, "w", encoding="utf-8"
        ) as f_log:
            writer = csv.writer(f_csv)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_acc",
                    "test_loss",
                    "test_acc",
                    "best_acc_so_far",
                    "epoch_sec",
                ]
            )

            for e in range(self.n_epochs):
                ep_t0 = time.time()
                self.model.train()
                for img, label in dataloader:
                    img = img.to(self.device, dtype=torch.float32)
                    label = label.to(self.device, dtype=torch.long)

                    # 官方 S&R 数据增强（每个 batch 拼接 72 条增强样本，共 144 条）
                    aug_data, aug_label = self.interaug(self.allData, self.allLabel)
                    img = torch.cat((img, aug_data), dim=0)
                    label = torch.cat((label, aug_label), dim=0)

                    _, outputs = self.model(img)
                    loss = self.criterion_cls(outputs, label)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                # 每轮在全量 Session E（288 条）上评估（完全对齐官方 conformer.py lines 376-400）
                self.model.eval()
                with torch.no_grad():
                    _, cls_out = self.model(test_data)
                    loss_test = self.criterion_cls(cls_out, test_label)
                    y_pred = torch.max(cls_out, 1)[1]
                    acc = float((y_pred == test_label).sum().item()) / float(test_label.size(0))
                    train_pred = torch.max(outputs, 1)[1]
                    train_acc = float((train_pred == label).sum().item()) / float(label.size(0))

                tr_loss_val = float(loss.detach().item())
                te_loss_val = float(loss_test.detach().item())
                ep_sec = time.time() - ep_t0

                aver_acc_sum += acc
                if acc > best_acc:
                    best_acc = acc
                    best_epoch = e + 1
                    best_preds = y_pred.cpu().numpy()
                    torch.save(self.model.state_dict(), self.out_dir / "best_model.pth")

                last_preds = y_pred.cpu().numpy()

                f_log.write(f"{e}    {acc}\n")
                writer.writerow(
                    [
                        e + 1,
                        f"{tr_loss_val:.6f}",
                        f"{train_acc:.6f}",
                        f"{te_loss_val:.6f}",
                        f"{acc:.6f}",
                        f"{best_acc:.6f}",
                        f"{ep_sec:.4f}",
                    ]
                )

                history_ep.append(e + 1)
                history_tr_acc.append(train_acc)
                history_te_acc.append(acc)
                history_tr_loss.append(tr_loss_val)
                history_te_loss.append(te_loss_val)

                if (e + 1) == 1 or (e + 1) % print_every == 0 or (e + 1) == self.n_epochs:
                    elapsed = time.time() - t_start
                    eta = elapsed / (e + 1) * (self.n_epochs - e - 1)
                    print(
                        f"[S{self.nSub:02d}] Ep {e+1:04d}/{self.n_epochs} | "
                        f"tr_loss={tr_loss_val:.4f} tr_acc={train_acc*100:5.2f}% | "
                        f"E_loss={te_loss_val:.4f} E_acc={acc*100:5.2f}% | "
                        f"best={best_acc*100:5.2f}% (ep {best_epoch}) | "
                        f"elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m",
                        flush=True,
                    )

            aver_acc = aver_acc_sum / self.n_epochs
            last_acc = history_te_acc[-1]
            f_log.write(f"The average accuracy is: {aver_acc}\n")
            f_log.write(f"The best accuracy is: {best_acc}\n")

        torch.save(self.model.state_dict(), self.out_dir / "last_model.pth")

        total_sec = time.time() - t_start
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )

        y_true_np = test_label_np
        kappa_best = float(cohen_kappa_score(y_true_np, best_preds))
        f1_best = float(f1_score(y_true_np, best_preds, average="macro"))
        kappa_last = float(cohen_kappa_score(y_true_np, last_preds))
        f1_last = float(f1_score(y_true_np, last_preds, average="macro"))

        summary = {
            "subject": f"A{self.nSub:02d}",
            "subject_id": self.nSub,
            "seed": seed_n,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "n_params": self.n_params,
            "train_trials": int(len(self.allData)),
            "test_trials": int(len(self.testData)),
            "best_acc": round(best_acc, 6),
            "best_epoch": best_epoch,
            "aver_acc": round(aver_acc, 6),
            "last_acc": round(last_acc, 6),
            "best_minus_aver": round(best_acc - aver_acc, 6),
            "best_minus_last": round(best_acc - last_acc, 6),
            "kappa_at_best": round(kappa_best, 6),
            "f1_at_best": round(f1_best, 6),
            "kappa_at_last": round(kappa_last, 6),
            "f1_at_last": round(f1_last, 6),
            "total_sec": round(total_sec, 2),
            "sec_per_epoch": round(total_sec / self.n_epochs, 4),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }

        with open(self.out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        self._plot_curve(
            history_ep,
            history_tr_acc,
            history_te_acc,
            history_tr_loss,
            history_te_loss,
            summary,
        )
        return summary

    def _plot_curve(self, eps, tr_acc, te_acc, tr_loss, te_loss, summary):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=180)

        ax1.plot(eps, [a * 100 for a in tr_acc], label="Train Acc (288 T)", alpha=0.55, lw=1.0, color="#1f77b4")
        ax1.plot(eps, [a * 100 for a in te_acc], label="Test Acc (288 E)", alpha=0.80, lw=1.0, color="#d62728")
        ax1.axhline(summary["best_acc"] * 100, color="#d62728", ls="--", lw=1.2,
                    label=f"bestAcc = {summary['best_acc']*100:.2f}% (ep {summary['best_epoch']})")
        ax1.axhline(summary["aver_acc"] * 100, color="#2ca02c", ls="-.", lw=1.2,
                    label=f"averAcc = {summary['aver_acc']*100:.2f}%")
        ax1.scatter([summary["best_epoch"]], [summary["best_acc"] * 100], color="#d62728", zorder=5, s=36)
        ax1.set_title(f"{summary['subject']} Official Conformer ({summary['n_epochs']} ep) - Accuracy")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_ylim(0, 105)
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8, loc="lower right")

        ax2.plot(eps, tr_loss, label="Train Loss", alpha=0.75, lw=1.0, color="#1f77b4")
        ax2.plot(eps, te_loss, label="Test Loss (E)", alpha=0.80, lw=1.0, color="#ff7f0e")
        ax2.set_title(f"{summary['subject']} Official Conformer ({summary['n_epochs']} ep) - Loss")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Cross-Entropy Loss")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8, loc="upper right")

        fig.tight_layout()
        fig.savefig(self.out_dir / "curve.png", bbox_inches="tight")
        plt.close(fig)


def aggregate_summaries(base_dir: Path, epochs: int, seed_tag: str):
    """汇总所有已完成被试的 summary.json，生成 CSV 与 Markdown 报告"""
    summaries = []
    for s in range(1, 10):
        cand = base_dir / f"S{s:02d}_ep{epochs}_{seed_tag}" / "summary.json"
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                summaries.append(json.load(f))

    if not summaries:
        return

    csv_path = base_dir / f"official_repro_ep{epochs}_{seed_tag}.csv"
    fieldnames = [
        "subject", "seed", "n_epochs", "best_acc", "best_epoch",
        "aver_acc", "last_acc", "best_minus_aver", "best_minus_last",
        "kappa_at_best", "f1_at_best", "total_sec", "sec_per_epoch",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in summaries:
            w.writerow({k: row[k] for k in fieldnames})

    best_arr = np.array([r["best_acc"] * 100 for r in summaries])
    aver_arr = np.array([r["aver_acc"] * 100 for r in summaries])
    last_arr = np.array([r["last_acc"] * 100 for r in summaries])
    gap_aver = np.array([r["best_minus_aver"] * 100 for r in summaries])
    gap_last = np.array([r["best_minus_last"] * 100 for r in summaries])
    ep_arr = np.array([r["best_epoch"] for r in summaries])

    md_lines = [
        f"# EEG Conformer 原版复现汇总（BCI IV 2a，epochs={epochs}，{seed_tag}）\n",
        f"已完成被试数：**{len(summaries)} / 9**（原论文 Table I 9 被试均值参考：**78.66%**）\n",
        "| 被试 | Seed | `bestAcc` (官方口径) | 最佳轮次 | `averAcc` (全期均值) | `lastAcc` (末轮) | `best - aver` | `best - last` | Kappa@best | 耗时 (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summaries:
        md_lines.append(
            f"| {r['subject']} | {r['seed']} | **{r['best_acc']*100:.2f}%** | {r['best_epoch']} | "
            f"{r['aver_acc']*100:.2f}% | {r['last_acc']*100:.2f}% | "
            f"+{r['best_minus_aver']*100:.2f}% | +{r['best_minus_last']*100:.2f}% | "
            f"{r['kappa_at_best']:.4f} | {r['total_sec']/60:.1f} |"
        )
    md_lines.append(
        f"| **Mean ± SD** | - | **{best_arr.mean():.2f}% ± {best_arr.std(ddof=1) if len(best_arr)>1 else 0:.2f}%** | "
        f"{ep_arr.mean():.1f} | {aver_arr.mean():.2f}% ± {aver_arr.std(ddof=1) if len(aver_arr)>1 else 0:.2f}% | "
        f"{last_arr.mean():.2f}% ± {last_arr.std(ddof=1) if len(last_arr)>1 else 0:.2f}% | "
        f"**+{gap_aver.mean():.2f}%** | **+{gap_last.mean():.2f}%** | - | - |"
    )

    md_path = base_dir / f"official_repro_ep{epochs}_{seed_tag}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 72)
    print(f"[SUMMARY] 已汇总 {len(summaries)}/9 名被试 -> {md_path}")
    print(
        f"  Mean bestAcc = {best_arr.mean():.2f}% | "
        f"Mean averAcc = {aver_arr.mean():.2f}% | "
        f"Mean lastAcc = {last_arr.mean():.2f}% | "
        f"Mean(best-last) = +{gap_last.mean():.2f}%"
    )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="严格复现官方 EEG Conformer 在 BCI IV 2a 上的 2000 轮实验"
    )
    parser.add_argument(
        "--subjects", type=int, nargs="+", default=list(range(1, 10)),
        help="要运行的被试编号列表，例如 --subjects 1 2 3（默认 1..9）"
    )
    parser.add_argument(
        "--epochs", type=int, default=2000,
        help="训练总轮数（官方为 2000；冒烟测试可设 10）"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="固定随机种子（默认 42 保证可复现；设为 -1 则按官方随机抽取 0..2020）"
    )
    parser.add_argument(
        "--print-every", type=int, default=100,
        help="每隔多少轮打印一次进度（默认 100）"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="若该被试已有结果，是否强制覆盖重跑（默认跳过以支持断点续跑）"
    )
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data" / "processed"
    base_dir = PROJECT_ROOT / "results" / "official_repro"
    base_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_tag = f"seed{args.seed}" if args.seed >= 0 else "seedRand"

    print(
        f"=== Official EEG Conformer Reproduction (BCI IV 2a) ===\n"
        f"Device: {device} | Subjects: {args.subjects} | Epochs: {args.epochs} | Seed: {seed_tag}\n"
        f"Output dir: {base_dir}",
        flush=True,
    )

    for s in args.subjects:
        out_dir = base_dir / f"S{s:02d}_ep{args.epochs}_{seed_tag}"
        if (out_dir / "summary.json").exists() and not args.overwrite:
            print(f"[SKIP] A{s:02d} 已完成 ({out_dir / 'summary.json'})，跳过。加 --overwrite 可重跑。")
            continue

        seed_n = args.seed if args.seed >= 0 else int(np.random.randint(2021))
        set_seed(seed_n)

        print(f"\n>>> START A{s:02d} | seed={seed_n} | epochs={args.epochs} <<<", flush=True)
        exp = OfficialExP(
            nsub=s,
            data_dir=data_dir,
            out_dir=out_dir,
            n_epochs=args.epochs,
            device=device,
        )
        summary = exp.train(seed_n=seed_n, print_every=args.print_every)
        print(
            f">>> DONE A{s:02d} | bestAcc={summary['best_acc']*100:.2f}% (ep {summary['best_epoch']}) | "
            f"averAcc={summary['aver_acc']*100:.2f}% | lastAcc={summary['last_acc']*100:.2f}% | "
            f"time={summary['total_sec']/60:.1f} min <<<",
            flush=True,
        )

        # 每完成一个被试就更新一次汇总表，防止中途中断丢失汇总
        aggregate_summaries(base_dir, args.epochs, seed_tag)

    # 即使全部跳过也确保汇总表存在
    aggregate_summaries(base_dir, args.epochs, seed_tag)


if __name__ == "__main__":
    main()
