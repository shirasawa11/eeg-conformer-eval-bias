"""
统一训练与“同训三口径”评估引擎（防数据泄露 + 全程自动日志留痕）。

核心设计（D3 单变量对照）：
1. Session T（288 试次）内部按类别分层 80/20 划分为 train / val；
2. 标准化（mean/std）与 S&R 数据增强（interaug）严格只在 train 子集内进行；
3. 早停与最优权重保存（best_val.pth）严格只看 val_loss -> 口径②（干净主结果 acc_by_val）；
4. 同一训练循环中，在 torch.no_grad() 下被动记录每轮在 Session E 上的准确率（不参与早停或梯度）
   -> 事后取最大值即得口径①（官方泄露口径 acc_best_on_E）；
5. 停止时末轮在 Session E 上的准确率 -> 口径③（acc_last）；
6. 乐观偏差 delta_leak = acc_best_on_E - acc_by_val。
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.backends import cudnn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.conformer import Conformer, ConformerNoTransformer, count_parameters
from models.eegnet import EEGNet
from utils.logger import ExperimentLogger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def build_model(model_name: str) -> nn.Module:
    if model_name == "conformer":
        return Conformer(emb_size=40, depth=6, n_classes=4)
    if model_name == "ablation":
        return ConformerNoTransformer(emb_size=40, n_classes=4)
    if model_name == "eegnet":
        return EEGNet(n_classes=4, n_channels=22, n_samples=1000)
    raise ValueError(f"Unknown model: {model_name}")


def interaug_sr(
    train_x_by_cls: list,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    官方 Segmentation & Reconstruction (S&R) 数据增强（直接在目标设备上拼接，零额外 CPU 内存分配）。
    严格只在传入的 train_x_by_cls（训练集按类别预分组的张量列表）内采样重组，绝不触碰 val 或 E。
    """
    n_per_class = batch_size // 4
    total_aug = n_per_class * 4
    aug_x = torch.empty((total_aug, 1, 22, 1000), dtype=torch.float32, device=device)
    aug_y = torch.empty((total_aug,), dtype=torch.long, device=device)

    offset = 0
    for cls_id in range(4):
        cls_t = train_x_by_cls[cls_id]  # shape: (N_c, 1, 22, 1000) on device
        n_c = cls_t.shape[0]
        rand_idx = torch.randint(0, n_c, (n_per_class, 8), device=device)
        for rj in range(8):
            sl = slice(rj * 125, (rj + 1) * 125)
            aug_x[offset : offset + n_per_class, :, :, sl] = cls_t[rand_idx[:, rj], :, :, sl]
        aug_y[offset : offset + n_per_class] = cls_id
        offset += n_per_class

    perm = torch.randperm(total_aug, device=device)
    return aug_x[perm], aug_y[perm]


@torch.no_grad()
def evaluate(model: nn.Module, x_tensor: torch.Tensor, y_tensor: torch.Tensor, criterion: nn.Module):
    model.eval()
    _, logits = model(x_tensor)
    loss = float(criterion(logits, y_tensor).item())
    preds = torch.argmax(logits, dim=1)
    acc = float((preds == y_tensor).float().mean().item())
    return loss, acc, preds.cpu().numpy(), logits.cpu().numpy()


def plot_three_criteria_curve(
    history: dict,
    summary: dict,
    save_path: Path,
    subject: int,
    model_name: str,
) -> None:
    """绘制训练/验证/被动测试曲线，并标出三种选模口径的落点。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    epochs = history["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # 左图：Loss 曲线（展示过拟合与早停点）
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#2E86C1", lw=1.6)
    ax1.plot(epochs, history["val_loss"], label="Val Loss（早停依据）", color="#E67E22", lw=1.8)
    ax1.axvline(
        summary["best_val_epoch"],
        color="#27AE60",
        linestyle="--",
        lw=1.3,
        label=f"Best Val Epoch = {summary['best_val_epoch']}",
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title(f"A{subject:02d} {model_name} 损失曲线")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.8)

    # 右图：准确率与三口径标点（论文核心直观图）
    ax2.plot(epochs, history["val_acc"], label="Val Acc (T 内验证集)", color="#E67E22", lw=1.4, alpha=0.85)
    ax2.plot(epochs, history["test_E_acc_passive"], label="Session E Acc (被动记录)", color="#7F8C8D", lw=1.4)

    # 标出三个口径的点
    ax2.scatter(
        [summary["best_on_E_epoch"]],
        [summary["acc_best_on_E"]],
        color="#C0392B",
        s=55,
        zorder=5,
        label=f"① 官方口径 best_on_E = {summary['acc_best_on_E']*100:.2f}% (ep {summary['best_on_E_epoch']})",
    )
    ax2.scatter(
        [summary["best_val_epoch"]],
        [summary["acc_by_val"]],
        color="#27AE60",
        s=55,
        zorder=5,
        label=f"② 干净口径 acc_by_val = {summary['acc_by_val']*100:.2f}% (ep {summary['best_val_epoch']})",
    )
    ax2.scatter(
        [epochs[-1]],
        [summary["acc_last"]],
        color="#2980B9",
        s=55,
        zorder=5,
        label=f"③ 末轮口径 acc_last = {summary['acc_last']*100:.2f}% (ep {epochs[-1]})",
    )

    delta_pct = summary["delta_leak"] * 100.0
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.15, 1.0)
    ax2.set_title(f"A{subject:02d} 三种选模口径对比（乐观偏差 Δ = {delta_pct:+.2f}%）")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train EEG decoding model with 3-criteria bias logging.")
    parser.add_argument("--model", type=str, default="conformer", choices=["conformer", "ablation", "eegnet"])
    parser.add_argument("--subject", type=int, default=1, help="Subject ID (1-9)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience on val_loss")
    parser.add_argument("--batch_size", type=int, default=72)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--no_aug", action="store_true", help="Disable S&R data augmentation")
    parser.add_argument("--exp_group", type=str, default=None, help="Override results subfolder name")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_group = args.exp_group or f"main_{args.model}"

    # 1. 加载预处理后的缓存数据
    proc_dir = PROJECT_ROOT / "data" / "processed"
    X_T = np.load(proc_dir / f"A{args.subject:02d}T_X.npy")  # (288, 22, 1000)
    y_T = np.load(proc_dir / f"A{args.subject:02d}T_y.npy")  # (288,)
    X_E = np.load(proc_dir / f"A{args.subject:02d}E_X.npy")  # (288, 22, 1000)
    y_E = np.load(proc_dir / f"A{args.subject:02d}E_y.npy")  # (288,)

    # 增加卷积输入通道维 -> (N, 1, 22, 1000)
    X_T = np.expand_dims(X_T, axis=1).astype(np.float32)
    X_E = np.expand_dims(X_E, axis=1).astype(np.float32)

    # 2. 防线 1：在 Session T 内部分层 80/20 划分 train / val
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.val_ratio, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(X_T, y_T))
    X_train, y_train = X_T[train_idx].copy(), y_T[train_idx].copy()
    X_val, y_val = X_T[val_idx].copy(), y_T[val_idx].copy()
    X_test, y_test = X_E.copy(), y_E.copy()

    # 3. 防线 2：严格仅用 train 子集计算 mean/std（与官方全局标量标准化口径一致，杜绝泄露）
    train_mean = float(np.mean(X_train))
    train_std = float(np.std(X_train))
    X_train = (X_train - train_mean) / train_std
    X_val = (X_val - train_mean) / train_std
    X_test = (X_test - train_mean) / train_std

    # 4. 初始化模型与留痕日志器
    model = build_model(args.model).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    criterion = nn.CrossEntropyLoss()

    config = {
        "model": args.model,
        "n_params": n_params,
        "subject": args.subject,
        "seed": args.seed,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "betas": [0.5, 0.999],
        "val_ratio": args.val_ratio,
        "use_sr_aug": not args.no_aug,
        "standardization": "global_train_only",
        "train_mean_uV": round(train_mean, 4),
        "train_std_uV": round(train_std, 4),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test_E": int(len(X_test)),
        "device": str(device),
    }
    logger = ExperimentLogger(
        exp_group=exp_group,
        model_name=args.model,
        subject=args.subject,
        seed=args.seed,
        config=config,
        protocol="three_criteria_single_run",
    )
    logger.log(
        f"Device={device} | Model={args.model} ({n_params:,} params) | "
        f"Split: train={len(X_train)}, val={len(X_val)}, test_E={len(X_test)}"
    )

    # DataLoader（仅 train）与常驻 GPU 的 val/test 及按类分组的 train 增强池（体积极小 ~20MB，零 CPU 内存抖动）
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    train_x_by_cls = [
        torch.from_numpy(X_train[y_train == c]).to(device=device, dtype=torch.float32)
        for c in range(4)
    ]

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)
    y_test_t = torch.from_numpy(y_test).to(device)

    best_val_loss = float("inf")
    best_val_epoch = 0
    no_improve = 0

    best_on_E_acc = -1.0
    best_on_E_epoch = 0

    best_val_ckpt = logger.run_dir / "best_val.pth"
    last_ckpt = logger.run_dir / "last.pth"

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "test_E_acc_passive": []}
    epoch_times = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for bx, by in train_loader:
            bx = bx.to(device, dtype=torch.float32)
            by = by.to(device, dtype=torch.long)

            if not args.no_aug:
                # 防线 3：S&R 增强严格仅从 train_x_by_cls（训练集内部）采样
                aug_x, aug_y = interaug_sr(train_x_by_cls, args.batch_size, device)
                bx = torch.cat((bx, aug_x), dim=0)
                by = torch.cat((by, aug_y), dim=0)

            optimizer.zero_grad()
            _, logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(by)
            running_correct += int((torch.argmax(logits, dim=1) == by).sum().item())
            running_total += len(by)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total

        # 验证集评估（唯一允许用于早停与选模的依据）
        val_loss, val_acc, _, _ = evaluate(model, X_val_t, y_val_t, criterion)

        # 被动记录 Session E 准确率（仅用于量化官方“测试集选模”乐观偏差，绝不参与早停）
        _, test_E_acc, _, _ = evaluate(model, X_test_t, y_test_t, criterion)

        epoch_sec = time.perf_counter() - t0
        epoch_times.append(epoch_sec)
        gpu_mem_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if torch.cuda.is_available() else 0.0
        )

        # 更新口径①被动记录
        if test_E_acc > best_on_E_acc:
            best_on_E_acc = test_E_acc
            best_on_E_epoch = epoch

        # 更新口径②干净选模（严格依据 val_loss）
        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), best_val_ckpt)
            improved = " *"
        else:
            no_improve += 1

        # 记录逐轮 CSV 与内存历史
        logger.log_epoch(
            {
                "epoch": epoch,
                "lr": args.lr,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "test_E_acc_passive": round(test_E_acc, 6),
                "epoch_sec": round(epoch_sec, 4),
                "gpu_mem_mb": round(gpu_mem_mb, 1),
            }
        )
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["test_E_acc_passive"].append(test_E_acc)

        if epoch == 1 or epoch % 10 == 0 or improved or no_improve >= args.patience:
            logger.log(
                f"Ep {epoch:03d}/{args.max_epochs} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
                f"E_passive={test_E_acc:.3f} | {epoch_sec:.2f}s{improved}"
            )

        if no_improve >= args.patience:
            logger.log(f"Early stopping triggered at epoch {epoch} (best val_loss at epoch {best_val_epoch}).")
            break

    # 保存末轮权重并记录口径③
    torch.save(model.state_dict(), last_ckpt)
    _, acc_last, _, _ = evaluate(model, X_test_t, y_test_t, criterion)

    # 加载最佳验证集权重，在 Session E 上执行唯一正式独立评估 -> 口径②
    model.load_state_dict(torch.load(best_val_ckpt, map_location=device, weights_only=True))
    _, acc_by_val, y_pred_val, logits_val = evaluate(model, X_test_t, y_test_t, criterion)
    kappa_by_val = float(cohen_kappa_score(y_test, y_pred_val))
    macro_f1_by_val = float(f1_score(y_test, y_pred_val, average="macro"))

    # 保存预测结果，方便后续重算混淆矩阵/指标而不必重训
    np.savez(
        logger.run_dir / "predictions_best_val.npz",
        y_true=y_test,
        y_pred=y_pred_val,
        logits=logits_val,
    )

    delta_leak = best_on_E_acc - acc_by_val
    avg_epoch_sec = float(np.mean(epoch_times))
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else 0.0
    )

    summary = {
        "n_params": n_params,
        "acc_by_val": round(acc_by_val, 6),
        "acc_best_on_E": round(best_on_E_acc, 6),
        "acc_last": round(acc_last, 6),
        "delta_leak": round(delta_leak, 6),
        "kappa_by_val": round(kappa_by_val, 6),
        "macro_f1_by_val": round(macro_f1_by_val, 6),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_epoch": best_val_epoch,
        "best_on_E_epoch": best_on_E_epoch,
        "total_epochs": len(epoch_times),
        "avg_epoch_sec": round(avg_epoch_sec, 4),
        "peak_gpu_mem_mb": round(peak_gpu_mb, 1),
    }
    logger.finalize(summary)

    # 自动绘制本次运行的三口径训练曲线留痕图
    curve_path = logger.run_dir / "training_curve.png"
    plot_three_criteria_curve(history, summary, curve_path, args.subject, args.model)

    logger.log("================ 最终三口径结果 ================")
    logger.log(f"① 官方泄露口径 (best_on_E): {best_on_E_acc*100:.2f}% (epoch {best_on_E_epoch})")
    logger.log(f"② 干净主口径   (acc_by_val): {acc_by_val*100:.2f}% (epoch {best_val_epoch}) | Kappa={kappa_by_val:.4f} | F1={macro_f1_by_val:.4f}")
    logger.log(f"③ 末轮口径     (acc_last)  : {acc_last*100:.2f}% (epoch {len(epoch_times)})")
    logger.log(f"★ 选模乐观偏差 (Δ_leak)    : {delta_leak*100:+.2f}%")
    logger.log(f"★ 算力实测                 : {avg_epoch_sec:.3f} s/epoch | 峰值显存 {peak_gpu_mb:.1f} MB")
    logger.log(f"★ 训练曲线图已保存         : {curve_path}")


if __name__ == "__main__":
    main()
