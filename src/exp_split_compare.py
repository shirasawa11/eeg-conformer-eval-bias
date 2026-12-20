"""
L3 数据划分协议对比实验（2 名代表性被试：C1 跨 Session T->E vs C2 T+E 混池随机分层 5 折）。

单变量对照原则：
- C1（正确协议）：T 内分层 80/20 训练/验证，独立测试 E（直接从 run_registry.csv 读取主实验干净口径 acc_by_val）
- C2（常见错误协议）：将 T + E 共 576 试次混池后做 StratifiedKFold(5 折)；
  每折内部仍严格坚持“训练折内再分 80/20 做早停选模 + 标准化与 S&R 增强仅限训练集”，
  确保 C2 相对 C1 的性能虚高 100% 纯粹来源于“混池随机划分破坏了跨 session 独立性”。

结果自动留痕至：results/split_compare/<timestamp>_split_compare_report.json
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.conformer import Conformer
from train import evaluate, interaug_sr, set_seed
from utils.logger import save_standalone_report


def load_c1_baseline(registry_path: Path, subject: int, model: str = "conformer", seed: int = 42):
    """从 run_registry.csv 读取对应被试 C1（跨 session 干净口径）的主实验结果。"""
    exp_group = f"main_{model}"
    with registry_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["exp_group"] == exp_group
                and row["model"] == model
                and int(row["subject"]) == subject
                and int(row["seed"]) == seed
            ):
                return {
                    "run_id": row["run_id"],
                    "acc_by_val": float(row["acc_by_val"]),
                    "kappa_by_val": float(row["kappa_by_val"]),
                    "macro_f1_by_val": float(row["macro_f1_by_val"]),
                }
    raise FileNotFoundError(f"未在 {registry_path} 中找到 C1 基线: {exp_group}, S{subject:02d}, seed={seed}")


def train_one_fold(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    device: torch.device,
):
    """在单折内做干净早停训练并评估该折测试集。"""
    set_seed(seed)

    # 在 dev（4 折）内部再分层划 80/20 作为 train / val
    inner_split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, va_idx = next(inner_split.split(X_dev, y_dev))
    X_tr, y_tr = X_dev[tr_idx].copy(), y_dev[tr_idx].copy()
    X_va, y_va = X_dev[va_idx].copy(), y_dev[va_idx].copy()
    X_te, y_te = X_test.copy(), y_test.copy()

    # 标准化严格仅用训练集统计量
    m = float(np.mean(X_tr))
    s = float(np.std(X_tr))
    X_tr = (X_tr - m) / s
    X_va = (X_va - m) / s
    X_te = (X_te - m) / s

    model = Conformer(emb_size=40, depth=6, n_classes=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.CrossEntropyLoss()

    train_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    train_x_by_cls = [
        torch.from_numpy(X_tr[y_tr == c]).to(device=device, dtype=torch.float32) for c in range(4)
    ]

    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)
    y_te_t = torch.from_numpy(y_te).to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(device, dtype=torch.float32)
            by = by.to(device, dtype=torch.long)
            aug_x, aug_y = interaug_sr(train_x_by_cls, batch_size, device)
            bx = torch.cat((bx, aug_x), dim=0)
            by = torch.cat((by, aug_y), dim=0)

            optimizer.zero_grad()
            _, logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        val_loss, _, _, _ = evaluate(model, X_va_t, y_va_t, criterion)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    _, test_acc, y_pred, _ = evaluate(model, X_te_t, y_te_t, criterion)
    kappa = float(cohen_kappa_score(y_te, y_pred))
    macro_f1 = float(f1_score(y_te, y_pred, average="macro"))
    return {
        "test_acc": round(test_acc, 6),
        "kappa": round(kappa, 6),
        "macro_f1": round(macro_f1, 6),
        "best_val_epoch": best_epoch,
        "total_epochs": epoch,
    }


def main():
    parser = argparse.ArgumentParser(description="L3 Split protocol comparison (C1 T->E vs C2 Pooled 5-fold).")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=72)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = PROJECT_ROOT / "data" / "processed"
    registry_path = PROJECT_ROOT / "results" / "run_registry.csv"

    t0 = time.perf_counter()
    subject_results = []

    for subj in args.subjects:
        c1 = load_c1_baseline(registry_path, subject=subj, model="conformer", seed=args.seed)

        X_T = np.load(proc_dir / f"A{subj:02d}T_X.npy")
        y_T = np.load(proc_dir / f"A{subj:02d}T_y.npy")
        X_E = np.load(proc_dir / f"A{subj:02d}E_X.npy")
        y_E = np.load(proc_dir / f"A{subj:02d}E_y.npy")

        X_pool = np.expand_dims(np.concatenate([X_T, X_E], axis=0), axis=1).astype(np.float32)
        y_pool = np.concatenate([y_T, y_E], axis=0).astype(np.int64)

        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        fold_records = []

        print(f"\n=== Subject A{subj:02d} | C1 (跨Session干净口径) = {c1['acc_by_val']*100:.2f}% ===")
        for fold_id, (dev_idx, test_idx) in enumerate(skf.split(X_pool, y_pool), start=1):
            rec = train_one_fold(
                X_pool[dev_idx],
                y_pool[dev_idx],
                X_pool[test_idx],
                y_pool[test_idx],
                seed=args.seed + fold_id,
                max_epochs=args.max_epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
            rec["fold"] = fold_id
            fold_records.append(rec)
            print(
                f"  Fold {fold_id}/{args.n_splits}: test_acc={rec['test_acc']*100:.2f}% | "
                f"kappa={rec['kappa']:.4f} | best_ep={rec['best_val_epoch']}/{rec['total_epochs']}"
            )

        c2_accs = [r["test_acc"] for r in fold_records]
        c2_mean = float(np.mean(c2_accs))
        c2_std = float(np.std(c2_accs, ddof=1))
        delta_split = c2_mean - c1["acc_by_val"]

        print(
            f"  --> A{subj:02d} 汇总: C1(T->E)={c1['acc_by_val']*100:.2f}% | "
            f"C2(混池5折)={c2_mean*100:.2f}% ± {c2_std*100:.2f}% | "
            f"划分虚高 Δ_split={delta_split*100:+.2f}%"
        )

        subject_results.append(
            {
                "subject": subj,
                "c1_cross_session": c1,
                "c2_pooled_5fold_mean_acc": round(c2_mean, 6),
                "c2_pooled_5fold_std_acc": round(c2_std, 6),
                "delta_split_inflation": round(delta_split, 6),
                "folds": fold_records,
            }
        )

    total_min = (time.perf_counter() - t0) / 60.0
    report = {
        "model": "conformer",
        "seed": args.seed,
        "n_splits": args.n_splits,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "total_minutes": round(total_min, 2),
        "results": subject_results,
    }
    report_path = save_standalone_report(
        PROJECT_ROOT / "results" / "split_compare", "split_compare_report", report
    )
    print(f"\n[ALL DONE] 划分对比实验完成，耗时 {total_min:.1f} min")
    print(f"[LOG] 留痕报告已保存至: {report_path}")


if __name__ == "__main__":
    main()
