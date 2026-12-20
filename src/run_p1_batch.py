"""
P1 主实验一键批量调度脚本（9 名被试 × 3 模型，支持断点续跑与自动跳过已完成项）。

默认运行矩阵：
- 模型：conformer, ablation, eegnet
- 被试：1..9
- 种子：42（后续如需 3 种子重复，传 --seeds 42 123 2024 即可）
- 预算：max_epochs=300, patience=30（与 A01 正式运行完全一致）
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def verify_models_once() -> None:
    """在独立短生命周期子进程中核对三模型参数量，避免父进程常驻加载 PyTorch 占用内存。"""
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "from models.conformer import Conformer, ConformerNoTransformer, count_parameters; "
        "from models.eegnet import EEGNet; "
        "n1, n2, n3 = count_parameters(Conformer()), count_parameters(ConformerNoTransformer()), count_parameters(EEGNet()); "
        "print(f'Conformer             : {n1:,} params'); "
        "print(f'ConformerNoTransformer: {n2:,} params'); "
        "print(f'EEGNet-8,2            : {n3:,} params'); "
        "assert n1 == 789816 and n2 == 671496"
    )
    print("================ 三模型参数量核对 ================")
    res = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)
    print("==================================================\n")


def load_completed_runs(registry_path: Path) -> Set[Tuple[str, str, int, int]]:
    """读取 results/run_registry.csv 中已完成的正式运行 (exp_group, model, subject, seed)。"""
    completed = set()
    if not registry_path.exists():
        return completed
    with registry_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                exp_group = row["exp_group"]
                model = row["model"]
                subject = int(row["subject"])
                seed = int(row["seed"])
                completed.add((exp_group, model, subject, seed))
            except Exception:
                continue
    return completed


def main():
    parser = argparse.ArgumentParser(description="Batch runner for P1 main experiments.")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["conformer", "ablation", "eegnet"],
        choices=["conformer", "ablation", "eegnet"],
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--force", action="store_true", help="即使已有完成记录也强制重跑")
    args = parser.parse_args()

    # 1. 启动前自动校验三模型参数量（独立短进程，跑完即释放内存）
    verify_models_once()

    registry_path = PROJECT_ROOT / "results" / "run_registry.csv"
    completed = load_completed_runs(registry_path)

    tasks = []
    for model in args.models:
        exp_group = f"main_{model}"
        for seed in args.seeds:
            for subj in args.subjects:
                tasks.append((exp_group, model, subj, seed))

    total = len(tasks)
    t_start = time.perf_counter()

    for idx, (exp_group, model, subj, seed) in enumerate(tasks, start=1):
        key = (exp_group, model, subj, seed)
        if (not args.force) and (key in completed):
            print(f"[{idx:02d}/{total:02d}] SKIP (已完成): model={model}, S{subj:02d}, seed={seed}")
            continue

        print(f"\n[{idx:02d}/{total:02d}] START: model={model}, S{subj:02d}, seed={seed}")
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "src" / "train.py"),
            "--model",
            model,
            "--subject",
            str(subj),
            "--seed",
            str(seed),
            "--max_epochs",
            str(args.max_epochs),
            "--patience",
            str(args.patience),
            "--exp_group",
            exp_group,
        ]
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        if res.returncode != 0:
            print(f"[ERROR] 失败于 model={model}, S{subj:02d}, seed={seed} (exit={res.returncode})，已停止。")
            sys.exit(res.returncode)

        elapsed_min = (time.perf_counter() - t_start) / 60.0
        print(f"[{idx:02d}/{total:02d}] DONE | 累计耗时: {elapsed_min:.1f} min")

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"\n[ALL DONE] 全部 {total} 组 P1 实验运行完成！总耗时: {total_min:.1f} min")
    print(f"所有运行明细已自动汇总至: {registry_path}")


if __name__ == "__main__":
    main()
