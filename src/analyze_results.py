"""
全量实验结果自动汇总、非参数统计检验（Wilcoxon）与论文级高清矢量图生成脚本。

输入：
- results/run_registry.csv
- results/main_*/<run_id>/{metrics.csv, predictions_best_val.npz}
- results/split_compare/*_split_compare_report.json (最新一份)

输出（全部自动留痕可溯源）：
1. docs/summary_tables/results_summary.md       (可直接复制到论文/PPT 的完整 Markdown 数据表)
2. results/analysis_summary.json                (机器可读统计与 Wilcoxon 检验全量 JSON)
3. figures/figure_provenance.json               (每张图对应的 run_id 溯源清单)
4. 5 张论文高清矢量图 (figures/*.pdf + figures/evidence/*.png):
   - fig_selection_bias.pdf      : 三模型“官方泄露口径 vs 干净口径”均值对比 + 乐观偏差 Δ_leak 分布
   - fig_per_subject_acc.pdf     : 9 被试三模型干净口径准确率并列条形图
   - fig_a01_three_criteria.pdf  : A01 同训三口径训练与过拟合曲线图（矢量版）
   - fig_confusion_matrices.pdf  : Conformer 最好(A03)与最差(A05)被试混淆矩阵
   - fig_split_compare.pdf       : L3 划分协议对比图（C1 跨 Session vs C2 混池 5 折）
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from utils.logger import save_standalone_report

CLASS_NAMES = ["左手", "右手", "双脚", "舌头"]
MODEL_LABELS = {
    "conformer": "EEG Conformer\n(789.8k)",
    "ablation": "Ablation w/o Trans.\n(671.5k)",
    "eegnet": "EEGNet-8,2\n(3.4k)",
}
MODEL_SHORT = {
    "conformer": "EEG Conformer",
    "ablation": "Ablation (w/o Trans.)",
    "eegnet": "EEGNet-8,2",
}

# 顶刊学术配色（低饱和、色盲友好、黑白打印灰度区分度高）
PALETTE = {
    "red": "#C84B31",      # 砖红（泄露 / Conformer）
    "green": "#2A9D8F",    # 莫兰迪青绿（干净口径 / Ablation）
    "blue": "#3B6EA5",     # 学术深蓝（EEGNet / Train）
    "orange": "#E08E45",   # 暖琥珀（Val / Ablation leak）
    "gray": "#6C7A89",     # 灰蓝（Session E 被动曲线）
    "dark": "#263238",     # 深炭灰（散点 / 文字）
}


def setup_plot_style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["xtick.major.width"] = 0.85
    plt.rcParams["ytick.major.width"] = 0.85


def style_axes(ax: plt.Axes, grid_axis: str = "y"):
    """统一学术去顶/右边框与轻网格风格。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.30, linewidth=0.7)
        ax.set_axisbelow(True)


def save_dual(fig: plt.Figure, name: str):
    pdf_path = PROJECT_ROOT / "figures" / f"{name}.pdf"
    png_path = PROJECT_ROOT / "figures" / "evidence" / f"{name}.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] 已保存: {pdf_path.name} & evidence/{png_path.name}")
    return str(pdf_path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def safe_wilcoxon(a: np.ndarray, b: np.ndarray):
    """配对 Wilcoxon 符号秩检验（双侧），自动处理差值全为 0 的边界情况。"""
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    stat, p = wilcoxon(a, b, alternative="two-sided")
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "mean_diff": float(np.mean(diff)),
    }


def main():
    setup_plot_style()

    registry_path = PROJECT_ROOT / "results" / "run_registry.csv"
    df_all = pd.read_csv(registry_path)

    # 读取全部 3 种子（42, 123, 2024）共 81 条 P1 主实验记录，并按 (model, subject) 求 3 种子均值
    df_raw = df_all[
        (df_all["exp_group"].isin(["main_conformer", "main_ablation", "main_eegnet"]))
        & (df_all["seed"].isin([42, 123, 2024]))
    ].copy()
    df_raw = df_raw.sort_values("timestamp").drop_duplicates(subset=["model", "subject", "seed"], keep="last")
    assert len(df_raw) == 81, f"期望 81 条 3 种子主实验记录（9×3×3），实际为 {len(df_raw)} 条"

    df_s42 = df_raw[df_raw["seed"] == 42].sort_values(["model", "subject"]).reset_index(drop=True)
    num_cols = [
        "acc_by_val", "acc_best_on_E", "acc_last", "delta_leak",
        "kappa_by_val", "macro_f1_by_val", "best_val_epoch", "total_epochs", "avg_epoch_sec",
    ]
    df = df_raw.groupby(["model", "subject"], as_index=False)[num_cols].mean()
    df = df.sort_values(["model", "subject"]).reset_index(drop=True)
    assert len(df) == 27, f"期望 27 条被试均值记录（9×3），实际为 {len(df)} 条"

    # 读取最新的 L3 划分对比报告
    split_reports = sorted((PROJECT_ROOT / "results" / "split_compare").glob("*_split_compare_report.json"))
    assert split_reports, "未找到 split_compare_report.json"
    with split_reports[-1].open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    # 1. 计算三模型 9 被试均值 ± 标准差
    models_order = ["conformer", "ablation", "eegnet"]
    summary_stats = {}
    for m in models_order:
        sub = df[df["model"] == m].sort_values("subject")
        summary_stats[m] = {
            "acc_by_val_mean": float(sub["acc_by_val"].mean()),
            "acc_by_val_std": float(sub["acc_by_val"].std(ddof=1)),
            "acc_best_on_E_mean": float(sub["acc_best_on_E"].mean()),
            "acc_best_on_E_std": float(sub["acc_best_on_E"].std(ddof=1)),
            "acc_last_mean": float(sub["acc_last"].mean()),
            "acc_last_std": float(sub["acc_last"].std(ddof=1)),
            "delta_leak_mean": float(sub["delta_leak"].mean()),
            "delta_leak_std": float(sub["delta_leak"].std(ddof=1)),
            "kappa_mean": float(sub["kappa_by_val"].mean()),
            "kappa_std": float(sub["kappa_by_val"].std(ddof=1)),
            "macro_f1_mean": float(sub["macro_f1_by_val"].mean()),
            "macro_f1_std": float(sub["macro_f1_by_val"].std(ddof=1)),
            "avg_epoch_sec": float(sub["avg_epoch_sec"].mean()),
            "best_val_epoch_mean": float(sub["best_val_epoch"].mean()),
        }

    # 2. 配对 Wilcoxon 符号秩检验（n=9）
    arr = {m: df[df["model"] == m].sort_values("subject") for m in models_order}
    wilcoxon_tests = {
        "conformer_leak_bestE_vs_val": safe_wilcoxon(
            arr["conformer"]["acc_best_on_E"].to_numpy(),
            arr["conformer"]["acc_by_val"].to_numpy(),
        ),
        "ablation_leak_bestE_vs_val": safe_wilcoxon(
            arr["ablation"]["acc_best_on_E"].to_numpy(),
            arr["ablation"]["acc_by_val"].to_numpy(),
        ),
        "eegnet_leak_bestE_vs_val": safe_wilcoxon(
            arr["eegnet"]["acc_best_on_E"].to_numpy(),
            arr["eegnet"]["acc_by_val"].to_numpy(),
        ),
        "clean_conformer_vs_ablation": safe_wilcoxon(
            arr["conformer"]["acc_by_val"].to_numpy(),
            arr["ablation"]["acc_by_val"].to_numpy(),
        ),
        "clean_conformer_vs_eegnet": safe_wilcoxon(
            arr["conformer"]["acc_by_val"].to_numpy(),
            arr["eegnet"]["acc_by_val"].to_numpy(),
        ),
        "clean_ablation_vs_eegnet": safe_wilcoxon(
            arr["ablation"]["acc_by_val"].to_numpy(),
            arr["eegnet"]["acc_by_val"].to_numpy(),
        ),
        "delta_leak_conformer_vs_eegnet": safe_wilcoxon(
            arr["conformer"]["delta_leak"].to_numpy(),
            arr["eegnet"]["delta_leak"].to_numpy(),
        ),
        "delta_leak_conformer_vs_ablation": safe_wilcoxon(
            arr["conformer"]["delta_leak"].to_numpy(),
            arr["ablation"]["delta_leak"].to_numpy(),
        ),
    }

    provenance = {}

    # ==================== 图 1：选模乐观偏差与排名反转图 ====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    x = np.arange(len(models_order))
    w = 0.34

    bestE_means = [summary_stats[m]["acc_best_on_E_mean"] * 100 for m in models_order]
    bestE_stds = [summary_stats[m]["acc_best_on_E_std"] * 100 for m in models_order]
    val_means = [summary_stats[m]["acc_by_val_mean"] * 100 for m in models_order]
    val_stds = [summary_stats[m]["acc_by_val_std"] * 100 for m in models_order]

    err_kw = dict(ecolor=PALETTE["dark"], elinewidth=1.1, capsize=4, capthick=1.1)
    b1 = ax1.bar(
        x - w / 2, bestE_means, w, yerr=bestE_stds, error_kw=err_kw,
        color=PALETTE["red"], edgecolor=PALETTE["dark"], linewidth=0.6, alpha=0.88,
        label="① 官方泄露口径 (best_on_E)",
    )
    b2 = ax1.bar(
        x + w / 2, val_means, w, yerr=val_stds, error_kw=err_kw,
        color=PALETTE["green"], edgecolor=PALETTE["dark"], linewidth=0.6, alpha=0.88,
        label="② 干净主口径 (acc_by_val)",
    )
    # 数值标注放在误差棒顶部上方，彻底杜绝误差棒穿字
    for bars, stds in ((b1, bestE_stds), (b2, val_stds)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + sd + 1.8, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=PALETTE["dark"],
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models_order], fontsize=9.5)
    ax1.set_ylabel("9 被试平均准确率 (%)", fontsize=10.5)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 泄露口径 vs 干净口径均值对比（排名反转）", fontsize=11, fontweight="bold", pad=10)
    style_axes(ax1, "y")
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # 右图：逐被试 Δ_leak 散点 + 均值柱 + 显著性检验括号
    leak_means = [summary_stats[m]["delta_leak_mean"] * 100 for m in models_order]
    colors_leak = [PALETTE["red"], PALETTE["orange"], PALETTE["blue"]]
    ax2.bar(
        x, leak_means, width=0.46, color=colors_leak,
        edgecolor=PALETTE["dark"], linewidth=0.6, alpha=0.72,
    )
    rng = np.random.default_rng(42)
    for idx, m in enumerate(models_order):
        pts = arr[m]["delta_leak"].to_numpy() * 100
        jitter = rng.uniform(-0.13, 0.13, size=len(pts))
        ax2.scatter(
            np.full_like(pts, idx) + jitter, pts,
            color=PALETTE["dark"], edgecolor="white", linewidth=0.5, s=34, zorder=5, alpha=0.90,
        )
        # 均值标签放在柱子右侧偏上或最高散点上方，用白色胶囊框彻底避开散点遮挡
        label_y = max(leak_means[idx], float(np.max(pts))) + 1.1 if idx > 0 else leak_means[idx] + 1.2
        if idx == 0:
            label_y = 14.5
        ax2.text(
            idx + 0.25 if idx == 0 else idx,
            label_y,
            f"均值 +{leak_means[idx]:.2f}%",
            ha="left" if idx == 0 else "center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=colors_leak[idx],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
        )

    # 标注 Conformer vs EEGNet 配对 Wilcoxon 显著性括号 (p = 0.0039)
    p_ce = wilcoxon_tests["delta_leak_conformer_vs_eegnet"]["p_value"]
    y_brk = 25.8
    ax2.plot([0, 0, 2, 2], [y_brk - 0.8, y_brk, y_brk, y_brk - 0.8], color=PALETTE["dark"], lw=1.1)
    ax2.text(
        1.0, y_brk + 0.4, f"Wilcoxon p = {p_ce:.4f} (**)",
        ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["dark"],
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in models_order], fontsize=9.5)
    ax2.set_ylabel("选模乐观偏差 $\\Delta_{\\mathrm{leak}}$ (%)", fontsize=10.5)
    ax2.set_ylim(0, 29.2)
    ax2.set_title("(b) 测试集选模乐观偏差随模型复杂度显著放大", fontsize=11, fontweight="bold", pad=10)
    style_axes(ax2, "y")

    plt.tight_layout(w_pad=2.5)
    provenance["fig_selection_bias"] = {
        "file": save_dual(fig, "fig_selection_bias"),
        "source_runs": df_raw["run_id"].tolist(),
    }

    # ==================== 图 2：9 被试三模型干净口径并列条形图 ====================
    fig, ax = plt.subplots(figsize=(11.4, 4.9))
    subjects = np.arange(1, 10)
    w = 0.26
    c_colors = {"conformer": PALETTE["red"], "ablation": PALETTE["green"], "eegnet": PALETTE["blue"]}
    offsets = {"conformer": -w, "ablation": 0.0, "eegnet": w}

    for m in models_order:
        vals = arr[m]["acc_by_val"].to_numpy() * 100
        ax.bar(
            subjects + offsets[m],
            vals,
            width=w,
            color=c_colors[m],
            edgecolor=PALETTE["dark"],
            linewidth=0.5,
            alpha=0.88,
            label=f"{MODEL_SHORT[m]} (均值 {vals.mean():.2f}%)",
        )

    ax.axhline(25.0, color=PALETTE["gray"], linestyle=":", linewidth=1.3, label="四分类随机水平 (25%)")
    ax.set_xticks(subjects)
    ax.set_xticklabels([f"A{s:02d}" for s in subjects], fontsize=10.5)
    ax.set_xlabel("受试者编号", fontsize=10.5)
    ax.set_ylabel("独立测试集 E 准确率（干净口径, %）", fontsize=10.5)
    ax.set_ylim(0, 98)
    ax.set_title("9 名被试在无泄露干净评估协议下的三模型准确率对比（3 种子均值）", fontsize=12, fontweight="bold", pad=10)
    style_axes(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=8.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    plt.tight_layout()
    provenance["fig_per_subject_acc"] = {
        "file": save_dual(fig, "fig_per_subject_acc"),
        "source_runs": df_raw["run_id"].tolist(),
    }

    # ==================== 图 3：A01 同训三口径高清矢量曲线图（代表性单次运行 seed=42） ====================
    a01_row = df_s42[(df_s42["model"] == "conformer") & (df_s42["subject"] == 1)].iloc[0]
    a01_dir = Path(a01_row["run_dir"])
    a01_hist = pd.read_csv(a01_dir / "metrics.csv")
    with (a01_dir / "summary.json").open("r", encoding="utf-8") as f:
        a01_sum = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ep = a01_hist["epoch"]
    ax1.plot(ep, a01_hist["train_loss"], label="Train Loss", color=PALETTE["blue"], lw=1.8)
    ax1.plot(ep, a01_hist["val_loss"], label="Val Loss（早停依据）", color=PALETTE["orange"], lw=1.8)
    ax1.axvline(a01_sum["best_val_epoch"], color=PALETTE["green"], linestyle="--", lw=1.4, label=f"Best Val Epoch = {a01_sum['best_val_epoch']}")
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10.5)
    ax1.set_title("(a) A01 Conformer 训练与验证损失曲线（过拟合演示）", fontsize=10.8, fontweight="bold", pad=10)
    style_axes(ax1, "both")
    ax1.legend(fontsize=8.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    ax2.plot(ep, a01_hist["val_acc"] * 100, label="Val Acc (T 内验证集)", color=PALETTE["orange"], lw=1.5, alpha=0.85)
    ax2.plot(ep, a01_hist["test_E_acc_passive"] * 100, label="Session E Acc (被动记录)", color=PALETTE["gray"], lw=1.5)
    ax2.scatter([a01_sum["best_on_E_epoch"]], [a01_sum["acc_best_on_E"] * 100], color=PALETTE["red"], edgecolor="white", lw=0.8, s=68, zorder=5,
                label=f"① 官方口径 best_on_E = {a01_sum['acc_best_on_E']*100:.2f}% (ep {a01_sum['best_on_E_epoch']})")
    ax2.scatter([a01_sum["best_val_epoch"]], [a01_sum["acc_by_val"] * 100], color=PALETTE["green"], edgecolor="white", lw=0.8, s=68, zorder=5,
                label=f"② 干净口径 acc_by_val = {a01_sum['acc_by_val']*100:.2f}% (ep {a01_sum['best_val_epoch']})")
    ax2.scatter([ep.iloc[-1]], [a01_sum["acc_last"] * 100], color=PALETTE["blue"], edgecolor="white", lw=0.8, s=68, zorder=5,
                label=f"③ 末轮口径 acc_last = {a01_sum['acc_last']*100:.2f}% (ep {ep.iloc[-1]})")
    ax2.set_xlabel("Epoch", fontsize=10.5)
    ax2.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax2.set_ylim(20, 92)
    ax2.set_title(f"(b) A01 同训三口径落点对比（$\\Delta_{{\\mathrm{{leak}}}}$ = +{a01_sum['delta_leak']*100:.2f}%）", fontsize=10.8, fontweight="bold", pad=10)
    style_axes(ax2, "both")
    ax2.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

    plt.tight_layout(w_pad=2.4)
    provenance["fig_a01_three_criteria"] = {
        "file": save_dual(fig, "fig_a01_three_criteria"),
        "source_runs": [a01_row["run_id"]],
    }

    # ==================== 图 4：最好(A03)与最差(A05)被试混淆矩阵（代表性单次运行 seed=42） ====================
    conf_df = df_s42[df_s42["model"] == "conformer"]
    best_row = conf_df.loc[conf_df["acc_by_val"].idxmax()]
    worst_row = conf_df.loc[conf_df["acc_by_val"].idxmin()]

    fig = plt.figure(figsize=(11.4, 4.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.055], wspace=0.22)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    for idx_cm, (ax, row, tag) in enumerate(zip([ax_left, ax_right], [best_row, worst_row], ["(a) 最好被试", "(b) 最差被试"])):
        pred_npz = np.load(Path(row["run_dir"]) / "predictions_best_val.npz")
        cm = confusion_matrix(pred_npz["y_true"], pred_npz["y_pred"], labels=[0, 1, 2, 3])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=72, aspect="equal")

        # 单元格柔和白线分隔，提升发表质感
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)

        for i in range(4):
            for j in range(4):
                color = "white" if cm[i, j] > 36 else PALETTE["dark"]
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11.5, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, fontsize=10.5)
        ax.set_yticklabels(CLASS_NAMES, fontsize=10.5)
        ax.set_xlabel("预测类别", fontsize=10.5, labelpad=6)
        if idx_cm == 0:
            ax.set_ylabel("真实类别", fontsize=10.5, labelpad=6)
        ax.set_title(
            f"{tag} A{int(row['subject']):02d}（Acc={row['acc_by_val']*100:.2f}%, $\\kappa$={row['kappa_by_val']:.3f}）",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("试次数（每类共 72）", fontsize=10.5, labelpad=8)
    cbar.outline.set_linewidth(0.8)

    provenance["fig_confusion_matrices"] = {
        "file": save_dual(fig, "fig_confusion_matrices"),
        "source_runs": [best_row["run_id"], worst_row["run_id"]],
    }

    # ==================== 图 5：L3 划分协议对比图 ====================
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    sub_ids = [f"A{r['subject']:02d}" for r in split_data["results"]]
    c1_vals = [r["c1_cross_session"]["acc_by_val"] * 100 for r in split_data["results"]]
    c2_vals = [r["c2_pooled_5fold_mean_acc"] * 100 for r in split_data["results"]]
    c2_errs = [r["c2_pooled_5fold_std_acc"] * 100 for r in split_data["results"]]
    deltas = [r["delta_split_inflation"] * 100 for r in split_data["results"]]

    xs = np.arange(len(sub_ids))
    w = 0.30
    err_kw = dict(ecolor=PALETTE["dark"], elinewidth=1.2, capsize=5, capthick=1.2)
    ax.bar(
        xs - w / 2, c1_vals, w, color=PALETTE["green"],
        edgecolor=PALETTE["dark"], linewidth=0.6, alpha=0.88,
        label="C1: 规范跨 Session (T → E)",
    )
    ax.bar(
        xs + w / 2, c2_vals, w, yerr=c2_errs, error_kw=err_kw, color=PALETTE["red"],
        edgecolor=PALETTE["dark"], linewidth=0.6, alpha=0.88,
        label="C2: T+E 混池随机 5 折",
    )

    for i in range(len(sub_ids)):
        ax.text(xs[i] - w / 2, c1_vals[i] + 1.5, f"{c1_vals[i]:.2f}%", ha="center", fontsize=9.8, fontweight="bold", color=PALETTE["dark"])
        ax.text(
            xs[i] + w / 2, c2_vals[i] + c2_errs[i] + 1.5,
            f"{c2_vals[i]:.2f}%\n(+{deltas[i]:.2f}%)",
            ha="center", fontsize=9.4, fontweight="bold", color="#922B21",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(sub_ids, fontsize=11)
    ax.set_ylabel("Conformer 测试准确率 (%)", fontsize=10.5)
    ax.set_ylim(0, 106)
    ax.set_title("数据划分方式对评估结果的影响（C1 跨 Session vs C2 混池 5 折）", fontsize=11.2, fontweight="bold", pad=10)
    style_axes(ax, "y")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    plt.tight_layout()
    provenance["fig_split_compare"] = {
        "file": save_dual(fig, "fig_split_compare"),
        "source_report": str(split_reports[-1].relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }

    # 保存图表溯源 JSON
    prov_path = PROJECT_ROOT / "figures" / "figure_provenance.json"
    with prov_path.open("w", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)

    # 3. 导出论文可直接引用的 Markdown 汇总表
    md_dir = PROJECT_ROOT / "docs" / "summary_tables"
    md_dir.mkdir(parents=True, exist_ok=True)
    md_path = md_dir / "results_summary.md"

    lines = [
        "# 全量实验统计汇总表（自动生成，严禁手工篡改）",
        "",
        "## 表 1：三模型 9 名被试汇总对比（mean ± std）",
        "",
        "| 模型 | 参数量 | ① 官方泄露口径 `best_on_E` | ② 干净主口径 `acc_by_val` | ③ 末轮口径 `acc_last` | ★ 选模乐观偏差 $\\Delta_{\\text{leak}}$ | Cohen's Kappa | Macro-F1 | 平均最佳轮次 | 平均耗时 (s/ep) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    param_str = {"conformer": "789,816", "ablation": "671,496", "eegnet": "2,564"}
    # 从对应 summary.json 读取精确 EEGNet 参数量
    eeg_dir = Path(df_s42[df_s42["model"] == "eegnet"].iloc[0]["run_dir"])
    with (eeg_dir / "summary.json").open("r", encoding="utf-8") as f:
        param_str["eegnet"] = f"{json.load(f)['n_params']:,}"

    for m in models_order:
        s = summary_stats[m]
        lines.append(
            f"| {MODEL_SHORT[m]} | {param_str[m]} | "
            f"{s['acc_best_on_E_mean']*100:.2f}% ± {s['acc_best_on_E_std']*100:.2f}% | "
            f"**{s['acc_by_val_mean']*100:.2f}% ± {s['acc_by_val_std']*100:.2f}%** | "
            f"{s['acc_last_mean']*100:.2f}% ± {s['acc_last_std']*100:.2f}% | "
            f"**+{s['delta_leak_mean']*100:.2f}% ± {s['delta_leak_std']*100:.2f}%** | "
            f"{s['kappa_mean']:.4f} ± {s['kappa_std']:.4f} | "
            f"{s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f} | "
            f"{s['best_val_epoch_mean']:.1f} | {s['avg_epoch_sec']:.3f} |"
        )

    lines += [
        "",
        "## 表 2：9 名被试逐被试干净口径准确率（%）与 Conformer 选模偏差",
        "",
        "| 被试 | Conformer (泄露①) | Conformer (干净②) | Conformer $\\Delta_{\\text{leak}}$ | Ablation (干净②) | Ablation $\\Delta_{\\text{leak}}$ | EEGNet (干净②) | EEGNet $\\Delta_{\\text{leak}}$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_id in range(1, 10):
        rc = arr["conformer"][arr["conformer"]["subject"] == s_id].iloc[0]
        ra = arr["ablation"][arr["ablation"]["subject"] == s_id].iloc[0]
        re = arr["eegnet"][arr["eegnet"]["subject"] == s_id].iloc[0]
        lines.append(
            f"| A{s_id:02d} | {rc['acc_best_on_E']*100:.2f}% | {rc['acc_by_val']*100:.2f}% | +{rc['delta_leak']*100:.2f}% | "
            f"{ra['acc_by_val']*100:.2f}% | +{ra['delta_leak']*100:.2f}% | "
            f"{re['acc_by_val']*100:.2f}% | +{re['delta_leak']*100:.2f}% |"
        )

    lines += [
        "",
        "## 表 3：配对 Wilcoxon 符号秩检验（$n=9$，双侧）",
        "",
        "| 检验项 | 平均差值 (A - B) | 统计量 W | p 值 | 显著性 ($\\alpha=0.05$) |",
        "|---|---:|---:|---:|---|",
    ]
    test_names = {
        "conformer_leak_bestE_vs_val": "Conformer：泄露口径① vs 干净口径②",
        "ablation_leak_bestE_vs_val": "Ablation：泄露口径① vs 干净口径②",
        "eegnet_leak_bestE_vs_val": "EEGNet：泄露口径① vs 干净口径②",
        "delta_leak_conformer_vs_eegnet": "选模偏差 $\\Delta_{\\text{leak}}$：Conformer vs EEGNet",
        "delta_leak_conformer_vs_ablation": "选模偏差 $\\Delta_{\\text{leak}}$：Conformer vs Ablation",
        "clean_conformer_vs_ablation": "干净口径②：Conformer vs Ablation",
        "clean_conformer_vs_eegnet": "干净口径②：Conformer vs EEGNet",
        "clean_ablation_vs_eegnet": "干净口径②：Ablation vs EEGNet",
    }
    for k, label in test_names.items():
        t = wilcoxon_tests[k]
        sig = "**显著 (p < 0.01)**" if t["p_value"] < 0.01 else ("**显著 (p < 0.05)**" if t["p_value"] < 0.05 else "不显著")
        lines.append(
            f"| {label} | {t['mean_diff']*100:+.2f}% | {t['statistic']:.1f} | {t['p_value']:.4f} | {sig} |"
        )

    lines += [
        "",
        "## 表 4：L3 数据划分协议对比（Conformer，A01 & A03）",
        "",
        "| 被试 | C1：跨 Session (T → E) | C2：T+E 混池随机 5 折 (mean ± std) | 划分虚高 $\\Delta_{\\text{split}}$ |",
        "|---|---:|---:|---:|",
    ]
    for r in split_data["results"]:
        lines.append(
            f"| A{r['subject']:02d} | {r['c1_cross_session']['acc_by_val']*100:.2f}% | "
            f"{r['c2_pooled_5fold_mean_acc']*100:.2f}% ± {r['c2_pooled_5fold_std_acc']*100:.2f}% | "
            f"**+{r['delta_split_inflation']*100:.2f}%** |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[TABLE] Markdown 汇总表已保存: {md_path}")

    # 4. 保存 JSON 报告
    analysis_payload = {
        "summary_stats": summary_stats,
        "wilcoxon_tests": wilcoxon_tests,
        "split_compare": split_data["results"],
        "provenance": provenance,
    }
    report_path = save_standalone_report(PROJECT_ROOT / "results", "analysis_summary", analysis_payload)
    print(f"[LOG] 全量统计分析 JSON 已保存: {report_path}")

    # 终端精简打印核心 Wilcoxon 检验结果
    print("\n================ 配对 Wilcoxon 检验核心结果 (n=9) ================")
    for k, label in test_names.items():
        t = wilcoxon_tests[k]
        print(f"{label:42s} | diff={t['mean_diff']*100:+6.2f}% | p={t['p_value']:.4f}")


if __name__ == "__main__":
    main()
