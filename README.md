# 运动想象脑电解码中的模型评估偏差：EEG Conformer 的复现与实证分析

深圳大学《人工智能导论》课程结题报告（实验/复现型）完整代码、实验日志、结果图表与最新报告。

> **核心结论**：在 BCI Competition IV 2a（9 名被试，跨会话 T→E）上，阶段一按官方 2000 轮忠实复现 `EEG Conformer` 达到 **78.36%**（原论文 **78.66%**，差 `-0.30%`，4 名被试 `0.00%` 误差），但同次极值 `bestAcc` 较末轮与全期均值分别虚高 **+8.76%** 与 **+12.46%**。阶段二在 **3 随机种子（42 / 123 / 2024，共 81 组）**无泄露“同训三口径”协议下，三模型选模乐观偏差显著分化（Conformer **+13.27%** > Ablation **+5.21%** > EEGNet-8,2 **+1.85%**，$p=0.0039$，Holm-Bonferroni 校正显著），干净主口径下排序反转为 **Ablation (59.79%) > EEGNet-8,2 (53.16%) > EEG Conformer (50.24%)**。

---

## 核心实验结果汇总

### 1. 阶段一：官方 2000 轮原版复现（seed=42）

- **复现 `bestAcc` 均值**：**78.36% ± 16.38%**（Kappa = 0.7114）vs 原论文 Table II **78.66%**（MAE = 0.93%，A02/A04/A07/A08 误差 `0.00%`）
- **同次极值拾取**：`bestAcc` 较 `lastAcc`（69.60% ± 15.80%）虚高 **+8.76% ± 2.81%**，较 `averAcc`（65.90% ± 16.29%）虚高 **+12.46% ± 2.74%**（全部峰值落于第 1013–1951 轮，均值 1484.6 轮）

### 2. 阶段二：3 种子无泄露“同训三口径”对照（9 名被试 × 3 模型 × 3 种子 = 81 组）

| 模型 | 参数量 | ① 官方泄露口径 `best_on_E` | ② 干净主口径 `acc_by_val` | ③ 末轮口径 `acc_last` | 选模偏差 `Δ_leak` | Kappa (干净②) | Macro-F1 (干净②) | 平均最佳轮次 | 平均耗时 (s/ep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EEG Conformer** | 789,816 | 63.52% ± 18.70% | **50.24% ± 20.73%** | 53.67% ± 16.13% | **+13.27% ± 5.91%** | 0.3366 ± 0.2764 | 0.4512 ± 0.2421 | 33.9 | 1.044 |
| **Ablation (w/o Trans.)** | 671,496 | 64.99% ± 17.31% | **59.79% ± 17.59%** | 60.03% ± 16.97% | **+5.21% ± 2.07%** | 0.4638 ± 0.2346 | 0.5868 ± 0.1822 | 64.9 | 0.543 |
| **EEGNet-8,2** | 3,444 | 55.02% ± 19.56% | **53.16% ± 20.52%** | 53.88% ± 19.76% | **+1.85% ± 1.43%** | 0.3755 ± 0.2736 | 0.5132 ± 0.2075 | 232.9 | 0.164 |

- **统计检验（n=9 逐人 3 种子均值，双侧配对 Wilcoxon）**：三模型泄露 vs 干净口径均为 $W=0.0, p=0.0039$；干净口径 Ablation 在 **9/9 被试**上优于 Conformer（+9.54%，$p=0.0039$）；前 6 项主检验经 Holm-Bonferroni 校正均保持 $p_{\text{adj}} < 0.05$。
- **探索性划分协议对比（L3，A01 & A03，Conformer，seed=42）**：T+E 混池随机 5 折相比跨会话（T→E），A01 高出 **+1.39%**（76.74% ± 3.81% vs 75.35%），A03 高出 **+5.90%**（86.46% ± 2.97% vs 80.56%）。
- **预处理频响核查**：官方 6 阶 Chebyshev II 滤波器零相位 `-3 dB` 实际通带收缩至 **6.68–25.28 Hz**（注释宣称 4–40 Hz）。

---

## 目录结构

```text
EEG_Project/
├─ src/
│  ├─ preprocess.py                  # MNE 预处理 + 6 阶 Chebyshev II 零相位滤波 + 缓存生成
│  ├─ plot_filter_response.py        # 滤波器幅频响应实测与对比绘图
│  ├─ reproduce_official_2a.py       # 阶段一：官方 2000 轮原版复现脚本
│  ├─ plot_official_repro.py         # 阶段一复现对比与轨迹图生成
│  ├─ train.py                       # 阶段二：防泄露“同训三口径”单变量对照训练引擎
│  ├─ run_p1_batch.py                # 9 被试 × 3 模型 × 多种子批量执行脚本
│  ├─ exp_split_compare.py           # L3 跨会话 vs 混池 5 折探索性对照脚本
│  ├─ analyze_results.py             # Wilcoxon + Holm-Bonferroni 检验、汇总表与论文图表生成
│  ├─ export_paper_docx.py           # 深圳大学课程论文 Word 自动排版导出脚本
│  ├─ models/                        # conformer.py (Conformer & Ablation), eegnet.py
│  └─ utils/                         # logger.py 全程留痕日志基础设施
├─ docs/
│  ├─ experiment_log.md              # 全程实验留痕日志本
│  ├─ 正式实验方案_V2.0.md            # 权威实验方案
│  ├─ summary_tables/                # 自动生成的全量统计汇总表
│  ├─ paper_draft_v1.md              # 最新课程结题报告（Markdown 源文件）
│  └─ 学号-姓名-人工智能导论课程论文_初稿_修订版.docx  # 最新课程结题报告（Word 版）
├─ figures/                          # 7 张论文矢量 PDF + evidence/ 300 dpi 高清 PNG
├─ results/                          # 轻量可复现登记表、官方复现汇总与 L3 汇总 JSON
└─ references/                       # 参考论文 PDF
```

> **数据说明**：本仓库不包含 BCI Competition IV 2a 原始 `.gdf` 与 `.mat` 标签文件（已通过 `.gitignore` 排除）。请从 [BCI Competition IV 官网](https://www.bbci.de/competition/iv/) 下载数据集并放入 `data/raw/` 与 `data/labels/`。  
> **注**：仅公开代码、实验记录与最新课程结题报告；答辩 PPT 文件未上传。

---

## 一键复现流程

运行环境：Python 3.10 + PyTorch (CUDA) + MNE + SciPy + scikit-learn + einops。

```powershell
# 1. 全量 9 被试预处理（生成 data/processed/ 缓存）
python src\preprocess.py --subjects 1 2 3 4 5 6 7 8 9

# 2. 官方滤波器频响实测
python src\plot_filter_response.py

# 3. 阶段一：原版 2000 轮复现（9 被试）
python src\reproduce_official_2a.py --subjects 1 2 3 4 5 6 7 8 9 --epochs 2000 --seed 42
python src\plot_official_repro.py

# 4. 阶段二：3 种子主实验（9 被试 × 3 模型 × 3 种子 = 81 组）
python src\run_p1_batch.py --seeds 42 123 2024

# 5. L3 探索性划分协议对比（A01 & A03）
python src\exp_split_compare.py --subjects 1 3

# 6. 统计检验与全部论文图表生成
python src\analyze_results.py

# 7. 导出深圳大学规范 Word 论文
python src\export_paper_docx.py
```
