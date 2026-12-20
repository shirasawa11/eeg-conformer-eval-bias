# 实验总日志册（Experiment Logbook）

> **论文题目**：《运动想象脑电解码中的模型评估偏差：EEG Conformer 的复现与实证分析》  
> **维护原则**：
> 1. 所有实验动作、实测数据、报错与方法变更必须在此留痕，**严禁编造或估算数字**。
> 2. 机器运行明细保存在 `results/`（由 `src/utils/logger.py` 自动生成 `config.json` / `run.log` / `metrics.csv` / `summary.json` 并登记至 `results/run_registry.csv`），本文件记录**阶段目标、执行命令、关键实测数字、验收结论与异常决策**，与 `run_id` 一一对应。
> 3. 论文中引用的每一个数值和图表，都必须能从本日志册反向追溯到对应的 `run_id` 与原始日志。

---

## 全局里程碑状态

| 阶段 | 内容 | 状态 | 关键产出 / 对应 run_id |
|---|---|---|---|
| Stage 0 | 环境验证（PyTorch + CUDA + MNE）与原始数据清点 | ✅ 已完成（2026-11-25） | `notebooks/env_check.ipynb`、`data/raw/`（18 gdf）、`data/labels/`（18 mat） |
| P0-0 | 搭建双轨日志留痕体系 | ✅ 已完成（2026-12-12） | `docs/experiment_log.md`、`src/utils/logger.py` |
| P0-1 | A01 原始事件码与通道结构探查 | ✅ 已完成（2026-12-12） | 25 通道（22 EEG + 3 EOG）、768=288、A01E 标签 (288,1) 四类各 72 |
| P0-2 | 精确预处理（MNE + SciPy `cheby2`）与滤波频响对比图 | ✅ 已完成（2026-12-12） | `src/preprocess.py`、`figures/fig_filter_response.pdf`（-3 dB: 6.68–25.28 Hz） |
| P0-3 | Conformer / 消融版模型迁移与参数量校验 | ✅ 已完成（2026-12-12） | `src/models/conformer.py`（789,816 / 671,496 校验通过） |
| P0-4 | A01 单被试 10-epoch 冒烟测速 + 完整三口径训练 | ✅ 已完成（2026-12-12） | `conformer_S01_seed42_20261212_230208`（Δ_leak=+4.51%） |
| P1 | 主实验（Conformer 三口径 + 消融 + EEGNet 对照） | ✅ 已完成（2026-12-13） | 27 组全部入账 `results/run_registry.csv`（见下方 P1-2） |
| P2 | 划分协议对比（C1 vs C2）与统计汇总（Wilcoxon） | ✅ 已完成（2026-12-13） | `docs/summary_tables/results_summary.md`、`figures/*.pdf`（6 张矢量图） |

---

## 阶段实验记录

### [2026-12-12] P0-0 · 实验方案定案与日志留痕体系建立
- **目标**：锁定 12-15 指导课冲刺目标（A01 最小闭环 + 滤波频响图 + A01 三口径训练曲线），建立全链路实验留痕机制。
- **关键决策**：
  - 指导课（12-15）为口头交流汇报思路，不制作 PPT，但准备真实频响图与 A01 实测曲线支撑论证。
  - 采用双轨留痕：机器自动写入 `results/{exp_group}/{run_id}/` + `results/run_registry.csv`，人工阶段总结同步写入本文件。
- **产出文件**：
  - `docs/experiment_log.md`（本文件）
  - `src/utils/logger.py`
  - 截图/图表留痕约定：关键终端输出与验收图统一归档至 `figures/evidence/`（用于论文附录与答辩核实）
- **验收状态**：`PASS`

---

### [2026-12-12] P0-1 · A01 原始事件码与通道结构探查
- **目的与单变量改动**：在编写预处理代码前，只读探查 `A01T.gdf`、`A01E.gdf` 与 `A01E.mat` 的通道顺序、MNE 事件映射关系及标签分布，防止切窗错位与通道选错。
- **关联 run_id**：只读探查（无训练 run）
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe -c "import mne, scipy.io as sio, numpy as np; raw_t = mne.io.read_raw_gdf(r'data/raw/A01T.gdf', preload=False, verbose='ERROR'); ev_t, id_t = mne.events_from_annotations(raw_t, verbose='ERROR'); ..."
  ```
- **实测结果与验收**：
  - 通道数：共 25 通道，前 22 个为 EEG（`EEG-Fz` ~ `EEG-16`），后 3 个为 EOG（`EOG-left`, `EOG-central`, `EOG-right`）。
  - `A01T event_id` 映射：`'768' -> 6`，`'769' -> 7`，`'770' -> 8`，`'771' -> 9`，`'772' -> 10`（证实不能硬编码整数 768，必须查 `event_id['768']`）。
  - `A01T` 事件计数：`'768'`=288，`'769'`=72，`'770'`=72，`'771'`=72，`'772'`=72，`'1023'`(伪迹标记)=15。
  - `A01E` 事件计数：`'768'`=288，`'783'`(未知类别)=288，无 `'769'–'772'`，`'1023'`=7。
  - `A01E.mat` 标签：形状 `(288, 1)`，dtype `uint8`，类别 `1, 2, 3, 4` 各 72 个。
  - 验收结论：`PASS`
- **异常记录与决策变更**：无。顺带注意到 `1023`（artifact 标记）在官方 `BCIIV2a.m` 中未剔除（仍保留全部 288 试次），复现时严格与官方保持一致，不剔除 `1023` 试次。

---

### [2026-12-12] P0-2a · A01 精确预处理（MNE + SciPy cheby2）
- **目的与单变量改动**：用 Python（MNE + SciPy）严格复刻官方 MATLAB `BCIIV2a.m` 的切窗（768+500 起切 1000 点、前 22 EEG 通道）与零相位 6 阶 Chebyshev II 滤波，先在被试 A01 上验证闭环。
- **关联 run_id / 报告**：`results/preprocessing/20261212_223440_preprocess_report.json`
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/preprocess.py --subjects 1
  ```
- **实测结果与验收**：
  - `A01T`: `shape=(288, 22, 1000)`, `counts=[72, 72, 72, 72]`, `nan_fixed=0`, `std=5.31 uV`
  - `A01E`: `shape=(288, 22, 1000)`, `counts=[72, 72, 72, 72]`, `nan_fixed=0`, `std=5.21 uV`
  - 产出缓存：`data/processed/A01T_X.npy`, `A01T_y.npy`, `A01E_X.npy`, `A01E_y.npy`, `meta.json`
  - 验收结论：`PASS`
- **异常记录与决策变更**：
  1. 修正了此前文档中 `cheby2` 归一化频率 `[8/125, 80/125]` 的笔误，改为 `cheby2(N=6, rs=60, Wn=[4, 40], btype='bandpass', fs=250, output='sos')`，与 MATLAB `Wn=[4*2, 40*2]/250` 严格等价。
  2. 首次运行因工作目录在 `src/` 下报 `FileNotFoundError`，已将 `preprocess.py` 与 `logger.py` 改为基于 `__file__` 锚定项目根目录，复跑通过。

---

### [2026-12-12] P0-2b · 官方 Chebyshev II 滤波器实际频响验证与制图
- **目的与单变量改动**：实测官方 `cheby2(6, 60, [4, 40], fs=250) + sosfiltfilt` 的真实通带，并与标准 4–40 Hz Butterworth 零相位滤波对比，产出论文“实现差异”证据图。
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/plot_filter_response.py
  ```
- **实测结果与验收**：
  - 单向滤波 `-3 dB` 通带：`6.43 – 26.19 Hz`（与交接文档记录完全一致，反证 `Wn=[4, 40], fs=250` 复刻 100% 精确）
  - 零相位 `filtfilt` 实际 `-3 dB` 通带：`6.68 – 25.28 Hz`（`-6 dB`: `6.43 – 26.19 Hz`；`-20 dB`: `5.84 – 28.66 Hz`）
  - 标准 4 阶 Butterworth 零相位 `-3 dB` 对照：`4.38 – 37.03 Hz`
  - 产出图：`figures/fig_filter_response.pdf`、`figures/evidence/fig_filter_response.png`
  - 验收结论：`PASS`
- **异常记录与决策变更**：无。该实测结果直接解释了“为什么不能随手用 MNE 默认 4–40 Hz 滤波替代官方预处理”，将写入论文方法与讨论章节。

---

### [2026-12-12] P0-3 · Conformer 主模型与消融模型迁移及参数量校验
- **目的与单变量改动**：将官方 `EEG Conformer` 网络结构迁移至 `src/models/conformer.py`，并构建移除 TransformerEncoder 的消融版 `ConformerNoTransformer`，验证输入输出维度与参数量分布。
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/models/conformer.py
  ```
- **实测结果与验收**：
  - 前向输出形状：`features=(4, 2440)`, `logits=(4, 4)`（主模型与消融版一致）
  - 参数量明细：`PatchEmbedding=38,000 (4.8%)`、`TransformerEncoder=118,320 (15.0%)`、`ClassificationHead=633,496 (80.2%)`
  - 总参数量：`Conformer=789,816`、`ConformerNoTransformer=671,496`
  - 验收结论：`PASS`
- **异常记录与决策变更**：无。

---

### [2026-12-12] P0-4a · A01 10-epoch 冒烟测速与 D10 算力规模定案
- **目的与单变量改动**：在 RTX 5060 Laptop 上验证 `src/train.py` 端到端闭环（防泄露划分、标准化、S&R 增强、同训三口径与日志落盘），并实测单 epoch 耗时与峰值显存，依据 D10 规则敲定主实验规模。
- **关联 run_id**：`conformer_S01_seed42_20261212_230003`（`results/smoke_test/`）
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/train.py --model conformer --subject 1 --max_epochs 10 --seed 42 --exp_group smoke_test
  ```
- **实测结果与验收**：
  - 10 轮内 `tr_loss`: `1.4240 -> 0.8115`，`val_acc`: `25.9% -> 53.4%`，`E_passive`: `26.4% -> 56.94%`（学习信号健康，反证预处理与标签对齐完全无误）
  - 算力实测：稳态约 `0.60 s/epoch`（10 轮均值 `0.738 s/epoch`），峰值显存 `2093.1 MB`（< 8 GB）
  - 日志落盘：`config.json`、`run.log`、`metrics.csv`、`summary.json`、`training_curve.png`、`run_registry.csv` 全部正常生成
  - 验收结论：`PASS`
- **异常记录与决策变更**：无。**按 D10 规则定案**：实测 `0.60 s/epoch << 8 s/epoch`，**主实验执行最高档全量方案（9 名被试 × 3 个模型全做，且有余力做 3 种子重复与划分对比）**。

---

### [2026-12-12] P0-4b · A01 完整三口径训练（P0 冲刺闭环达成）
- **目的与单变量改动**：在 A01 上放开至 `max_epochs=300, patience=30`，完成单被试正式同训三口径实验，产出 12-15 指导课核心实证曲线。
- **关联 run_id**：`conformer_S01_seed42_20261212_230208`（`results/main_conformer/`）
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/train.py --model conformer --subject 1 --max_epochs 300 --patience 30 --seed 42
  ```
- **实测结果与验收**：
  - ① 官方泄露口径（`acc_best_on_E`）：**`79.86%`**（epoch 55）
  - ② 干净主口径（`acc_by_val`）：**`75.35%`**（epoch 52）｜`Cohen's Kappa = 0.6713`｜`Macro-F1 = 0.7546`
  - ③ 末轮口径（`acc_last`）：**`59.38%`**（epoch 82，早停触发）
  - ★ 选模乐观偏差（$\Delta_{\text{leak}}$）：**`+4.51%`**
  - 算力实测：`0.636 s/epoch`，峰值显存 `2093.1 MB`，总耗时约 52 秒
  - 训练曲线图：`results/main_conformer/conformer_S01_seed42_20261212_230208/training_curve.png`
  - 验收结论：`PASS`（P0 全部目标提前 2 天通关）
- **异常记录与决策变更**：无。关键现象：从 epoch 52 到 epoch 82 仅多训练 30 轮，测试准确率即从 75.35% 跌至 59.38%（-15.97%），清晰揭示小样本脑电上的显著过拟合与早停的必要性。

---

### [2026-12-13] P1-1 · 全部 9 名被试（18 个 Session）全量预处理
- **目的与单变量改动**：将已验收的 `src/preprocess.py` 推广至全部 9 名被试（A01–A09 × T/E），生成全量 `.npy` 缓存与预处理留痕报告。
- **关联报告**：`results/preprocessing/20261213_144259_preprocess_report.json`
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/preprocess.py --subjects 1 2 3 4 5 6 7 8 9
  ```
- **实测结果与验收**：
  - 18 个 session 全部通过完整性断言：`shape=(288, 22, 1000)`，四类计数 `[72, 72, 72, 72]`，`nan_fixed=0`
  - 信号幅值标准差范围：`4.16 – 10.14 uV`（A05T 最小 4.16 uV，A09E 最大 10.14 uV，属正常脑电生理范围）
  - 验收结论：`PASS`
- **异常记录与决策变更**：无。

---

### [2026-12-13] P1-2 · 9 名被试 × 3 模型（27 组）全量主实验完成
- **目的与单变量改动**：在相同预处理数据、相同 80/20 分层划分与相同早停预算（`max_epochs=300, patience=30, seed=42`）下，完成 `Conformer`、`ConformerNoTransformer (ablation)` 与 `EEGNet` 在全部 9 名被试上的同训三口径主实验。
- **关联台账**：`results/run_registry.csv`（第 3–29 行，共 27 条正式记录）
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/run_p1_batch.py
  ```
- **实测核心结果（9 被试均值，精确值将在 P2-2 `analyze_results.py` 复核并输出标准差与 Wilcoxon 检验）**：
  - **Conformer (789,816 params)**：官方泄露口径 `acc_best_on_E ≈ 63.81%`，干净主口径 `acc_by_val ≈ 53.43%`，平均乐观偏差 `Δ_leak ≈ +10.38%`（9 名被试全部为正，最高 S07 达 `+23.96%`）。
  - **Ablation w/o Transformer (671,496 params)**：官方泄露口径 `acc_best_on_E ≈ 65.58%`（待脚本精确核对），干净主口径 `acc_by_val ≈ 60.53%`，平均乐观偏差 `Δ_leak ≈ +5.05%`。
  - **EEGNet-8,2 (~2.5k params)**：官方泄露口径 `acc_best_on_E ≈ 56.60%`，干净主口径 `acc_by_val ≈ 55.40%`，平均乐观偏差 `Δ_leak ≈ +1.19%`。
  - **验收结论**：`PASS`（27/27 全部成功落盘）
- **异常记录与决策变更**：
  1. 首次批量运行至 S04 时因父进程加载 PyTorch 导致 Windows 虚拟内存不足报 `ArrayMemoryError (6.04 MiB)`；已将 `run_p1_batch.py` 改为子进程校验参数量，并将 `train.py` 的 `interaug_sr` 向量化移至 GPU 零 CPU 拷贝，断点续跑一次全部通过。
  2. **重大实验发现**：① 选模乐观偏差随模型复杂度显著放大（Conformer +10.38% > Ablation +5.05% > EEGNet +1.19%）；② 换到无泄露干净口径后，模型排名发生反转（Ablation 60.53% > EEGNet 55.40% > Conformer 53.43%），说明小样本（230 试次）下 6 层 Transformer 极易过拟合，早停敏感且测试集选模掩盖了这一缺陷。

---

### [2026-12-13] P2-1 · L3 数据划分协议对比实验（A01 & A03：C1 跨 Session vs C2 混池 5 折）
- **目的与单变量改动**：在 2 名高信噪比代表被试（A01, A03）上，保持模型（Conformer）与每折内部无泄露早停协议完全不变，仅将划分方式从规范跨 session（C1: T→E）改为常见的错误做法（C2: T+E 混池随机分层 5 折），量化划分不当造成的虚高。
- **关联报告**：`results/split_compare/20261213_154000_split_compare_report.json`
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/exp_split_compare.py --subjects 1 3
  ```
- **实测结果与验收**：
  - **A01**：`C1 (T->E) = 75.35%` vs `C2 (混池5折) = 76.74% ± 3.81%` → 划分虚高 **`+1.39%`**（5 折区间 `71.30%–81.74%`）
  - **A03**：`C1 (T->E) = 80.56%` vs `C2 (混池5折) = 86.46% ± 2.97%` → 划分虚高 **`+5.90%`**（5 折区间 `81.74%–88.70%`）
  - 总耗时：`12.44 min`
  - 验收结论：`PASS`
- **异常记录与决策变更**：无。

---

### [2026-12-13] P2-2 · 全量统计汇总、配对 Wilcoxon 检验与论文高清矢量图生成
- **目的与单变量改动**：基于全部 27 组主实验与 L3 划分对比留痕报告，自动计算 9 被试精确 `mean ± std`、8 组双侧配对 Wilcoxon 符号秩检验（n=9），并生成 5 张论文核心矢量图（连同 P0-2b 滤波频响图共 6 张）及 `figure_provenance.json` 溯源清单。
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe src/analyze_results.py
  ```
- **最终精确结果与验收**：
  - **EEG Conformer (789,816)**：`best_on_E = 63.81% ± 19.29%`，`acc_by_val = 53.43% ± 21.82%`，`Δ_leak = +10.38% ± 6.11%`（Wilcoxon `p = 0.0039 < 0.01`）
  - **Ablation w/o Trans. (671,496)**：`best_on_E = 65.59% ± 16.56%`，`acc_by_val = 60.53% ± 16.32%`，`Δ_leak = +5.05% ± 3.97%`（Wilcoxon `p = 0.0078 < 0.01`）
  - **EEGNet-8,2 (3,444)**：`best_on_E = 56.60% ± 18.30%`，`acc_by_val = 55.40% ± 19.05%`，`Δ_leak = +1.20% ± 1.11%`（Wilcoxon `p = 0.0156 < 0.05`）
  - **复杂度放大效应检验**：Conformer vs EEGNet 的选模偏差差值 `+9.18%`（Wilcoxon `p = 0.0039 < 0.01`）
  - **干净口径下模型间对比**：Conformer vs Ablation (`-7.10%, p=0.0781`)、Conformer vs EEGNet (`-1.97%, p=0.4258`)、Ablation vs EEGNet (`+5.13%, p=0.1289`) 均无统计显著优势
  - 产出汇总表：`docs/summary_tables/results_summary.md`
  - 产出论文矢量图（`figures/*.pdf` + `figures/evidence/*.png`）：`fig_filter_response`、`fig_selection_bias`、`fig_per_subject_acc`、`fig_a01_three_criteria`、`fig_confusion_matrices`、`fig_split_compare`
  - 验收结论：`PASS`（全部实验阶段提前 13 天圆满收官）
- **异常记录与决策变更**：无。

---

<!--
### [YYYY-MM-DD] 阶段编号 · 实验标题（后续条目复制此模板）
- **目的与单变量改动**：
- **关联 run_id**：
- **执行命令**：
  ```powershell
  D:\anaconda3\envs\eeg_conformer\python.exe ...
  ```
- **实测结果与验收**：
  - 指标 / 输出：
  - 验收结论：`PASS` / `FAIL`
- **异常记录与决策变更**：（无则写“无”）
-->
