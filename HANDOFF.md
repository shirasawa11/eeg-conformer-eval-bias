# HANDOFF · 交接文档

> 写给接手这个项目的 AI 助手（或下一个会话）。
> 最后更新：2026-12-08。原作者会话在此中断，13 天内无进展。
> **读这一份就够开工**，不必重新验证环境、不必重读课程要求原文。

---

## 0. 三十秒版本

深圳大学《人工智能导论》期末课程论文，**实验/复现型**，题目已定为：

> **《运动想象脑电解码中的模型评估偏差：EEG Conformer 的复现与实证分析》**

载体模型是 EEG Conformer（卷积 + Transformer）在 BCI Competition IV 2a 四类运动想象上。但论文的核心论点不是"我复现了它"，而是：**官方开源实现用测试集挑最优轮次（测试集参与模型选择），因此报告值偏乐观；本项目量化这个偏差有多大，并在干净评估协议下重新回答"卷积+Transformer 到底强多少"。**

**当前进度：环境、数据、目录、文档全部就绪；代码零行，实验零个。** 剩下的全是从写第一行预处理代码开始的活。

**时间：今天 2026-12-08，距提交（2027-01-05）28 天，距 12-15 指导课汇报只剩 7 天。** 这是最大的风险，见 §7。

---

## 1. 三条不可违反的约束

1. **做实验和写论文的主体是学生本人。** 学生的原话是："做实验的主体是我，是你辅助我教我复现，而不是你自己一股脑全部做完了。" 所以：AI 讲原理、给步骤和验收标准、审代码、解释报错、指出方法论问题、校对论文；**不代写完整脚本、不代跑实验、不代写论文正文**。理由很实际：课堂汇报占 20%，老师会现场核实是不是本人做的。
2. **论文 3 人一组**，学生主做实验，另两人分工文献、图表、排版、PPT。组员姓名学号目前未知。
3. **数据与结论不许编。** 所有数字必须来自实际运行；没跑出来的地方写"待填"，不要用"大约 78%"之类的估计去填空。

---

## 2. 已定型的关键决策（不要推翻，除非有实测证据）

| # | 决策 | 内容 | 为什么 |
|---|---|---|---|
| D1 | 题目 | 《运动想象脑电解码中的模型评估偏差：EEG Conformer 的复现与实证分析》 | 课程要求原文 P18 的选题示例就是"生理信号分类任务中的数据划分与模型评估方法讨论"，P6 把"模型训练与评估、数据集划分、过拟合"列为课程核心内容 → 选题分 20 / 创新分 15 都能吃满；且"量化偏差"是可验证的硬结论，比"我复现到了 X%"站得住 |
| D2 | 主线 | 不复述模型，而是审计评估流程 → 量化偏差 → 干净协议下重跑 → 回答模型对比 | 纯"三模型比准确率"撑不起 3000 字论证 |
| D3 | 核心实验设计 | **一次训练，三个口径取模型**：① E 上 argmax（官方口径）② T 内部验证集 argmax（我们的口径）③ 末轮。三个数来自同一份训练日志 | 单变量对照。分别训练三次就变成多变量，差异无法归因 |
| D4 | 三层对照 | L1 = 我们的①口径 vs 论文报的 ~78%（**只做复现校验，不做因果归因**）；L2 = ①vs②（核心，量化选模泄露的偏差）；L3 = 按 session 划分 vs 混池随机划分（量化划分虚高） | 拿自己的数字直接和论文数字相减是混淆变量的典型错误：预处理、训练预算、随机种子都不同，差几个点说不清是谁造成的。学生已经理解并认可这一点 |
| D5 | 不改的东西 | 评价指标（accuracy + Cohen's kappa）、主实验的数据划分（T 训练 / E 测试）、官方全部超参 | 只有"模型选择"这一个环节变了，①②的差才干净 |
| D6 | 预处理 | 用 MNE 重写官方 MATLAB 流程 | 本机装了 MATLAB 但**全盘没有 BioSig 的 `sload.m`**，官方 `preprocessing/BCIIV2a.m` 根本跑不了。差异必须写进论文 |
| D7 | 滤波 | scipy 原样复刻 `cheby2(6,60,[8,80]/250)`，不用 MNE 默认 `filter(4,40)` | 见 §4.3，实测通带窄得多，随手换成 4–40 会让输入变味 |
| D8 | 训练预算 | 官方 2000 epoch 无早停 → 上限 300 + patience 30（监控 val loss） | 2000×9 被试×3 模型在本机跑不完；且官方 2000 轮早就收敛，"盲训 2000 轮"本身就是要讨论的对象 |
| D9 | 统计口径 | 报 9 被试 mean ± std + 逐被试条形图；模型间用**配对 Wilcoxon 符号秩检验**（n=9，非参数） | 小样本、非正态，别用 t 检验 |
| D10 | 算力决策规则（提前写死，免得临时纠结） | 单 epoch ≤8 s → 9 被试×3 模型全做；8–20 s → 9 被试只做 Conformer+消融，EEGNet 缩到 5 被试；>20 s → 6 被试、200 epoch，先保证出图 | — |

**备选题目**（若老师否掉 D1）：B《基于卷积 Transformer 的脑电运动想象分类：EEG Conformer 在 BCI IV-2a 上的复现与对比》（保守，论证深度弱）；C《测试集参与模型选择会高估多少——EEG Conformer 复现中的评估流程分析》（最尖锐，但万一度量出的偏差很小会很尴尬）。已推荐 A 并已按 A 推进。

---

## 3. 目录与文档地图

```
D:\project\EEG_Project\
├─ HANDOFF.md              ← 本文件
├─ README.md               环境、目录、分工（面向学生）
├─ .gitignore              已忽略 data/raw、data/processed、results、figures/*.png、.idea
├─ data\
│  ├─ raw\                 18 个 .gdf（A01T..A09E），原始数据，禁止修改
│  ├─ labels\              18 个 .mat，官方标签
│  └─ processed\           空，等预处理产出 .npy + meta.json
├─ src\
│  └─ models\              空，等写 conformer.py / eegnet.py
├─ third_party\
│  └─ EEG-Conformer-official\   官方实现（conformer.py 最关键），**只读参照，不要改**
│      ├─ conformer.py  conformer_BCIIV2b.py  conformer_seed_1s_5fold.py
│      ├─ preprocessing\  BCIIV2a.m（跑不了，见 D6）等
│      └─ visualization\  CAT / topography / tSNE / utils
├─ references\             Conformer 论文 PDF、EEGNet (Lawhern 2018) PDF
├─ docs\
│  ├─ 复现计划.md           分阶段步骤 + 验收标准 + 时间表 + 风险预案（**接手必读第二份**）
│  ├─ 方案草稿.txt           学生最初写的选题设想（21KB，含 21 天计划、4 人分工）
│  └─ 课程论文要求.docx      课程要求原文（用 bundled python 读，见 §8）
├─ figures\  results\  notebooks\   空/待产出（notebooks\env_check.ipynb 只是环境自检）
└─ .idea\  .acl-recovery\   PyCharm 配置；沙箱 ACL 修复的备份，都不要提交
```

`docs/复现计划.md` 是详细作业指导书：阶段 0–8、每阶段的验收标准、按周时间表、风险预案、答辩自测题。本文件只补充"为什么这么定"和"已经踩过什么坑"。

---

## 4. 已实测的硬事实（可直接引用，不必重验）

### 4.1 环境

```powershell
# 唯一可用的解释器
D:\anaconda3\envs\eeg_conformer\python.exe     # Python 3.10.22
# torch 2.14.1+cu130 / CUDA True / RTX 5060 Laptop 8GB
# mne 1.12.1 / numpy 2.2.6 / scipy 1.15.3 / scikit-learn 1.7.2
# matplotlib 3.10.9 / seaborn 0.13.2 / pandas 2.3.3 / einops 0.8.2
# torchsummary 1.5.1 / tqdm 4.70.1 / ipykernel 7.3.0
# **没有 braindecode**
```

- PATH 上的默认 `python` 是 3.13 + torch CPU 版（无 CUDA、无 mne）→ **所有命令写全路径**，否则会静默变慢或直接报 ImportError。
- 需要读/写 .docx 时用 `C:\Users\15992\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`（含 python-docx 1.2.0）。
- MATLAB 在 `D:\MATLAB\bin\matlab.exe`，但缺 BioSig，官方 .m 跑不了。

### 4.2 数据（BCI Competition IV 2a）

- 9 被试 × 2 session（T 训练 / E 评估）= 18 个 gdf；A01–A09；每 session **288 trial**，4 类各 **72**；250 Hz；25 通道（22 脑电 + 3 眼电）。
- **E session 的 gdf 里没有类别码**（只有 768 和 783）→ E 的标签必须从 `data/labels/*.mat` 的 `classlabel` 字段读，形状 (288,1)，uint8，取值 1–4。
- A01T 的 769–772 事件序列与 `labels/A01T.mat` **逐试次一致率 100%**（已核验，标签可信）。
- **类别码恒定出现在事件 768 之后 500 个采样点（2.0 s）**；官方切窗 `s((Pos+500):(Pos+1499))` = 从类别呈现那一刻起 1000 点（4.0 s）。这是所有代码的地基，切错就全错。

### 4.3 滤波器（论文里值得单独写一段）

官方 `cheby2(6,60,[Wl*2 Wh*2]/fc)`，Wl=4 Wh=40 fc=250，注释声称 4–40 Hz。但 **`cheby2` 的 `Wn` 是阻带边缘（衰减达到 Rs=60 dB 处），不是 -3 dB 截止频率**。实测：

| 衰减 | 实际频率范围 |
|---|---|
| -3 dB | **6.43 – 26.19 Hz** |
| -6 dB | 6.13 – 27.39 Hz |
| -20 dB | 5.26 – 31.54 Hz |

正确复刻（scipy，`sosfiltfilt` 对应 MATLAB 的零相位 `filtfilt`）：

```python
from scipy.signal import cheby2, sosfiltfilt
sos = cheby2(6, 60, [8/125, 80/125], btype='band', output='sos')  # 按 Nyquist=125Hz 归一
x = sosfiltfilt(sos, x, axis=-1)
```

用 MNE 的 `filter(4, 40)` 会得到与论文不同的输入 → 复现数字对不上，别踩。

### 4.4 模型（已实测参数量）

| 模块 | 参数量 | 占比 |
|---|---|---|
| PatchEmbedding | 38,000 | 4.8% |
| Transformer Encoder | 118,320 | **15.0%** |
| Classification Head | 633,496 | **80.2%** |
| 合计 | **789,816** | 100% |
| 去掉 Transformer 的消融版 | **671,496** | — |

- `PatchEmbedding` 输出 (b, 61, 40) → 展平 **2440**（=61×40，仅在 1000 点窗口下成立）；`ClassificationHead.fc` 把 `2440` 和 `4` 写死。
- **`Conformer.forward` 返回二元组 `(x, out)`**，直接当 logits 用会报错。
- 参数量分布是个真洞察：消融掉 Transformer 若掉分，**不能**归因于"容量不够"，因为 80% 参数在分类头。这句能进论文讨论章。

### 4.5 官方代码的已知缺陷（审稿素材）

`third_party/EEG-Conformer-official/conformer.py`：

- **无验证集；每个 epoch 在测试集 E 上算 acc，用 bestAcc 保留模型 → 测试集参与模型选择（信息泄露）。** 这是全文的立论基础。
- 2000 epoch 盲训，无早停。
- `self.root = '/Data/strict_TE/'`（写死的 Linux 路径，必须改）。
- `torch.cuda.FloatTensor` 老写法（新版本 torch 会报错或警告，改用 `torch.cuda.FloatTensor` 的替代写法）。
- `ExP.__init__` 直接 `open('./results/log_subject%d.txt')` → **`results/` 目录必须先建好**，否则一进来就崩。
- `interaug`：按类别把 8×125 点片段重排拼接做增强，batch=72（每类 18）。
- 标准化用的是训练集统计量 —— **这点官方是对的**，保持一致。

---

## 5. 进度表

| 项 | 状态 |
|---|---|
| 环境（conda + CUDA + MNE） | ✅ 已验 |
| 数据完整性（18 gdf + 18 mat） | ✅ 已验 |
| 事件对齐规则（768+500 / 1000 点 / E 标签来源） | ✅ 已确认 |
| 目录整理 | ✅ 完成（paper/、datasets/、EEG-Conformer-original/ 已归并到新结构） |
| 课程要求提取与拆解 | ✅ 完成，见 README 与本文 §6 |
| 选题与主线 | ✅ 已定（D1–D5） |
| 复现计划文档 | ✅ `docs/复现计划.md` |
| **预处理脚本** | ❌ 未开始 |
| **模型代码** | ❌ 未开始（`src/models/` 空） |
| **任何实验数字** | ❌ 零 |
| 选题是否已按要求在 12-1 前提交在线表格 | ⚠️ **未知，必须问学生** |
| 组员姓名/学号 | ⚠️ 未知 |
| 单 epoch 耗时实测 | ❌ 未做（D10 依赖它） |
| 论文大纲 / 图表清单 | ⚠️ 复现计划 §9 有一版按"三模型对比"排的图表清单，**需按"评估偏差"主线重排** |

---

## 6. 课程硬要求（已从 docx 提取，别重读原文）

- 论文正文 **3000–5000 字**（不含参考文献和附录）；3 人一组共 18 组；论文占总评 20%，**课堂汇报（PPT 答辩）占 20%**，第 17–18 周答辩。
- 结构：题目 / 摘要(200字) + 关键词(3–5) / 引言 / 正文（概念与方法、应用现状、案例分析或实验过程、结果讨论）/ 讨论（技术局限、数据与伦理、未来展望）/ 结论 / 参考文献 / 附录（可选）。
- 实验型必须写清：数据来源、划分方式、评价指标、实验设置；**必须讨论过拟合、欠拟合、数据集划分、模型评估**（缺一项直接扣分）。
- 格式：中文；宋体小四、1.5 倍行距；一级标题黑体四号、二级黑体小四；图表编号+标题+来源；公式编号+来源；参考文献 GB/T 7714，**10–15 篇，含英文和近三年**。
- 封面 8 项：课程名称/论文题目/姓名/学号/专业/班级/指导教师/提交日期。
- 交 PDF + Word，命名 `学号-姓名-人工智能导论课程论文`；纸质版首页贴"深圳大学考试答题纸"。
- **AI 辅助使用须在附录声明。**
- 评分：选题相关性 20 / 内容理解与论证 30 / 文献调研与引用 20 / 结构与表达 15 / 学术规范与创新 15。
- 时间线：12-01 报选题（已过）→ 12-15 汇报指导课 → 01-05 提交（逾期最高 60 分）。

---

## 7. 下一步：按优先级

### P0（本周内，12-08 → 12-14）：必须跑通单被试全流程
12-15 是指导课汇报，**哪怕数字难看，也必须"能跑通 + 有一张曲线图"**，不能"代码还没跑过"。最小闭环：

1. 事件对齐 + 切窗（`data/processed/A01T.npy`，验收：形状 (288,22,1000)、标签 1–4 各 72、无 NaN/Inf）
2. 滤波复刻 + 频响曲线图（这张图直接进论文）
3. Conformer 前向走通（验收：logits (B,4)、参数量 789,816）
4. A01 跑 10 epoch（验收：loss 下降、显存 <8GB、**记录秒/epoch**）
5. 用秒/epoch 套 D10 规则，定最终规模

### P1（12-15 → 12-22）：主实验
- A01–A09 × Conformer，一次训练三种口径取数（D3）
- 消融版 + EEGNet 对照
- 逐被试 acc、混淆矩阵、训练曲线

### P2（12-22 → 12-29）：加分实验 + 结果表
- 划分协议对比（只做 2 个被试、C1 按 session vs C2 混池随机 5 折即可）
- 汇总表：mean±std、Wilcoxon
- 重排图表清单 → 论文大纲

### P3（12-29 → 01-04）：写作与提交
- 引言/方法/实验/讨论/结论，按 §6 格式逐条核对
- 附录声明 AI 辅助、贴关键代码

### 待问学生（接手第一件事）
1. 选题在 12-01 前提交了吗？提交的题目原文是什么？（若已提交且与 D1 不同，以已提交的为准，别改）
2. 组员姓名学号？分工怎么定的？
3. 12-15 指导课要讲多久、要不要 PPT？
4. 手上有多少可支配的连续时间（每天几小时）？这决定 D10 取哪档。

---

## 8. 环境陷阱（都踩过，别重踩）

### 8.1 DSH 沙箱：不能删/改已存在的文件
`workspace-write` 模式下，**删除或重命名项目里已存在的文件/目录会报"访问被拒绝"**；新建文件、复制、删除自己新建的文件都正常。要动老文件必须用 `danger-full-access`（会弹审批，需向学生说明理由）。这不是权限坏了，别去修 ACL。

### 8.2 别用 `Move-Item -Force` 覆盖已存在的目标
`Move-Item -Force` 到已存在的目标路径时，会**先删掉目标**再移动源；如果源被别的进程占用，移动失败，结果目标文件被删了、源还在。本项目因此丢过一次 `docs/课程论文要求.docx` 的副本（后来重新复制了）。正确做法：先比 SHA256 确认一致，再删多余的；或者先删目标、再移动。

### 8.3 文件被占用时先请学生关窗口
Word/WPS 打开 docx 会产生 `~$xxx.docx` 锁文件，此时既不能删也不能移。同理，PyCharm 或资源管理器把某个目录当工作目录打开时，该目录删不掉（会报"正由另一进程使用"）。遇到这种错误，让学生关窗口，不要绕路。

### 8.4 ACL 修复记录（历史，已完成，勿再动）
早期所有命令报 `windows-acl workspace grant failed: Win32Error: SetNamedSecurityInfoW failed (Win32 5)`，用 `diagnose-windows-sandbox-acl.ps1`（需 `--ExecutionPolicy Bypass` 经 `powershell.exe` 子进程，且需 danger-full-access）修过两轮，`D:\project\EEG_Project` 的 WRITE_OWNER 已由 false 变 true。备份在 `.acl-recovery\`（`acl-backup-98b0497849a8427aa41c51d267c1db9d.json` + 同名 `.ps1` 回滚脚本）。

### 8.5 读 docx 用 bundled python
```powershell
C:\Users\15992\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe
```
（含 python-docx 1.2.0；conda 环境里没有）内容已提取进 §6，一般不必再读。

---

## 9. 接手 AI 的工作约定

- **风格**：学生是生医工背景，不是计算机专业。讲原理要落到"这个东西解决什么问题"，别堆术语；给代码要给骨架 + 验收标准，让他自己填。
- **不要一次给整个脚本。** 一次给一个函数或一个模块的骨架，配一条他能自己跑的验证命令。
- **报错先要全文。** 让他把 stderr 完整贴出来，不要凭"常见错误"猜。
- **每个阶段先给验收标准再让他动手**，否则他不知道什么叫"跑通了"。
- **审代码时优先挑这三类问题**：数据泄露（标准化/选模/增强用了测试数据）、维度不对齐（2440、1000 点、22 通道）、随机性没固定（种子、shuffle、可复现）。
- **论文措辞**：不要替他写句子，给"这段要说明什么 + 常见错误写法"。
- **诚实优先**：结果不理想就如实写，本篇论文的立论本来就是"发现别人的数字偏乐观"，自己的数字难看反而有说服力。

---

## 10. 常用命令

```powershell
# 环境自检
D:\anaconda3\envs\eeg_conformer\python.exe -c "import torch,mne;print(torch.__version__,torch.cuda.is_available(),mne.__version__)"
# 期望：2.14.1+cu130 True 1.12.1

# 读一个 session 看事件（示例）
D:\anaconda3\envs\eeg_conformer\python.exe -c "import mne,numpy as np;raw=mne.io.read_raw_gdf(r'data/raw/A01T.gdf',preload=False);ev,_=mne.events_from_annotations(raw);import collections;print(sorted(collections.Counter(ev[:,2]).items()))"

# 参数量核对（前提：src/models/conformer.py 已写好）
D:\anaconda3\envs\eeg_conformer\python.exe -c "import sys;sys.path.insert(0,r'src/models');import torch;from conformer import Conformer;m=Conformer();print(sum(p.numel() for p in m.parameters()))"
# 期望：789816（消融版 671496）
```

---

## 11. 已知的坑，一句话版

- E session 没类别码 → 标签只能读 .mat。
- 事件在 768 之后 500 点 → 切窗起点是 `onset_768 + 500`，不是 `onset_768`。
- `Conformer.forward` 返回元组 → 取 `out`。
- 展平后是 2440 → 换窗长/通道数必须同步改分类头。
- `results/` 目录不存在会让官方代码一进来就崩。
- loader 是 `torch.utils.data.DataLoader`，`batch 72` 是"每类 18"的意思，别按 288/72=4 个 batch 想。
- 官方预处理用 MATLAB BioSig，本机跑不了 → MNE 重写。
- 那个 `cheby2` 不是 4–40 Hz。
- 算力：RTX 5060 Laptop 8GB，9 被试 × 3 模型 × 300 epoch **不可能**全跑完，先测秒/epoch（D10）。
