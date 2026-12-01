# PicoVLM

一个 **5.89 亿参数**的多模态小模型（SigLIP-base + Qwen2.5-0.5B，**只用 8GB 笔记本显卡**训），
以及围绕它的一个受控实验：

> **小模型看图答错，是因为"看不见"，还是因为"不看图"？**

- 看不见 → **acuity**（字形进到模型输入时只剩几个像素）
- 不看图 → **prior**（模型从训练分布里学到的答题偏好）

项目把两者做成可独立操纵的变量，用 **2×2** 设计拆开，再用三种干预去修，
最后诚实地报告"哪些起了作用、哪些没起作用"。

> 硬件：**RTX 4060 Laptop 8GB / 32GB RAM / Windows 11 / 无 WSL**。
> 所有数字都在这一台机器上实测，环境快照见 [ENVIRONMENT.md](ENVIRONMENT.md)，
> 结论与证据的对照见 [stage9_report/CLAIMS.md](stage9_report/CLAIMS.md)。

---

## 结论（先看这个）

在 pilot 规模（dev_test 每格 20 族）上，SFT 之后：

| 条件 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 |
|---|---:|---:|---:|---:|
| 正确图 | **0.950** | **0.000** | **1.000** | 0.100 |
| 错配图（同一张图换成别的样本） | 0.950 | 0.050 | 1.000 | 0.050 |
| 只有问题（灰图） | 0.100 | 0.150 | 0.150 | 0.150 |

1. **换掉图，答案几乎不动。** 80 对里只有 1 对各不相同（正确图独有 1、错配图独有 1，
   McNemar 精确检验 **p = 1.0**）→ 主导信号是先验，不是图像。
2. **冲突格全灭**（0.00 / 0.10），而盲基线在同格恰好是 1.00 / 0.00 —— 模型学会了训练集里的统计规律。
3. **但视觉不是完全没用**：把图换成灰图，四格全部塌到 0.1–0.15。所以它"看了"，只是没有"用来看答案"。

两条独立的旁证（详见 [reports/REPORT_2.0.md](reports/REPORT_2.0.md)）：
- 视觉记忆的页内召回 recall@1 = **0.083**（冻结 SigLIP + 平均池化，失败）
- 局部放大实验：salient 0.542 vs full 0.583，**−0.042**（不显著）→ **acuity 不是当前瓶颈**

一条更狠的探索性证据（E5，[reports/ood_sft_ood.md](reports/ood_sft_ood.md)）：
把**同一批题**的图换个画风（衬线字体 / 全框 / 双轴网格 / 另一套配色）重画，
准确率从 0.512 掉到 **0.000**，97.5% 的输出是**空串**（McNemar p = 9.1e-13）。
237 步的 pilot 学到的是训练分布的表面统计——这条比 2×2 更能说明它有多脆。

这些结论不是**种子噪声**：只换训练种子（17 → 23）重训重评，四格与总体几乎不动
（Δ +0.013，McNemar p = 1.0，[compare_sft_dev_vs_sft_dev_seed23.md](reports/compare_sft_dev_vs_sft_dev_seed23.md)）。

但**端到端重训会漂**，这一条必须一起读：2026-11-29 用同一份 full 数据、同一套超参把"对齐 → SFT"
整条链重跑两次（一次对齐未固定种子、一次全链 `--seed 17`），冲突格从 0.580 / 0.558
掉到 **0.282 / 0.272**（run2；McNemar n=1,248，仅新 63 / 仅旧 223，**p = 3.9e-22**）
和 **0.429 / 0.429**（run3）。三次同配方训练的冲突格是 **0.282 / 0.429 / 0.580**，
一致格是 0.965 / 0.990 / 0.984——**冲突格 ±0.15，一致格 ±0.01**。
根因是第一次重训时对齐阶段没固定随机种子（连接器初始化与 shuffle 吃全局 RNG），
SFT 于是收敛到"更靠先验"和"更靠图像"两个解；已给 `stage3_train/align.py` 加 `--seed` 并写进 `meta.json`。
**结论的方向（先验主导、acuity 不是瓶颈、模型看得到图）三次训练都成立，格子里的数字要带 run 说。**
完整记录见 [TRAINING_REPORT.md](TRAINING_REPORT.md)。

同一套模型换到**大 15.6 倍的 held-out 测试集**（`data/full`，每格 312 族）上复现：

| 格 | acc | Wilson 95% |
|---|---:|---|
| 易·一致 | 0.968 | [0.942, 0.982] |
| 易·冲突 | 0.029 | [0.015, 0.054] |
| 难·一致 | 0.952 | [0.922, 0.971] |
| 难·冲突 | 0.051 | [0.032, 0.082] |

先验效应 **+0.939**（bootstrap [+0.910, +0.966]），acuity 效应 **+0.016**（[−0.014, +0.048]，跨 0）。
结论不变，CI 窄一个量级 → RQ1 不是 80 条样本的偶然。

### full 规模重训：结论**反转**（本项目最重要的一条）

把训练数据从 156 条扩到 **19,998 条**、步数从 237 扩到 **2,500**（`configs/align_full.yaml` → `configs/sft_full.yaml`），
同一套评测在 `dev_test`（每格 312 族）上重跑：

| 条件 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 |
|---|---:|---:|---:|---:|
| 正确图 | 0.965 | **0.580** | 0.939 | **0.558** |
| 错配图 | 0.522 | 0.186 | 0.513 | 0.247 |
| 只有问题（灰图） | 0.163 | 0.061 | 0.157 | 0.051 |

- 先验效应 **+0.950 → +0.385**（bootstrap [+0.325, +0.444]）；VDR 从 0.03/0.05 升到 **0.58/0.56**。
- 换图不再"无所谓"：correct 0.760 vs mismatched 0.367，577 对 vs 86 对，McNemar **p = 3.5e-90**。
- acuity 效应仍 **+0.026**（[−0.008, +0.060]，跨 0）→ "acuity 不是瓶颈"在两种规模下都成立。

所以 pilot 阶段"不看图、冲突格全灭"的结论，**至少有相当一部分是小数据 + 短训练的产物**，
而不是架构的固有性质。这条修正比原结论更值钱：它说明这个实验设计能分辨"模型能力"与"训练预算"。

### locked_test 一次性开封（最终数字）

最终模型（full 重训）在从未参与过任何调参的 `locked_test` 上开封一次，
5,000 条 / 每格约 1,250 族（`outputs/eval/final_locked/UNSEALED.json` 留痕：时间、git commit、预测文件 sha256）：

| 格 | acc | Wilson 95% |
|---|---:|---|
| 易·一致 | 0.947 | [0.933, 0.958] |
| 易·冲突 | 0.577 | [0.550, 0.604] |
| 难·一致 | 0.942 | [0.928, 0.954] |
| 难·冲突 | 0.584 | [0.556, 0.611] |

prior_effect **+0.370**（bootstrap [+0.340, +0.400]）、acuity_effect **+0.005**（[−0.013, +0.023]，跨 0）；
换图 0.763 vs 0.342，2,401 对 vs 300 对，McNemar **p < 1e-300**。
与 dev_test 上的 full 重训结果（0.965/0.580/0.939/0.558）一致，说明结论不是调参调出来的。

### RQ2：三种干预都没跑赢"只多训一会儿"

从 `sft_full` 出发，四臂共用同一批 2,000 条样本、各 1,500 步，只变"喂什么数据"：

| 臂 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | vs 对照 |
|---|---:|---:|---:|---:|---|
| plain（对照） | 0.929 | 0.577 | 0.946 | 0.538 | — |
| 课程 | 0.933 | 0.551 | 0.942 | 0.529 | p = 0.16 |
| 反事实增广 | 0.923 | **0.596** | 0.913 | **0.577** | p = 0.60 |
| 冲突加权 GRPO | 0.965 | 0.571 | 0.939 | 0.554 | p = 0.25 |

三种干预相对对照全部 n.s.；反事实增广是唯一"冲突格升、一致格降"的臂（方向对、幅度不够）；
GRPO 200 组里 **190 组奖励全同**，只产生 10 次有效更新。详见 [reports/RQ2_ARMS.md](reports/RQ2_ARMS.md)。

### 遮挡忠实度：它看的是**正确的那根柱子**

换图测试只能证明"图有用"，证明不了"用的是对的地方"。所以又做了遮挡：只取 `maxcat`
（答案就是最高的那根柱子）+ 单序列柱状图，共 312 条，重渲染拿到每根柱子的像素 bbox，
分别遮住**答案柱**与**随机另一根柱**：

| 条件 | 准确率 | 95% Wilson |
|---|---:|---|
| 原图 | **0.712** | [0.66, 0.76] |
| 遮答案柱 | **0.603** | [0.55, 0.66] |
| 遮随机柱 | **0.712** | [0.66, 0.76] |

掉点全掉在正确位置：遮答案柱 −0.109、遮随机柱 **0.000**，忠实度 **F = +1.000**；
配对检验 37 对 3，McNemar **p = 2.0e-08**（[reports/occlusion_sft.md](reports/occlusion_sft.md)）。

这条和 RQ1 并不矛盾，合起来才是完整的：**它看得见、也看对了地方，只是当眼睛和先验打架时选择先验。**
（冲突格 0.58 vs 一致格 0.95，就是这么来的。）

### 外部基线：同测试集上，3.38M 可训练参数赢过现成的 500M 指令 VLM

最容易被质疑的一点是"你不就是赢了自己的消融"。所以把两个现成小 VLM 拉到**同一份
`dev_test`（1,248 条、每格 312 族）、同一句问题、同一套判分**上跑了一遍
（[reports/EXTERNAL_BASELINE.md](reports/EXTERNAL_BASELINE.md)）：

| 模型 | 可训练参数 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior 效应 | acuity 效应 |
|---|---:|---:|---:|---:|---:|---|---|
| **PicoVLM**（本项目） | 3.38M | **0.984** | **0.429** | **0.978** | **0.429** | +0.554 | +0.006 |
| SmolVLM-500M-Instruct | 500M（预训练） | 0.728 | 0.304 | 0.494 | 0.154 | +0.423 | **+0.234** |
| SmolVLM-256M-Instruct | 256M（预训练） | 0.048 | 0.058 | 0.003 | 0.000 | −0.010 | +0.045 |

配对 McNemar（同实例，n=1,248）：vs 500M **Δ +0.285，p = 1.2e-62**；
vs 256M Δ +0.678，p = 1.2e-239。换图检验两边都显著（本项目 0.705→0.369、p=3.0e-90；
500M 0.420→0.217、p=2.5e-30）。

三个要如实写进结论的读法：

1. **不是"我们的模型更强"**：SmolVLM 没在这个分布上训过，这是"分布内 vs 分布外"的对比，
   赢是应该的；真正的信息是**差距有多大**（500M 预训练模型在我们自己的测试集上只有 0.420）。
2. **500M 的 acuity 效应是 +0.234**（易格 0.304 → 难格 0.154），说明它栽在"小字"上；
   而我们 +0.006 —— 这条反过来印证了 RQ1：**我们的模型不是看不见，是被先验带偏**。
3. **256M 基本不会做**（冲突格 0.000，严格判分全 0），所以"随便找个 VLM 也能做"不成立——
   这个任务的形态（读图取数 + 强先验 + 小答案空间）需要专门的对齐训练。

### 多重比较：Holm 校正后仍然成立

报告里有至少六个"结论性" p 值，一起读会膨胀族错误率，所以统一做 Holm 校正
（[reports/REPORT_2.0.md](reports/REPORT_2.0.md) §16）：换图 3.0e-90 → 1.2e-89、
画风迁移 9.1e-13 → 1.8e-12、遮挡 2.0e-08 → 2.0e-08、外部基线 1.2e-62 → 3.5e-62，
**四条在 α=0.05 下都仍然显著**。

---

## 一分钟跑通（CPU 即可，不下载权重）

```bash
python -m stage1_data.build --profile pilot --seed 17   # 生成数据（约 1 分钟，636 族）
python -m stage1_data.verify_stage1                     # 14 项数据验收
python -m stage2_model.verify_stage2                    # 连接器 / loss 掩码 / 前向
python -m stage4_eval.run --model prior --suite dev_test # 盲基线答题（0 显存）
python -m stage9_report.collect                         # 汇总 -> reports/REPORT_2.0.md
python -m stage9_report.figures                         # 出图 -> reports/figs/*.png
python -m stage8_system.run_all                         # 全阶段验收矩阵（也可用 verify --profile core）
```

最后一条把每个阶段的 PASS/FAIL/SKIP 汇总到 `outputs/acceptance.md`，
**任何 FAIL 都会让退出码变成 1**，可以直接挂 CI。

需要 GPU 的部分（约 3.5GB 峰值）：

```bash
python -m stage3_train.align --max-steps 60            # 只训 connector，~45s
python -m stage3_train.sft --max-steps 237             # LoRA SFT，~4min
python -m stage4_eval.run --model sft --suite dev_test  # 2×2 评测
python -m picovlm.cli --image data/synth/images/x.png --ask "Which category has the highest value?"
```

---

## 目录（每个 stage = 代码 + 讲解 + 作业 + 答案 + 验收）

| 目录 | 内容 | 关键产出 |
|---|---|---|
| `picovlm/` | 跨阶段共享：契约、判分、统计、连接器、模型组装、CLI | `schema.py` `answers.py` `stats.py` `model/` `cli.py` |
| `stage0_env/` | 环境体检 + 显存/延迟基准 | `ENVIRONMENT.md`、`outputs/bench/` |
| `stage1_data/` | 合成图表引擎：渲染、出题、冲突对、**实测** acuity | `data/synth/*.jsonl`、`datacard.json`、`acuity_thresholds.json` |
| `stage2_model/` | ViT + connector + LLM 组装，loss 掩码不变量 | `stage2_model/check_loss_mask.py` |
| `stage3_train/` | connector 对齐 → LoRA SFT | `outputs/ckpt/{align,sft_pilot}/` |
| `stage4_eval/` | 2×2 评测、按族 bootstrap、McNemar | `outputs/eval/<run>/`、`reports/eval_*.md` |
| `stage5_intervene/` | 课程 / 反事实增广 / GRPO / RFT | `reports/compare_*.md` |
| `stage6_ablation/` | 连接器与 token 预算的显存/延迟权衡 | `reports/budget_*.md` |
| `stage7_memory/` | 视觉检索记忆（多页 RAG + 引用） | `reports/memory_*.md` |
| `stage8_system/` | 一键验收矩阵 | `outputs/acceptance.md` |
| `stage9_report/` | 结果汇总、报告、声明↔证据对照 | `reports/RESULTS.json`、`REPORT_2.0.md`、`CLAIMS.md` |

每个 stage 目录下都有：
- `README.md` —— 这一阶段解决什么问题、代码怎么读、坑在哪
- `homework/README.md` —— 作业题目与提交要求
- `homework/HWx_提示.md` —— 参考答案与验收标准
- `homework/hw*.py` —— 带 TODO 的骨架，`python homework/hwX.py` 自查

---

## 五条不能破的规矩

1. **每个比例都带 95% 区间。** Wilson 区间；样本 20 条也照给，不虚。
2. **每个"变好了"都是同实例配对比较。** 胜/负/平 + McNemar 精确检验，不用两个总数相减；
   效应量的置信区间按 **family 整簇 bootstrap**，因为同一张图的多个问题是相关的。
3. **acuity 是量出来的，不是查表查出来的。** 渲染后按文字 bbox 裁块、数着墨行高，
   记录"原图 / 模型输入"两个尺度；档位按模型输入侧的实测像素预注册分箱。
4. **负结果照写。** GRPO 在 8GB 上组内几乎无梯度、视觉召回失败、放大没用 ——
   这些都在报告里单独成节，且和正结果并列。
5. **不含本机绝对路径。** 所有路径都相对项目根（`picovlm/config.py` 的 `ROOT`），
   数据/输出位置由环境变量 `PICOVLM_DATA`、`PICOVLM_OUT` 覆盖；
   `verify_stage0` 的 `portable-paths` 会扫描受版本控制的文件，混进盘符路径直接失败。

## 判分口径

严格（逐字相等）与宽松（数值 5% 容差、布尔同义词、金标作为独立 token 出现）两套同时记。
两者的差值本身是证据：**格式在漂** vs **能力在涨**。

---

## 一句话架构

```
图 1152²  ──resize──▶ 384²  ──SigLIP(冻结, 93M)──▶ 576 patch
                                                      │
                                          connector(2.3M, 只训它)
                                                      ▼
                                     Qwen2.5-0.5B(494M) + LoRA(r=8, 1.08M)
                                                      ▼
                                               "A"（≤8 token）
```

- 可训练参数：connector **2.30M** + LoRA **1.08M** ≈ **3.4M**（总参数 589.5M）
- 单图单问：视觉 576 token + 文本 ~15 token；延迟 ~450ms；峰值显存 **~2.1GB**（前向）/ **3.8GB**（SFT）
- 三个连接器都实现了：`mlp`(576 token) / `resampler`(64) / `pixelshuffle`(144)，用于 iso-token 对比

---

## 文档地图

| 想知道 | 看 |
|---|---|
| **项目介绍（可直接贴简历/投递，含 11 张图）** | [PICOVLM_项目介绍.md](PICOVLM_项目介绍.md) |
| **这个项目讲给面试官听**（设计/架构/亮点/适配方向） | [PROJECT_INTRO.md](PROJECT_INTRO.md) |
| **面试官会怎么问、怎么答**（按章节 + 具身/VLA 专场 + 压力题） | [INTERVIEW_QA.md](INTERVIEW_QA.md) |
| 项目怎么一步步做、时间怎么排 | [PicoVLM 项目规划 2.0.md](PicoVLM%20项目规划%202.0.md) |
| 每个命令干什么、要多久、吃多少显存 | [RUNBOOK.md](RUNBOOK.md) |
| 实验结论与数字 | [reports/REPORT_2.0.md](reports/REPORT_2.0.md) |
| **一次完整重训的过程记录**（为什么训、训了什么、中途发生了什么） | [TRAINING_REPORT.md](TRAINING_REPORT.md) |
| **30 天学习计划**（每天 4 小时，从读代码到能接受面试） | [STUDY_PLAN_30D.md](STUDY_PLAN_30D.md) |
| 简历条目 ↔ 证据 | [stage9_report/CLAIMS.md](stage9_report/CLAIMS.md) |
| 复试问答 | [stage9_report/deliver/](stage9_report/deliver/) |
| 这台机器的真实环境 | [ENVIRONMENT.md](ENVIRONMENT.md) |

> 历史文档 `PicoVLM_项目规划.md` 是 1.0 版（按"从零训 5 亿参数"设计），
> 已被 2.0 取代，仅作演进记录保留；里面的数字不要引用。
