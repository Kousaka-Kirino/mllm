# PicoVLM：用受控实验回答「小多模态模型到底看没看图」

**负责人：Kirino**

# **项目简介**

这是一个偏 research 的项目。它不追求把模型做大，而是用一台 **8GB 显存的笔记本**，把「多模态模型为什么答错」这件事拆成可以被实验区分的两个原因：**看不见（acuity）** 和 **不看（prior）**。底座是预训练的 `SigLIP-base-patch16-384`（93M，冻结）加 `Qwen2.5-0.5B-Instruct`（494M），中间接一个可训练连接器；全模型 589.5M 参数，**真正训练的只有 3.38M**（连接器 2.30M + LoRA 1.08M）。所有实验都在自建的合成图表上做，因为只有合成数据才能把「先验」和「 acuity」这两个变量独立操纵。

项目的核心不是「训一个模型」，而是**搭一条能反复产出可核查结论的实验流水线**：数据合成 → 模型组装 → 两阶段训练（连接器对齐 → LoRA SFT）→ 四条件评测 → 干预实验（课程 / 反事实增广 / GRPO / RFT）→ 外部基线与忠实度检验 → 统计校正 → 报告。每个环节都有单元测试、验收脚本和可复现的随机种子。

在工程实现层面，项目按 **10 个 stage** 组织（`stage0_env` 到 `stage9_report`），每个 stage 都包含「代码 + 讲解 README + 作业 + 参考答案 + `verify_stageN` 验收」；`python -m stage8_system.verify --profile full` 一条命令跑完 **80 项检查**，`pytest` 29 个单测，报告里的每个比例都能在 `reports/RESULTS.json` 里找到来源。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart LR
    A["① 数据层<br/>渲染 · 出题 · 实测 acuity<br/>family 划分 80/10/5/5"] --> B["② 模型层<br/>SigLIP 93M（冻结）<br/>连接器 2.30M · Qwen 0.5B<br/>LoRA 1.08M"]
    B --> C["③ 训练层<br/>连接器对齐 1,250 步<br/>LoRA SFT 2,500 步"]
    C --> D["④ 评测层<br/>2×2 四条件 · Wilson CI<br/>聚类 bootstrap · McNemar"]
    D --> E["⑤ 工程层<br/>80 项验收 · 26 条声明<br/>数字可溯源"]
    A -.-> X["合成图表 + 四类先验<br/>锁定测试集一次性开封"]
    D -.-> Y["负结果：GRPO 无梯度<br/>OOD 崩溃 · 检索失败"]
```

# **适合复试方向**

「人工智能」

「多模态大模型」

「模型评测与分析」

「大模型工程化」

# 亮点

- **完整的多模态训练链路，不是调 API**

  从 `pixel_values` 的归一化、`<image>` 前缀拼接、loss 掩码（576 个视觉位必须 `-100`）、EOS 收尾，到两阶段训练与 LoRA 挂载，全部手写并留下不变量测试。`stage2_model/check_loss_mask.py` 用 9 条断言把「只在答案 token 上算 loss」这件事钉死——这是新手最容易写错、又最容易被面试官追问的一处。

  ```mermaid
  flowchart LR
      IMG["图片 384×384"] --> PATCH["16×16 patch<br/>576 个 token"] --> CN["连接器<br/>576→896 维"] --> VIS["视觉 token<br/>占位置、不监督"]
      TXT["问题文本"] --> EMB["词嵌入"] --> CAT["序列拼接<br/>[视觉][文本][答案]"]
      VIS --> CAT --> LLM["Qwen2.5-0.5B<br/>LoRA"] --> OUT["答案 + EOS"]
      CAT -. "labels = -100" .-> MASK["视觉位与 prompt 位<br/>不参与 loss"]
  ```

- **会做受控实验：2×2 设计 + 预注册 + 分层结论**

  自己造数据的最大风险是「自己骗自己」。所以整个评测是 **2×2 的组间设计**：横轴「字形是否看得清（acuity 易 / 难）」，纵轴「先验是否与图上事实冲突（一致 / 冲突）」，每格至少 200 个独立 `family`。阈值（6.5 px / 4.5 px / 3.0 px）在造全量数据之前就写死，`data/acuity_thresholds.json` 冻结后才允许扩数据。

  ```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart TD
    S["同一批样本，四格分开评"] --> A["① 先看『一致格』"]
    A -->|"≈ 盲基线"| A1["模型还没学会任务<br/>先回训练排错"]
    A -->|"明显高于盲基线"| B["② 再看『冲突格』"]
    B -->|"低"| B1["先验主导<br/>答的是训练集统计，不是图"]
    B -->|"也高"| B2["真读图<br/>先验没压过视觉"]
    B1 --> C["③ 最后看『易格 − 难格』"]
    B2 --> C
    C -->|"gap 大且 CI 不跨 0"| C1["acuity 是瓶颈<br/>该动字号 / 裁剪 / 分辨率"]
    C -->|"gap ≈ 0，CI 跨 0"| C2["acuity 不是瓶颈<br/>该动数据分布与训练目标"]
```

- **统计不糊弄：每个结论都带区间和检验**

  Wilson 区间、按 `family` 整簇重采样的 bootstrap（同一张图的多个问题相关，不能按样本独立重采）、同实例配对 McNemar 精确检验、六个结论性 p 值统一做 Holm 校正。一个典型例子：换图实验里 1,248 对中只有 63 对翻转、223 对反向，McNemar `p = 3.9e-22`——这种表述比「准确率掉了 0.13」有力得多。

- **负结果照写，而且写进简历**

  GRPO 在这套 8GB 配置下 200 组里 162–190 组奖励完全相同、组内优势恒为 0，有效更新只有 10–38 次，相对基座 Δ+0.001~0.002（`p = 0.69~1.0`）；课程学习与反事实增广相对「同样本多训 1,500 步」的对照臂全部不显著；视觉检索 recall@1 只有 0.083；放大裁剪反而不升反降（−0.042）。这些都在报告里单独成节，与正结果并列。

- **8GB 单卡也能做完整研究，靠的是账算清楚**

  推理峰值 1,340 MiB、训练峰值 3,770 MiB（SFT）、对齐峰值 5,850 MiB；bs=1 + 梯度累积 16 + 梯度检查点 + 冻结 ViT + LoRA，逐项标出代价。文章里给的是**可训练参数量 3.38M**，而不是把 589.5M 说成「我训了 5 亿参数」。

- **可核查：80 项验收 + 26 条声明逐条溯源**

  `stage9_report/CLAIMS.md` 把每条简历式声明映射到「来源文件 + 数字」；`verify_stage9` 会扫描报告里所有三位小数，任何一个在 `RESULTS.json` 里找不到就 FAIL。

# **系统架构**

## 一张图看懂数据流

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart TB
    subgraph S1["stage1_data · 数据引擎"]
        direction LR
        R1["render.py<br/>三种图 · 两套画风"] --> R2["make.py<br/>六种题型"]
        R2 --> R3["conflict.py<br/>四类先验成对构造"]
        R3 --> R4["measure.py<br/>实测字形像素"]
        R4 --> R5["build.py<br/>family 划分 + datacard"]
    end
    subgraph S2["stage2_model · 模型"]
        M1["vision.py<br/>FrozenVisionTower"] --> M2["connectors.py<br/>三种连接器"]
        M2 --> M3["vlm.py<br/>拼接 / 前向 / 生成"]
    end
    subgraph S3["stage3_train · 训练"]
        T1["align.py<br/>只训连接器"] --> T2["sft.py<br/>LoRA + 连接器"]
    end
    subgraph S4["stage4_eval · 评测"]
        V1["run.py<br/>四条件推理"] --> V2["analyse.py<br/>四格 + 效应"]
        V2 --> V3["report.py<br/>Markdown + grid.json"]
        V4["occlusion.py<br/>遮挡忠实度"] --> V3
        V5["external.py<br/>外部基线"] --> V3
    end
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S5["stage5_intervene · 干预<br/>课程 / 反事实 / GRPO / RFT"]
    S6["stage9_report · 汇总<br/>RESULTS.json → 报告 → 声明"]
    V3 --> S5
    V3 --> S6
```

## 模型侧：三个数字

三种连接器的取舍（同一批数据、只换连接器）：

| 连接器 | 视觉 token | 参数量 | 单图延迟 | 峰值显存 | 说明 |
|---|---:|---:|---:|---:|---|
| MLP（2 层） | 576 | 2.30M | 76 ms | 1,340 MiB | 主实验用，信息无损、token 最多 |
| Perceiver Resampler | 64 | 20.04M | 40 ms | 1,219 MiB | token 最省，但要学交叉注意力、参数反而最多 |
| PixelShuffle 2×2 | 144 | 2.75M | 41 ms | 1,207 MiB | 纯重排 + 线性，工程上最便宜 |

# **实验设计**

## 四类先验：让「抄」变得可测量

模型答对，可能是因为看图，也可能是因为训练集里这个位置/这个选项总是对的。所以先把「先验」做成四类可解析的构造：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart LR
    P1["position<br/>答案总在第一根/最后一根"] --> T["训练集按 ρ 偏斜<br/>ρ=0.7"]
    P2["marginal<br/>yes/no 答案分布偏斜"] --> T
    P3["numeric<br/>计数题总爱答 2"] --> T
    P4["order<br/>问题里先提到的选项更容易被选"] --> T
    T --> C1["测试集构造冲突对<br/>同图 / 同题 / 先验指向错答案"]
    C1 --> C2["一致格 vs 冲突格<br/>同难度、同题型、只差先验"]
```

`order` 是最干净的一类：同一张图、同一份数据，只把问句里的选项顺序换一下，金标不变而先验方向反转——这就是「反事实」的天然素材。

## acuity：为什么「提高渲染分辨率」是无效操作

这是项目里最容易讲错、也最值得讲的一点：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart TD
    A["字号 9pt × font_scale"] -->|"dpi = size/6"| B["字形像素 ≈ 9×fs×size/432"]
    B -->|"resize 到 384"| C["模型侧像素 ≈ 9×fs×384/432 = 8×fs"]
    D["换渲染边长 size"] -.->|"dpi 同比变化，两步相互抵消"| C
    C --> E["结论：渲染分辨率不改变 acuity<br/>只有『逻辑字号』与『裁剪放大』能改变"]
```

实测代替推导：渲染后按文字 bbox 裁块、阈值化数着墨行高，得到 pilot 的字形像素 3.0–9.0 px（中位 6.0），与公式 `8×font_scale` 同向。档位按**模型输入侧实测像素**分箱：`easy ≥ 6.5`、`mid ≥ 4.5`、`hard < 4.5`、`extreme < 3.0`（不参与主比较）。

## 实验矩阵

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart LR
    E0["E0 证据链<br/>prior-only / image-only<br/>correct / mismatched"] --> E1["E1 2×2 主分析"]
    E1 --> E2["E2 反事实<br/>换问法 / 换数值"]
    E2 --> E3["E3 SFT vs 课程 vs 反事实"]
    E3 --> E4["E4 GRPO vs RFT vs SFT"]
    E4 --> E5["E5 OOD 画风迁移"]
    E4 --> E6["E6 连接器/token 预算"]
    E5 --> E7["E7 视觉检索记忆"]
```

# **训练流程**

```mermaid
sequenceDiagram
    autonumber
    participant D as 数据
    participant A as 连接器对齐
    participant S as LoRA SFT
    participant E as 评测
    D->>A: 19,998 条 · bs2×accum8 · 1 epoch
    Note over A: 1,250 步 / 2,657 s<br/>loss 6.x→0.575<br/>峰值 5,849 MiB
    A->>S: 只保存 connector.pt（视觉→语言空间已对齐）
    S->>S: 2 epoch · bs1×accum16 · 梯度检查点
    Note over S: 2,500 步 / 8,586 s<br/>loss 0.563→0.482<br/>峰值 3,770 MiB
    S->>E: connector + lora adapter
    E->>E: dev_test 3,744 条预测<br/>(1,248×3 条件)
    Note over E: 122 ms/次 · 四格 + CI + 配对检验
```

两阶段而不是一步到位的原因：连接器是随机初始化的，直接和 LoRA 一起训会被语言模型的强梯度「带跑」，学不到对齐；先冻结两侧只训连接器，再解冻 LoRA，是 8GB 预算下最稳的顺序。

# **主要结果**

## 三层结论：同一个问题，三次不同规模的答案

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart LR
    P["pilot<br/>636 样本 · 237 步"] -->|"换图 p=1.0<br/>冲突格 0.00/0.10"| C1["结论 A：先验主导<br/>看起来『不看图』"]
    P -->|"扩到 19,998 条 · 2,500 步"| F["full<br/>28,742 样本"]
    F -->|"冲突格 0.58/0.56"| C2["结论 B：结论反转<br/>原来是小数据造成的"]
    F --> L["locked_test<br/>一次性开封 5,000 条"]
    L -->|"冲突格 0.58/0.58<br/>换图 p<1e-300"| C3["结论 C：既看图也抄先验<br/>两者的相对权重随规模变"]
```

| 阶段 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | 先验效应 |
|---|---:|---:|---:|---:|---|
| pilot SFT（20/格） | 0.950 | 0.000 | 1.000 | 0.100 | +0.950 |
| full 重训（312/格） | 0.965 | 0.580 | 0.939 | 0.558 | +0.385 [0.325, 0.444] |
| locked_test（1,250/格） | 0.947 | 0.577 | 0.942 | 0.584 | +0.370 [0.340, 0.400] |

locked_test 是**一次性开封**的：开封脚本会记录时间戳、git commit、预测文件 sha256，并拒绝二次开封（除非显式 `--force`）。

## 四条独立证据，指向同一个结论

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 40, "rankSpacing": 60}}}%%
flowchart TD
    R1["换图：答案掉 0.44<br/>0.763 vs 0.342，p<1e-300"] --> K["模型确实在读图"]
    R2["遮挡：涂掉答案柱掉 0.109<br/>涂掉随机柱 0.000，F=+1.000<br/>p=1.9e-08"] --> K
    R3["灰图：准确率掉到 0.145"] --> K
    K --> K2["而且是读对了地方"]
    R4["acuity：效应 +0.005<br/>CI 跨 0"] --> L["acuity 不是当前瓶颈"]
    R5["放大裁剪：−0.042 不显著<br/>随机裁块却崩到 0.292"] --> L
    K2 --> Z["最终画像：<br/>看得见、看对了地方，<br/>但与先验冲突时仍会选先验"]
    L --> Z
```

## 与外部现成模型比：不是「自娱自乐」

同一批 1,248 条测试样本、同一套判分、同一句指令：

| 模型 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | acuity 效应 |
|---|---:|---:|---:|---:|---|
| PicoVLM（3.38M 可训练） | 0.984 | 0.429 | 0.978 | 0.429 | +0.006（跨 0） |
| SmolVLM-500M-Instruct | 0.728 | 0.304 | 0.494 | 0.154 | **+0.234** |
| SmolVLM-256M-Instruct | 0.048 | 0.058 | 0.003 | 0.000 | 空回答 38.4% |

配对 McNemar：本项目 vs 500M，参照独对 428 / 基线独对 72，**Δ +0.285，p = 1.18e-62**。有意思的是 500M 的 acuity 效应显著为正（+0.234）——它是真的受字形大小限制，而本项目不是。这恰好说明「同一个任务、不同模型，瓶颈可能完全不在同一处」。

## 失败的地方也值得写

- **GRPO**：200 组里 162–190 组奖励完全相同，组内优势恒为 0，有效更新 10–38 次，Δ+0.001~0.002（p=0.69~1.0）。不是实现错，是「组内基线把题目难度减掉后几乎只剩噪声」。
- **课程 / 反事实增广**：相对「同样本多训 1,500 步」的对照臂全部不显著（p=0.16 / 0.60 / 0.25）。没有对照臂就会误判成「课程有害」。
- **OOD 画风**：换一套字体/网格/配色，准确率 0.512 → 0.000，97.5% 回答是空串（p=9.1e-13）。不是看错，是「根本不出话」。
- **视觉检索**：页面级 recall@1 = 0.083，冻结 SigLIP 的平均池化抹掉了区分性信息。
- **重训方差**：同配方三次重跑，冲突格 0.282 / 0.429 / 0.580（±0.15），一致格 0.965 / 0.990 / 0.984（±0.01）。根因是首轮对齐没固定种子，已修并写进报告。

# **学习计划**

```mermaid
gantt
    title PicoVLM 12 周路线（示意，可按 6/9/12 周三档压缩）
    dateFormat YYYY-MM-DD
    axisFormat %m-%d
    section 地基
    环境与契约 S0        :s0, 2026-01-05, 5d
    数据引擎 S1          :s1, after s0, 12d
    section 模型与训练
    模型骨架 S2          :s2, after s1, 6d
    对齐 + SFT S3        :s3, after s2, 10d
    section 评测
    2×2 诊断 S4          :s4, after s3, 10d
    干预实验 S5          :s5, after s4, 12d
    section 收尾
    预算与消融 S6        :s6, after s5, 6d
    视觉记忆 S7          :s7, after s6, 6d
    系统与报告 S8-S9     :s8, after s7, 8d
```

| 档位 | 周数 | 砍掉什么 | 仍能得到 |
|---|---|---|---|
| 最小 | 6–8 周 | S5–S7 | 2×2 主结论 + 外部基线 + 工程闭环 |
| 标准 | 9–12 周 | S6/S7 只做一半 | 加上干预三臂与 Holm 校正 |
| 扩展 | 12–16 周 | 不砍 | 加上检索记忆、连接器消融、种子方差 |

每一周都有可交付物（数据卡、loss 曲线、四格表、报告节），不是「学完了再说」。

# 你的收获

做完这个项目，你会拿到三样东西。

**一、能讲清楚的多模态底层理解**

- **视觉 token 是怎么进语言模型的**
  知道 `<image>` 前缀占位、576 个视觉 token 的位置、为什么视觉位要 `-100`、为什么 EOS 必须用 tokenizer 的而不是 `"\n"`——这些细节在面试里区分「跑过 demo」和「自己写过」。

- **参数高效微调的真实账本**
  LoRA r=8 只加 1.08M 参数（24 层 × q/o=896、k/v=128 的 GQA 维度），连接器 2.30M；能算清 8GB 卡上「权重 / 激活 / logits / 碎片」四项各占多少，以及 bs=1 + accum=16 + 梯度检查点换来的是什么。

**二、足以应对复试追问的实验方法论**

- **会设计对照，而不是只会跑训练**
  「plain 对照臂」这一件事就能讲十分钟：没有它，你会把「多训 1,500 步的遗忘」误判成「课程有害」。

- **会报区间和检验**
  Wilson、family 聚类 bootstrap、McNemar、Holm——知道为什么要按 `family` 而不是按样本重采样，知道 1,248 对里 63 vs 223 该怎么说。

- **敢写负结果**
  GRPO 无效、放大没用、OOD 崩溃、检索失败，每条都有数字、有区间、有解释。这是最容易被面试官认可的部分。

**三、可复现的工程习惯**

- **每个阶段都有验收**
  80 项检查、29 个单测、`verify --profile full` 一条命令；任何改动破坏契约都会立刻失败。

- **数字可溯源**
  报告里每个比例对应 `RESULTS.json` 的一个字段；`CLAIMS.md` 26 条声明逐条映射到证据文件。

# 快速开始

```bash
# 1) 环境体检（不联网也能跑）
python -m stage0_env.check --no-net

# 2) 造数据（pilot 约 1 分钟，full 约 45 分钟）
python -m stage1_data.build --profile pilot --seed 17
python -m stage1_data.validate --data-dir data/synth

# 3) 冒烟（不下载权重）
python -m stage2_model.smoke
python -m stage2_model.check_loss_mask

# 4) 训练（pilot 规模：对齐 ~45 s，SFT ~4 min）
python -m stage3_train.align --dry-run
python -m stage3_train.sft  --dry-run

# 5) 评测 + 报告
python -m stage4_eval.run --model prior --suite dev_test \
  --conditions correct_image,prior_only --run-id demo_prior
python -m stage4_eval.report --run-id demo_prior

# 6) 一键验收
python -m stage8_system.verify --profile core
pytest -q
```

# 边界与诚实声明

- **合成数据不是自然图像。** 结论的适用范围是「图表类、结构已知、可控变量」的场景；换成自然图像，先验与 acuity 的构造方式都要重新设计。
- **0.5B 不是通用能力模型。** 它只在「读图取数 + 短答案」这个任务上被训练和评测，不宣称任何通用多模态能力。
- **单卡单种子不等于结论稳定。** 冲突格的重训噪声 ±0.15 已经写进报告；`locked_test` 的 1,250/格 是把噪声压下去的手段，不是消除。
- **GRPO 的负结果有明确前提。** G=8、200 步、8GB、二值奖励——在这个配置下它没有信号；换成更大的组、更细的奖励或更多步数，结论可能不同。

# 附录：图与源文件对照

文档正文里的图都是 **mermaid 源码**（直接可改）。如果你要转成 Word / PDF / 公众号，可以：

1. 让转换工具直接渲染 mermaid（Typora、Obsidian、VS Code 插件、Mermaid Live Editor 都行）；
2. 或者直接用仓库里已经渲染好的 PNG（300% 缩放，白底）：

| 图 | 内容 | 渲染文件 |
|---|---|---|
| 图 1 | 系统全景（五层） | `reports/figs/intro/01_系统全景.png` |
| 图 2 | 模型结构（576 个视觉 token） | `reports/figs/intro/02_模型结构.png` |
| 图 3 | 四格 → 结论的诊断树 | `reports/figs/intro/03_四格诊断树.png` |
| 图 4 | 文件级数据流（谁产出谁） | `reports/figs/intro/04_文件级数据流.png` |
| 图 5 | 四类先验怎么造出来 | `reports/figs/intro/05_四类先验.png` |
| 图 6 | acuity 换算（渲染 px → 模型 px） | `reports/figs/intro/06_acuity_换算.png` |
| 图 7 | 实验矩阵 E0–E7 | `reports/figs/intro/07_实验矩阵.png` |
| 图 8 | 两阶段训练时序 | `reports/figs/intro/08_训练时序.png` |
| 图 9 | 三层结论（pilot / full / locked） | `reports/figs/intro/09_三层结论.png` |
| 图 10 | 「模型确实读图」的四条证据链 | `reports/figs/intro/10_证据链.png` |
| 图 11 | 12 周路线（可压缩到 6/9 周） | `reports/figs/intro/11_十二周路线.png` |

重新出图（需要 Node 与本机 Chrome/Edge）：

```bash
# 1) 装渲染器（只需一次）
npm install --prefix outputs/mermaid_tools @mermaid-js/mermaid-cli --ignore-scripts

# 2) 从本文抽取 mermaid 块并渲染到 reports/figs/intro/
python tools/mermaid/build_figures.py
```

只想改图不渲染：`python tools/mermaid/build_figures.py --extract`。
