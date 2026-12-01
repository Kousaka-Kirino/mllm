# PicoVLM 30 天学习计划（每天 4 小时 · 按周拆到天）

> 目标：**30 天后，你能独立讲清这个项目、独立复算它的数字、独立接住面试官从任何角度切进来的追问。**
> 不是"读完文档"，是"每天留下一个能被检验的产出物"。
>
> - 总量：30 天 × 4 h = **120 h**
> - 结构：**4 周 + 2 天**，每周 6 天推进 + 1 天复盘
> - 每天固定节奏：**1.5 h 精读 → 1.5 h 动手 → 0.5 h 写笔记 → 0.5 h 间隔复习**
> - 每周一个 **Gate**，不过不进入下一周

---

## 目录

- **0. 怎么用这份计划**（三条铁律、每天 4h 怎么切、环境约定、只有 3 天/1 周/2 周怎么办）
- **第 1 周 · 数据与公平性（Day 1–7）**：全景 → Transformer/VLM → 数据引擎 → 先验四类 → **acuity** → 防泄漏 → 复盘
- **第 2 周 · 模型与训练（Day 8–14）**：SigLIP → 连接器 → **loss mask** → 对齐 → SFT/LoRA → 重训方差 → 复盘
- **第 3 周 · 评测与统计（Day 15–21）**：2×2 四条件 → Wilson/bootstrap → McNemar/Holm → **三层结论** → 外部基线 → 遮挡与画风 → 复算
- **第 4 周 · 干预、具身与面试（Day 22–30）**：GRPO → RQ2 四臂 → 负结果 → 具身扫盲 → 具身 12 问 → 题库两遍 → 模拟面试 → 总复盘
- **附录**：A 数字速查 / B 命令清单 / C 30 天打卡表 / D 笔记与错题本模板

---

## 0. 怎么用这份计划

### 0.1 三条铁律

1. **产出物驱动**：每天收工前必须留下一个文件（`notes/dNN_*.md`）或一段录音。
   没有产出 = 这天没学。笔记模板见[附录 D](#附录-d--笔记与错题本模板)。
2. **先跑再读**：代码相关的内容，先跑命令看输出，再回头读实现。反过来会慢一倍。
3. **周日脱稿讲**：合上所有文件，对着空气讲 10 分钟本周内容；讲不下去的地方，
   就是下周一开工前的第一个补漏任务。

### 0.2 每天 4 小时怎么切

| 时段 | 时长 | 做什么 | 硬性要求 |
|---|---:|---|---|
| 精读 | 1.5 h | 读当天指定的文件/小节/论文片段 | **带着 3 个问题读**，只记"我没看懂的地方" |
| 动手 | 1.5 h | 跑命令、改一个小实验、手写一段代码 | 出错先自己查 20 分钟，再看文末"卡住了怎么办" |
| 写笔记 | 0.5 h | 200–400 字：今天搞懂什么、还欠什么 | 每条第 1 句必须是结论 |
| 间隔复习 | 0.5 h | 答 D-1 / D-2 / D-4 的自测题 | 答不出标红，进周日复盘 |

### 0.3 三条环境约定（不遵守会浪费很多时间）

- **GPU 任务一律"先启动、后读文档"**：`align` 一轮 44 分钟、SFT 一轮 2.4 小时，
  启动后立刻切去精读，不要盯着进度条。
- **跑 pico 评测时不要设 `HF_HOME=.hf_cache`**：那个目录只缓存了 SmolVLM，
  Qwen 的 tokenizer 会静默变成 `vocab=1`，模型只吐空串（这个坑已经踩过一次）。
- **所有命令在项目根执行**，解释器用已装好依赖的 Python 3.11（`python --version` 应为 3.11.x）；
  PowerShell 里命令**不要出现 `format` 这个词**（会被安全钩子当成磁盘格式化拦下）。

### 0.4 如果只有 3 天 / 1 周

| 剩余时间 | 学什么 | 跳过什么 |
|---|---|---|
| 3 天 | D5（acuity）+ D18（三层结论）+ D25–D26（具身）+ D27（题库） | 其余全部 |
| 1 周 | W1 的 D2/D3/D5、W2 的 D10/D12、W3 的 D15/D18、W4 的 D25/D26/D27 | 统计手撕、遮挡、GRPO 细节 |
| 2 周 | W1 全部 + W3 的 D15–D21 + W4 的 D25–D28 | W2 的 D11–D13、D22–D24 |

> 优先级划分（P0 必学 / P1 加分 / P2 可砍）见 [§0.4](#04-如果只有-3-天--1-周)。

### 0.5 起点自评（Day 1 上午，30 分钟）

给自己打分（0 = 没听过，1 = 听过，2 = 能讲清，3 = 能上手做）。这份分数决定你哪些天可以加速。

| 主题 | 自评（0–3） | 对应天数 |
|---|---:|---|
| Transformer / attention / KV cache | | D2、D29 |
| ViT、patch、视觉 token | | D2、D9 |
| 多模态模型（LLaVA 式结构） | | D8 |
| PyTorch 训练循环（loss / 优化器 / 混合精度） | | D11–D12 |
| 统计：CI、假设检验、多重比较 | | D16–D17 |
| 强化学习（PPO / GRPO / 优势函数） | | D22–D24 |
| 具身 / VLA | | D25–D26 |
| 本仓库代码 | | 全程 |

> 规则：某项 ≥ 2 分 → 那天的"精读"减半，时间挪给动手；
> 某项 = 0 → 那天多留 30 分钟，并把它标进周日复盘。
> 30 天后重打一次，用来判断"这一个月到底长进了什么"。

---

## 第 1 周 · 数据与公平性（Day 1–7）

> **本周要回答一个问题**：这套数据凭什么能支撑"因果"结论，而不是"合成数据自娱自乐"？
>
> **本周结束时你必须有**：一页《数据为什么不会泄漏》+ 能独立重建 pilot + 能白板推导 acuity 恒等式。

### 本周地图

| 天 | 主题 | 主要产出 | 依赖 |
|---|---|---|---|
| D1 | 全景与体检 | `notes/d01_全景.md` | — |
| D2 | Transformer / VLM 结构 | prefix 布局图 + 手写 attention | D1 |
| D3 | 数据引擎 I：从表到题 | 六题型对照表 | D2 |
| D4 | 先验四类：一致 vs 冲突 | 一对自制对照图 | D3 |
| D5 | **acuity：本周最硬** | 恒等式推导 + spotcheck 核验记录 | D3 |
| D6 | family 划分与防泄漏 | 泄漏自查脚本 + 结论 | D4、D5 |
| D7 | 周复盘 + Gate | 10 分钟录音 + 错题本 | D1–D6 |

---

### Day 1 · 全景与体检（周一）

**今天的核心问题**：这个项目用一句话是什么？三个 RQ 分别是什么？为什么不做具身？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | ① `README.md` 的「结论（先看这个）」（约 20 分钟）；② `PROJECT_INTRO.md` 五节（40 分钟）；③ `PROJECT_STATUS.md` 的 ✅/🟡/⬜（20 分钟） |
| 动手 1.5 h | ① 跑 `pytest`；② 跑验收矩阵；③ 把两份输出存进 `notes/` |
| 写笔记 0.5 h | 《我能在 30 秒里说清的 5 件事》，**不许翻原文** |
| 复习 0.5 h | 填 §0.5 自评表；标出所有 0 分项 |

#### 精读清单（带问题读）

1. `README.md:20` 起「结论（先看这个）」——带着问题：**pilot 的 0.950/0.000/1.000/0.100 是什么意思？为什么说"结论反转"？**
2. `PROJECT_INTRO.md` §1–§4——带着问题：**技术架构图里，数据层/模型层/训练层/评测层各有一句话概括吗？**
3. `PROJECT_STATUS.md`——带着问题：**哪些是 ✅、哪些是 🟡、哪些 ⬜？🟡 的原因是什么？**

#### 动手清单

```powershell
# 1) 单测（约 40 秒，纯 CPU）
python -m pytest -q
# 期望：29 passed

# 2) 全阶段验收（约 8–12 分钟，CPU 为主）
python -m stage8_system.verify --profile core
# 期望：79 PASS / 0 FAIL / 1 SKIP（SKIP = S2 不加 --load，不下载权重）
```

把两次输出分别存成 `notes/d01_pytest.txt`、`notes/d01_verify.txt`。

#### 产出物

`notes/d01_全景.md`，必须有以下三块：

```markdown
## 一句话
（不超过 40 字，必须含"8GB 单卡""589.5M 总参""只训 3.38M"其中一个数字）

## 三个 RQ
RQ1（诊断 2×2）：…
RQ2（干预四臂）：…
RQ3（迁移与外部）：…

## 5 件我能说清的事
1. …
```

#### 自测 3 题

1. 这个项目"从零训练"了吗？如果没有，那它训练的是什么？
2. 为什么 skill 里写"不做具身"？（提示：数据从哪来、真机在哪）
3. 589.5M 和 3.38M 分别指什么？面试官问"你训了多大模型"，正确说法是哪个？

<details><summary>答案要点</summary>

1. 不是从零预训练；底座是预训练 SigLIP-base-patch16-384 + Qwen2.5-0.5B-Instruct，
   只训连接器（2.30M）+ LoRA（1.08M），合计 3.38M 可训练参数。
2. 具身需要真机轨迹/仿真与动作标注，8GB 单卡 + 无机器人环境下只能做"评测/诊断"，
   硬做会变成"只用公开数据集跑个 VLA 微调"，没有自己的问题。
3. 589.5M = 总参数（93M 视觉 + 494M 语言 + 2.3M 连接器）；3.38M = 可训练参数。
   面试答"底座 589.5M，我训了 3.38M，占 0.57%"——两个数都给，别只给大的。
</details>

#### 卡住了怎么办

- `pytest` 报 import 错 → 确认在项目根执行（`pwd` 应能看到 `README.md` 与 `picovlm/`）。
- `verify` 有 SKIP → 正常，那是 S2 的"真权重"检查，加 `--load` 才跑（会下载 1.5GB）。

---

### Day 2 · Transformer 与 VLM 结构（周二）

**今天的核心问题**：图像怎么变成 LLM 能读的 token？视觉 token 与文本 token 在序列里怎么排？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `INTERVIEW_QA.md` §17.1（attention/KV cache/RoPE，30 分钟）+ §4.1–4.4（30 分钟）+ `picovlm/model/vlm.py` 的 `assemble_inputs`（30 分钟） |
| 动手 1.5 h | ① 手写多头注意力（30 分钟，不看答案）；② 跑 `stage2_model.smoke`（CPU 版，不算权重）；③ 打印 shape |
| 写笔记 0.5 h | 画 prefix 布局图（必须标出哪些位是 `-100`） |
| 复习 0.5 h | 默写 attention 公式；回答 D1 的 3 题 |

#### 精读清单（带问题读）

1. `picovlm/model/vlm.py::assemble_inputs`——带着问题：**视觉 576 位、问题 ~15 个 token、答案 k 个 token，三段的 attention_mask 与 labels 分别是什么？**
2. `stage2_model/check_loss_mask.py` 的 `mask-visual` 与 `mask-prompt`——带着问题：**为什么视觉位也要设 `-100`？**
3. `INTERVIEW_QA.md` §17.1——带着问题：**KV cache 在推理时省了什么？为什么生成第 2 个 token 时不用重算前缀？**

#### 动手清单

```powershell
# 1) 不加载权重，用替身模型看 shape（约 10 秒，CPU）
python -m stage2_model.smoke
# 期望：打印 visual tokens / seq len / loss；参数量 ~274.6M（大头是替身词表，别当真）

# 2) 手写 attention 并自测（新建 notes/d02_attn.py）
#    要求：实现 scaled dot-product attention + 多头拼接，输入 (B, T, 64)，输出同形状
python notes/d02_attn.py
# 自测：与 torch.nn.functional.scaled_dot_product_attention 对齐到 1e-6
```

#### 产出物

1. `notes/d02_prefix.png`（或 ASCII 图）：`[视觉 576][问题 ~15][答案 k]`，标出 labels 的 `-100` 区间。
2. `notes/d02_attn.py`：手写 attention，能跑通并与 PyTorch 实现对齐。

#### 自测 3 题

1. 视觉 token 是"连续的 768 维向量"还是"离散 token id"？它怎么进入词表嵌入层？
2. 576 个视觉 token 会不会把上下文挤爆？Qwen2.5-0.5B 的上下文是多少？
3. 如果忘了给视觉位设 `-100`，训练会发生什么？（提示：loss 会去预测什么）

<details><summary>答案要点</summary>

1. 视觉塔输出 576×768 连续向量，经连接器投影到 896 维后，**直接替换对应位置的
   input embedding**（不是查词表）；所以视觉 token 不进 embedding 表。
2. 576 + 文本 < 1k，而 Qwen2.5 支持 32k，不挤；但显存与延迟随 token 线性涨，
   这是 S6 做 token 预算（576/144/64）的动机。
3. loss 会去"预测图像 patch 对应的 token id"，等于让模型学一个不可能任务，
   梯度会把连接器/语言模型往错误方向拉；表现是 loss 降不下去或答非所问。
</details>

#### 卡住了怎么办

- attention 对不齐 → 先检查 scale 是不是 `1/√d_k`、mask 是不是加在 softmax 前。
- `smoke` 报 dtype 错 → 那是 `--load` 才有的问题，今天不加载权重，不会遇到。

---

### Day 3 · 数据引擎 I：从表到题（周三）

**今天的核心问题**：一张图表 + 一个问句，怎么变成"答案可复算"的样本？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage1_data/render.py` 的 `ChartSpec`/`render`（40 分钟）+ `make.py` 的六类 `gen_*`（50 分钟） |
| 动手 1.5 h | ① 重建 pilot；② 读 5 条 jsonl；③ 用 `meta.table` 手算其中一条的答案 |
| 写笔记 0.5 h | 六题型 × 三图型对照表，每种给一个例子 |
| 复习 0.5 h | 回答 D2 的 3 题；回看 D1 笔记补全"数据为什么可解析" |

#### 精读清单（带问题读）

1. `stage1_data/make.py` 顶部的六个生成器——带着问题：**每种题型依赖表里的什么结构？**（值/argmax/计数/比较/排序）
2. `stage1_data/render.py::render`——带着问题：**同一份 `ChartSpec` 与 `values` 渲染两次，像素为什么完全一样？**（种子、字体、dpi 固定）
3. `data/README.md`——带着问题：**`--out` 到底改什么、不改什么？pilot 与 full 的图片存在哪？**

#### 动手清单

```powershell
# 1) 重建 pilot（约 60 秒，636 张图）
python -m stage1_data.build --profile pilot --seed 17
# 期望：train 318 / val 78 / dev_test 80 / locked_test 160，共 636 条、636 个 family

# 2) 看 5 条样本
python -c "import json;from itertools import islice;f=open('data/synth/dev_test.jsonl',encoding='utf-8');[print(json.dumps(json.loads(l),ensure_ascii=False)[:300]) for l in islice(f,5)]"

# 3) 手算一条：从 meta.table 推出答案，再和 answer 字段比对
```

#### 产出物

`notes/d03_题型表.md`：

| 题型 | 依赖的表结构 | 例子（含数值） | 干扰项怎么造 |
|---|---|---|---|
| value | 指定格 | | |
| compare | 两格比大小 | | |
| count | 阈值计数 | | |
| maxcat | 行 argmax | | |
| order_pair | 同图两问法 | | |
| maxseries | 列 argmax | | |

#### 自测 3 题

1. `value` 题的候选集从哪来？为什么不能只给"表里所有数"？
2. 为什么答案必须能从 `meta.table` 复算？（如果复算失败说明什么）
3. 同一张图能出几道题？出多道题会不会造成泄漏？

<details><summary>答案要点</summary>

1. 候选集是**该图的表内数值**（4 个左右），从表里抽；给全表所有数会让题变成"检索题"而非"读数题"。
2. 复算是**数据正确性的唯一外部检验**：答案由生成器写、由表复算，两条独立路径对上才可信；
   复算失败 = 生成器有 bug（历史上就抓到过 options 写成类别字母的问题）。
3. 一张图可出多题（如 order_pair 的两问法），它们是**同一 family**，必须整体进同一 split，
   否则同一张图会同时出现在 train 和 test。
</details>

#### 卡住了怎么办

- 构建报 `AssertionError: family ... 出现在 train 与 val` → 说明种子撞了；当前版本用 blake2b 搅过种子，正常不会出现，出现就记下来当 bug 报。
- 图片路径找不到 → `Sample.image_path` 是**相对项目根**的，不是相对 `data/`。

---

### Day 4 · 数据引擎 II：先验四类（周四）

**今天的核心问题**：怎么在"图不变、答案不变"的前提下，制造出"先验与图冲突"的样本？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage1_data/conflict.py` 全文（60 分钟）+ `make.py` 里 `prior_hit` 的用法（30 分钟） |
| 动手 1.5 h | ① 自己造一对 consistent/conflict；② 渲染两张图并肉眼对比；③ 检查哪些字段相同 |
| 写笔记 0.5 h | 《四类先验：怎么造、冲突时模型会怎么错》 |
| 复习 0.5 h | 回答 D3 的 3 题 |

#### 精读清单（带问题读）

1. `conflict.py::position_pair`——带着问题：**"答案在第一个选项"这个先验，冲突时怎么改？图变了吗？**
2. `conflict.py::order_pair`——带着问题：**同一张图、两个问法，为什么这能操纵 order 先验？**
3. `conflict.py::numeric_pair`——带着问题：**"计数题爱答 2"这个先验，怎么造出"图里不是 2"的冲突样本？**

#### 动手清单

```powershell
# 1) 造一对并打印关键字段（新建 notes/d04_pair.py，可参考 conflict.py 的接口）
python notes/d04_pair.py
# 要求输出：两条样本的 id / prior_type / prior_answer / answer / pair_role / 图片路径

# 2) 打开两张图对比（用 markdown 里 ![](path) 或直接看）
# 3) 回答：这两条样本，哪些字段必须相同？（图、问句、候选集）
#    哪些必须不同？（prior_answer 与 answer 的关系、pair_role）
```

#### 产出物

`notes/d04_先验.md`：

| 先验 | 操纵的是什么 | 怎么造"冲突" | 模型在冲突格会怎么错 |
|---|---|---|---|
| position | 选项顺序 | | 选第一个/最后一个 |
| marginal | 答案分布 | | 答出现最多的那个 |
| numeric | 数值习惯 | | 计数题答 2 |
| order | 问句里先提谁 | | 答先提到的 |

#### 自测 3 题

1. consistent 与 conflict 两条样本，**哪些字段必须相同、哪些必须不同**？如果图不同会怎样？
2. 为什么"先验"必须从数据分布里来，而不能手工写死一个"模型爱答 A"？
3. 训练集按 `prior_strength=0.7` 偏斜，测试集四格均衡——这个设计解决了什么混淆？

<details><summary>答案要点</summary>

1. 图、问句、候选集必须相同；只有"先验指向的答案"与"金标"的关系不同。
   图不同的话，冲突格的掉分就无法归因到先验（可能是图本身变了）。
2. 手工写死会引入实验者偏见，也无法扫描强度；从分布偏斜造先验，可以调 `ρ` 做剂量-反应。
3. 如果测试集也跟着偏斜，"答对"可能只是"跟训练分布一致"；四格均衡才能把
   "先验一致时对"与"冲突时也对"分开测量。
</details>

#### 卡住了怎么办

- 找不到 `prior_hit` 参数 → 它在 `make.py` 的各 `gen_*` 里，是一个布尔开关。
- 造的 pair 在测试集里被拆开 → 这正是 D6 要检查的 `pair-integrity`。

---

### Day 5 · acuity：本周最硬的一天（周五）

**今天的核心问题**：为什么"把图渲染得更大"不会让模型看得更清？到底什么在决定"看不看得见"？

> 今天不要赶。这一天的推导是整份计划里最值钱的一块，面试官一问就能分辨"背过"还是"想过"。

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `render.py::glyph_px_modelled`（30 分钟）+ `stage1_data/measure.py` 全文（60 分钟） |
| 动手 1.5 h | ① 白板推导（30 分钟）；② 跑 spotcheck 并逐张看裁剪图（40 分钟）；③ 用两种渲染尺寸验证"模型侧像素不变"（20 分钟） |
| 写笔记 0.5 h | 《为什么"提高分辨率"是个假变量》，200 字，必须出现"两个缩放抵消" |
| 复习 0.5 h | 回答 D4 的 3 题 |

#### 推导（自己推一遍，别背）

设 figsize 固定 6 英寸、渲染边长 `S` 像素、模型输入 384：

1. 渲染 dpi = `S / 6` → 1 pt 在渲染图上 = `S / 6 / 72` 英寸 = `S / 432` 像素（因为 1 pt = 1/72 英寸）。
2. 9 pt 的字 → 渲染图上 `9 × fs × S / 432` 像素高。
3. 模型侧把 `S` resize 到 384，缩放比 `384 / S`。
4. 模型侧字形像素 = `9 × fs × S / 432 × 384 / S` = **`8 × fs`** —— `S` 消掉了。

结论：**渲染分辨率只改变"原图里字有多大"，不改变"模型看到的字有多大"**；
只有"逻辑字号（fs）"和"裁剪放大（crop）"能改变模型侧 acuity。

#### 动手清单

```powershell
# 1) 实测：对同一个 spec、两种渲染尺寸，分别量 glyph_px_model
python -m stage1_data.measure --demo
# 期望：不同 size 下 model px 基本一致（差异来自抗锯齿），report 侧 9→3、27→9

# 2) 抽样人工核验（12 张裁剪图 + 一张表）
python -m stage1_data.measure --spotcheck 12
# 产物：reports/acuity_spotcheck/README.md + crop*.png
# 要求：逐张打开，确认"字形高度与表格数字观感一致"，并在笔记里写下结论

# 3) 阈值怎么定的
python -c "import json;print(json.load(open('data/acuity_thresholds.json',encoding='utf-8')))"
# 期望：EASY_MIN_PX 6.5 / MID_MIN_PX 4.5 / EXTREME_MAX_PX 3.0（预注册常量，不随数据变）
```

#### 产出物

1. `notes/d05_acuity.md`：推导四步 + 一句结论 + 一个反例（"如果 crop 2×，模型侧像素会翻倍"）。
2. spotcheck 的核验记录（哪几张、看到什么、是否与数字一致）。

#### 自测 3 题

1. 渲染 2048 再 resize 到 384，模型侧字号变不变？为什么？
2. 裁剪放大 2× 之后，模型侧字形像素变多少？这和"提高渲染分辨率"有什么本质区别？
3. 为什么阈值要用**预注册的绝对常量**，而不是"数据分位点"？

<details><summary>答案要点</summary>

1. 不变；两个缩放（dpi 放大、resize 缩小）精确抵消，模型侧仍是 `8×fs`。
2. crop 2× → 字在裁剪图里占的像素翻倍，且不再被 resize 缩回去 → 模型侧翻倍。
   渲染分辨率只是"把同样的字画在更大的画布上"，crop 是"真的把字放大"。
3. 分位点会随数据生成方式变（换了字号阶梯就变），无法跨实验比较，也给了自己
   "调阈值来凑结论"的空间；绝对常量 + 事先声明，才是可证伪的。
</details>

#### 卡住了怎么办

- `measure --demo` 报 matplotlib 找不到 → 确认用的是 pandavla 环境。
- 裁剪图看不清 → 那是 expected（3 px 的字本来就模糊），重点是"数字与观感一致"。

---

### Day 6 · family 划分、防泄漏与验收（周六）

**今天的核心问题**：怎么保证测试集没有"同一张图/同一个 family"泄漏到训练集？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `build.py` 的 `family_id_of` 与划分逻辑（50 分钟）+ `validate.py` 的 13 项（40 分钟） |
| 动手 1.5 h | ① 跑 validate；② 自己写 10 行脚本查 family 是否跨 split；③ 看 datacard 的 ρ |
| 写笔记 0.5 h | 《为什么用 family 而不是随机划分》，举一个泄漏的具体例子 |
| 复习 0.5 h | 回答 D5 的 3 题（重点第 1 题） |

#### 精读清单（带问题读）

1. `build.py::family_id_of`——带着问题：**family_id 由什么算出来？同一张表换问法，family_id 会变吗？**
2. `validate.py` 的 `no-family-leak` 与 `pair-integrity`——带着问题：**这两项分别在防什么？**
3. `data/README.md` 的"2×2 是组间设计"——带着问题：**组间 vs 组内，对统计方法有什么影响？**

#### 动手清单

```powershell
# 1) 数据验收（13 项）
python -m stage1_data.validate
# 期望：全部 PASS，输出 reports/data_validate.md

# 2) 自己查泄漏（新建 notes/d06_leak.py）
#    读四个 split 的 jsonl，统计每个 family_id 出现在几个 split 里
python notes/d06_leak.py
# 期望：跨 split 的 family 数 = 0

# 3) 看数据卡
python -c "import json;d=json.load(open('data/datacard.json',encoding='utf-8'));print(d['counts']);print(d['prior_strength_measured'])"
# 期望：prior_strength_measured ≈ 0.74（请求 0.7，生成有抖动）
```

#### 产出物

`notes/d06_泄漏.md`：

```markdown
## 一个泄漏的具体例子
（例如：bar 图 vs grouped_bar 图如果共用同一份数值、且按图随机划分，
 同一张表会同时出现在 train 和 test，模型只要记住表就能答对）

## 我用什么检查
（脚本名 + 检查项 + 结果 0）

## 为什么 locked_test 要一次性
（开一次就污染一次，后续调参都算偷看）
```

#### 自测 3 题

1. 如果按"每条样本"随机划分而不是按 family，会泄漏什么？
2. `pair-integrity` 检查的具体内容是什么？为什么 pair 必须整体在同一 split？
3. locked_test 已经开封过了，这对后面的实验意味着什么？

<details><summary>答案要点</summary>

1. 同一张图/同一张表的不同问法会被拆到 train 与 test，模型答对可能靠记忆表而非看图。
2. 一个 conflict/consistent 对子（同图不同先验关系）必须整体在同一 split；
   拆开会让"配对比较"失效，也让冲突格混入训练信息。
3. 意味着 locked_test 不再"锁定"：它已经变成了第二个 dev_test，
   后续任何基于它的调参都必须如实声明"这是开封后的二次使用"。
</details>

#### 卡住了怎么办

- validate 报图片缺失 → 先确认用的是 pilot（`data/synth`）而不是 full（`data/full`）。
- `datacard.json` 不存在 → 重新跑一次 build（D3 的命令）。

---

### Day 7 · 周复盘 + Gate（周日）

**今天不学新内容。** 4 小时全部用于"把它变成能讲出来的东西"。

| 时段 | 内容 | 产出 |
|---|---|---|
| 2 h | 脱稿讲 10 分钟《这套数据凭什么支撑因果结论》，手机录音 | `notes/d07_录音.m4a` |
| 1 h | 回放，标记卡壳处；把 D1–D6 的自测题重做一遍 | 错题本新增条目 |
| 1 h | 补漏（大概率是 D5 的推导）；后台启动 full 数据重建 | 见下 |

```powershell
# 后台跑（约 45 分钟，跑着去补漏）
python -m stage1_data.build --profile full --seed 17 --out data/full
```

#### 本周 Gate（逐条打勾，缺一条就重做对应天）

- [ ] 能在 90 秒内说清：项目一句话 + 三个 RQ + 为什么不做具身
- [ ] 能白板写出 `8 × fs` 的推导，并解释"两个缩放抵消"
- [ ] 能解释 family 划分防的是什么泄漏，并举一个具体例子
- [ ] 能说清四类先验各自操纵什么、冲突样本怎么造
- [ ] `python -m stage1_data.validate` 全 PASS
- [ ] `notes/` 下有 d01–d06 六个文件

#### 本周常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `verify` 里 S2 SKIP | 没加 `--load` | 正常，不是失败 |
| 找不到图片 | `image_path` 相对项目根 | 用 `ROOT / path` |
| build 很慢 | 在跑 full | pilot 只要 1 分钟，full 要 45 分钟 |

---

## 第 2 周 · 模型与训练（Day 8–14）

> **本周要回答**：589.5M 的模型只训 3.38M 参数，到底在学什么？8GB 显存是怎么塞下的？
>
> **本周结束时你必须有**：一张 prefix 布局图 + 一份《8GB 显存账》+ 能跑通 align/SFT 冒烟。

### 本周地图

| 天 | 主题 | 主要产出 | 依赖 |
|---|---|---|---|
| D8 | SigLIP 与视觉塔 | 《sigmoid loss 好在哪》150 字 | D2 |
| D9 | 连接器与 token 预算 | token/精度/延迟 取舍三角 | D8 |
| D10 | **loss mask 与训练正确性** | 破坏性实验记录 | D2 |
| D11 | 对齐阶段（align） | 对齐 log 分析 200 字 | D10 |
| D12 | SFT 与 LoRA | 1,081,344 的手算 | D11 |
| D13 | 事故课：重训方差 | 《我为什么不信 0.02》 | D12 |
| D14 | 周复盘 + Gate | 白板讲 10 分钟 + 录音 | D8–D13 |

> **本周边界条件**：所有"小规模真跑"都必须带 `--out` 指向 `_scratch` 目录。
> 原因：`--dry-run` 在旧版本会写默认 checkpoint 目录，曾把训练好的连接器覆盖成随机权重（真实事故）。

---

### Day 8 · SigLIP 与视觉塔（周一）

**今天的核心问题**：视觉特征从哪来？为什么冻结它？576 个 token 是怎么算出来的？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `INTERVIEW_QA.md` §17.3（SigLIP vs CLIP，40 分钟）+ `picovlm/model/vision.py` 全文（50 分钟） |
| 动手 1.5 h | ① `smoke --load` 实测；② 打印 config 与 token 数；③ 算一遍 576 |
| 写笔记 0.5 h | 《SigLIP 的 sigmoid 损失比 CLIP 的 softmax 好在哪》，150 字 |
| 复习 0.5 h | 回答 D5–D6 的自测题 |

#### 精读清单（带问题读）

1. `picovlm/model/vision.py::FrozenVisionTower`——带着问题：**预处理为什么是 `(x-0.5)/0.5` 而不是 ImageNet 均值方差？**
2. `INTERVIEW_QA.md` §17.3——带着问题：**sigmo​id loss 把"多分类"拆成"多个二分类"，好处到底是什么？**
3. `picovlm/config.py::ModelConfig`——带着问题：**`input_size=384`、`patch=16`，576 是怎么算的？**

#### 动手清单

```powershell
# 1) 真权重冒烟（首次会下载 ~1.5GB，之后约 60 秒）
python -m stage2_model.smoke --load
# 期望：total 589.5M（视觉 93M + 语言 494M + 连接器 2.30M）
#       visual tokens 576 / seq len = 15 text + 576 visual
#       loss ≈ 4.1–4.3 / 延迟 ≈ 450–470 ms / 峰值 alloc ≈ 2.0–2.2 GB

# 2) 三种连接器各跑一遍（只算 token 与参数，不加载语言模型）
python -m stage2_model.smoke --connector resampler
python -m stage2_model.smoke --connector pixelshuffle

# 3) 手算 token 数：(384/16)^2 = 576；resampler 固定 64；pixelshuffle 576/4 = 144
```

#### 产出物

`notes/d08_siglip.md`：

```markdown
## 576 怎么来的
(384/16)^2 = 24×24 = 576

## 冻结视觉塔的三条理由（按重要性）
1. 显存/算力：…
2. 数据量：…
3. 对齐稳定性：…

## sigmoid vs softmax（150 字）
```

#### 自测 3 题

1. 输入改成 512，patch 仍是 16，token 数是多少？序列会变长多少？
2. SigLIP 用 sigmoid loss，训练时 batch 内的负样本怎么处理？
3. 为什么冻结视觉塔之后，连接器仍然能"教会"语言模型看图？

<details><summary>答案要点</summary>

1. (512/16)^2 = 1024，是 576 的 1.78 倍；序列变长 → 激活与延迟上升，可能 OOM。
2. 每个 (图, 文本) 对独立做二分类（匹配/不匹配），负样本来自同 batch 的其他文本，
   不需要全局 softmax 归一化，因此可以用超大 batch 且不要求 all-gather。
3. 视觉塔输出的是"通用视觉特征"，连接器把它投影到语言模型的嵌入空间；
   语言模型在 SFT 中学会"怎么读这些向量"——被训的是"读法"，不是"看法"。
</details>

#### 卡住了怎么办

- 下载超时 → 设 `HF_ENDPOINT=https://hf-mirror.com` 重试；或先用 `--connector` 模式（不加载权重）。
- 报 dtype 错（`mat1 and mat2 must have the same dtype`）→ 已在 `encode_images` 里统一 dtype，
  若复现说明改坏了，回看该函数的 `v_dtype` / `want` 两行。

---

### Day 9 · 连接器与 token 预算（周二）

**今天的核心问题**：576 / 144 / 64 三种视觉 token 数，各自牺牲了什么、换来了什么？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `picovlm/model/connectors.py` 三种实现（60 分钟）+ `INTERVIEW_QA.md` §4.3 表格（30 分钟） |
| 动手 1.5 h | ① 跑 S6 成本量测；② 手算参数量；③ 画取舍三角 |
| 写笔记 0.5 h | 《如果任务是读螺丝孔，你选哪个连接器》 |
| 复习 0.5 h | 回答 D8 的 3 题 |

#### 精读清单（带问题读）

1. `MLPConnector`——带着问题：**2 层 MLP 为什么能把 768 投到 896？参数量 2.30M 怎么来的？**
2. `ResamplerConnector`——带着问题：**64 个 query 是怎么"压缩"576 个 patch 的？为什么参数反而最大（20M）？**
3. `PixelShuffleConnector`——带着问题：**2×2 空间合并为什么能把 576 变 144？它丢了什么？**

#### 动手清单

```powershell
# 1) 三种连接器的成本（约 2 分钟）
python -m stage6_ablation.measure
# 期望：mlp 576 tok / 2.30M / ~76 ms / ~1340 MiB
#       resampler 64 tok / 20.04M / ~40 ms / ~1219 MiB
#       pixelshuffle 144 tok / 2.75M / ~41 ms / ~1207 MiB

# 2) 手算 mlp 参数：768×896 + 896 + (896×896 + 896) ≈ 0.69M + 0.80M ≈ 1.49M
#    实际 2.30M 说明中间层更宽——打开代码确认 hidden 维度

# 3) 三角：token 数（成本）× 空间分辨率（信息）× 参数量（显存）
```

#### 产出物

`notes/d09_token.md`：

| 连接器 | 视觉 token | 参数量 | 单图延迟 | 峰值显存 | 信息损失 |
|---|---:|---:|---:|---:|---|
| mlp | 576 | 2.30M | 76 ms | 1340 MiB | 无（逐 patch 保留） |
| resampler | 64 | 20.04M | 40 ms | 1219 MiB | 有（学出来的压缩） |
| pixelshuffle | 144 | 2.75M | 41 ms | 1207 MiB | 有（2×2 平均） |

#### 自测 3 题

1. 为什么本项目最终选 576（mlp）而不是更快更省的 64（resampler）？
2. Resampler 参数 20M 却只输出 64 token，参数量花在哪了？
3. 如果任务从"读数"换成"读螺丝孔"，你会怎么改？理由是什么？

<details><summary>答案要点</summary>

1. 任务是"读小字/看清柱子高度"，空间细节就是信号；压缩到 64 会把小字模糊掉。
   而且 576 的显存/延迟在 8GB 内可接受（1340 MiB、76 ms）。
2. 花在 cross-attention 的 Q/K/V 投影与 FFN 上：64 个 query 要反复 attend 576 个 patch，
   每层都是 768×768 级别的矩阵，两层就上 20M。
3. 螺丝孔是"极局部高频"任务，应该**裁剪 + 放大**而不是全局压缩；连接器可以保留 576，
   但输入侧改成 crop-zoom，或者用 resampler 但把 query 集中到局部区域。
</details>

#### 卡住了怎么办

- `measure` 报 CUDA OOM → 关掉桌面程序；或加 `--repeats 1` 少跑几轮。
- 参数量对不上 → 打开 `MLPConnector` 看 `hidden` 与 `depth`，别用我的估算硬套。

---

### Day 10 · loss mask 与"训练正确性"（周三）

**今天的核心问题**：怎么证明"模型只在学答案，没在学题目和图像"？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage2_model/check_loss_mask.py` 全部 9 条（70 分钟）+ `INTERVIEW_QA.md` §4.6（20 分钟） |
| 动手 1.5 h | ① 跑 9 条；② **故意改坏一行**看哪条炸；③ 恢复并复跑 |
| 写笔记 0.5 h | 《为什么"改 prompt 不变、改答案必变"才算证明》 |
| 复习 0.5 h | 回答 D9 的 3 题 |

#### 精读清单（带问题读）

1. `mask-visual` 与 `mask-prompt`——带着问题：**这两条如果只保留一条，会漏掉什么 bug？**
2. `loss-only-answer`——带着问题：**它怎么构造"改了非答案位但 loss 不该变"的输入？**
3. `loss-sensitive-answer`——带着问题：**为什么必须配一条"改答案 loss 必变"？只测不变会漏什么？**

#### 动手清单

```powershell
# 1) 九条断言（约 20 秒）
python -m stage2_model.check_loss_mask
# 期望：9 PASS

# 2) 破坏性实验（重点，做完必须恢复）
#    打开 picovlm/model/vlm.py 的 assemble_inputs，
#    把视觉位的 labels 从 -100 改成 0，保存后重跑
python -m stage2_model.check_loss_mask
# 期望：mask-visual FAIL —— 记下这条报错原文

# 3) 恢复改动，复跑确认 9 PASS（务必做，否则后面训练全错）
```

#### 产出物

`notes/d10_mask.md`：

```markdown
## 九条断言分别在防什么（表格：断言名 / 防的 bug / 改坏后现象）
## 破坏性实验记录
- 我改了什么：
- 哪条先炸：
- 报错原文：
```

#### 自测 3 题

1. labels 里的 `-100` 在 PyTorch 交叉熵里是什么语义？padding 位为什么要设它？
2. 如果只测"改 prompt 不变"，可能漏掉哪种 bug？
3. 视觉位设为 `-100` 之后，视觉 token 还参与前向吗？梯度会流到连接器吗？

<details><summary>答案要点</summary>

1. `ignore_index=-100`，这些位置不计入 loss、不产生梯度；padding 不是有效监督信号。
2. 漏掉"loss 实际上没在学答案"的 bug（比如 labels 整体错位、答案位被 mask 掉），
   因为"改什么都不变"也可能是"根本没监督"。所以必须配 `loss-sensitive-answer`。
3. 参与前向（作为上下文），但不产生 token 级监督；梯度经注意力流回连接器，
   所以连接器仍然能从 SFT 里学到东西（对齐阶段则是直接监督）。
</details>

#### 卡住了怎么办

- 改坏后没报 FAIL → 说明改的不是关键路径（比如改到了未被使用的分支），换一处再试。
- 忘了恢复 → `git checkout picovlm/model/vlm.py`。

---

### Day 11 · 对齐阶段（周四）

**今天的核心问题**：语言模型冻结、视觉塔冻结，只有 2.3M 的连接器在训，loss 为什么能从 6.x 降到 0.5？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage3_train/align.py` 全文（60 分钟）+ `TRAINING_REPORT.md` §3.2（30 分钟） |
| 动手 1.5 h | ① dry-run；② 小规模真跑（`--limit 64 --max-steps 20 --out _scratch`）；③ 读 log 字段 |
| 写笔记 0.5 h | 《对齐阶段为什么只训连接器也能降 loss》 |
| 复习 0.5 h | 回答 D10 的 3 题 |

#### 精读清单（带问题读）

1. `stage3_train/align.py::freeze_for_align`——带着问题：**它把哪些参数的 `requires_grad` 关了？**
2. 训练循环里的日志字段——带着问题：**`grad_norm`、`s_per_step`、`peak_mib` 各自说明什么？**
3. `TRAINING_REPORT.md` §3.2 的两次对齐对照——带着问题：**为什么同样 1,250 步，一次 2.20 s/步、一次 3.09 s/步？**

#### 动手清单

```powershell
# 1) dry-run（替身模型，约 10 秒；输出固定写 _dryrun 目录）
python -m stage3_train.align --dry-run
# 期望：能跑完、loss 是随机数级别、退出码 0

# 2) 小规模真跑（约 1–2 分钟；`--out` 必须指到 _scratch，别覆盖已有 checkpoint）
python -m stage3_train.align --limit 64 --max-steps 20 --out outputs/ckpt/_scratch_align
# 期望：loss 从 ~6.x 快速下降；log 里能看到 grad_norm 与 s_per_step

# 3) 读日志
python -c "import json;[print(json.loads(l)) for l in open('outputs/train/'+sorted(__import__('os').listdir('outputs/train'))[-1]+'/log.jsonl',encoding='utf-8')][:3]"
```

#### 产出物

`notes/d11_align.md`：

```markdown
## 为什么只训连接器也能降
（答案要提到：连接器是"翻译器"，LM 已经会读嵌入空间，只是收到的向量不在它的分布里）

## 我这次跑的参数
limit / max_steps / lr / bs / accum / 峰值显存 / 每步耗时

## 一个观察
（例如：前 50 步 loss 掉得最快，后面变慢——说明什么）
```

#### 自测 3 题

1. 对齐阶段 LM 冻结，梯度从哪来？为什么 loss 能降到 0.5 左右？
2. 对齐的 lr 为什么比 SFT 大 5 倍（1e-3 vs 2e-4）？
3. 如果对齐没做好，SFT 会表现成什么样？

<details><summary>答案要点</summary>

1. 梯度来自 LM 的交叉熵，只回传到连接器（LM 参数 requires_grad=False）；
   连接器学会把视觉特征投到 LM 的嵌入分布里，loss 因此快速下降。
2. 连接器是随机初始化的"翻译器"，需要大步长快速进入合理区域；
   SFT 是在已经对齐的表示上微调，步长大会破坏已有能力。
3. SFT loss 起点很高、下降慢，甚至学成"忽略图像、只靠文本先验"——
   这正是本项目后来观察到的失败模式之一。
</details>

#### 卡住了怎么办

- 显存不够 → `--batch-size 1 --grad-accum 16`；关掉浏览器与桌面程序。
- 日志目录找不到 → 每次运行在 `outputs/train/align_<时间戳>/` 下。

---

### Day 12 · SFT 与 LoRA（周五）

**今天的核心问题**：LoRA 只训 1,081,344 个参数，为什么能改变模型行为？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage3_train/sft.py::attach_lora`（40 分钟）+ `dataset.py` 的 EOS 处理（30 分钟）+ `INTERVIEW_QA.md` §4.5（20 分钟） |
| 动手 1.5 h | ① dry-run 并读懂"跳过 LoRA"的警告；② 手算 1,081,344；③ 小规模真跑 |
| 写笔记 0.5 h | 《LoRA 省显存的三个位置：梯度、优化器状态、通信》 |
| 复习 0.5 h | 回答 D11 的 3 题 |

#### 精读清单（带问题读）

1. `attach_lora` 的 target modules——带着问题：**为什么只挂 q/k/v/o，不挂 MLP？**
2. `dataset.py::answer_with_eos`——带着问题：**为什么答案后面必须接 `eos_token`，而不是 `\n`？**
3. `INTERVIEW_QA.md` §4.5 的显存账——带着问题：**冻结的 494M 参数在训练时还占多少显存？**

#### 动手清单

```powershell
# 1) dry-run（替身模型没有注意力层，会显式警告"跳过 LoRA"——这不是 bug）
python -m stage3_train.sft --dry-run

# 2) 手算 LoRA 参数（r=8，24 层，hidden 896，GQA：q/o 896 维、k/v 128 维）
#    每层：8×(896+896) + 8×(128+128) = 14336 + 2048 = 16384
#    24 层：16384 × 24 × ... → 对照实际 1,081,344 反推到底挂了哪几层

# 3) 小规模真跑（约 2 分钟；必须 --out 到 _scratch）
python -m stage3_train.sft --limit 64 --max-steps 20 --out outputs/ckpt/_scratch_sft --init-connector outputs/ckpt/align/connector.pt
```

#### 产出物

`notes/d12_lora.md`：

```markdown
## 1,081,344 是怎么来的
（写出每层的形状与乘数，说明为什么 k/v 是 128 而不是 896——GQA）

## EOS 的坑
（用 "\n" 当结束符会发生什么：模型答完不停，格式分永远为 0）

## 冻结参数还占显存吗
（占：权重本身 + 前向激活；省的是梯度与优化器状态）
```

#### 自测 3 题

1. r=8 时，q 投影的 LoRA 分解形状各是多少？为什么 B 初始化为 0？
2. 为什么必须用 tokenizer 的 `eos_token` 而不是随便一个换行符？
3. LoRA 与全参微调相比，除了省显存还有什么差别（推理时）？

<details><summary>答案要点</summary>

1. A: 8×896，B: 896×8；B 初始化为 0 使初始增量为 0，训练开始时等价于原模型，不破坏预训练能力。
2. 训练时模型学的是"看到 eos 就停"，换行符不是终止符，模型会继续生成，
   导致答案后面拖一串文本，严格判分必错、格式分永远拿不到。
3. 推理时可以合并回原权重（W + BA），不增加延迟；也可以不合并、按需切换适配器。
</details>

#### 卡住了怎么办

- dry-run 里 LoRA 参数是 0 → 正常，替身模型没有注意力层，警告里已说明。
- 真跑 OOM → `--batch-size 1 --grad-accum 16`，并确认梯度检查点开着。

---

### Day 13 · 事故课：同配方重训为什么差 0.30（周六）

**今天的核心问题**：同样的配置、同样的数据，为什么三次重训的冲突格是 0.282 / 0.429 / 0.580？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `TRAINING_REPORT.md` §3.5 与 §4.1（60 分钟）+ `INTERVIEW_QA.md` §5.4（30 分钟） |
| 动手 1.5 h | ① 从 `reports/RESULTS.json` 抽出三次 run 的四格；② 读 McNemar 对比文件；③ 画散点 |
| 写笔记 0.5 h | 《我为什么从此不信 0.02 的提升》 |
| 复习 0.5 h | 回答 D12 的 3 题 |

#### 精读清单（带问题读）

1. §3.5 的事故复盘——带着问题：**根因是什么？为什么修了种子之后三次还是不一样？**
2. §4.1 的四行表——带着问题：**一致格稳定在 0.96–0.99，冲突格 0.28–0.58，这说明什么？**
3. `reports/compare_sft_fulltrain_dev_vs_trained_dev.md`——带着问题：**Δ 与 p 值各是多少？**

#### 动手清单

```powershell
# 1) 三次 run 的冲突格
python -c "import json;d=json.load(open('reports/RESULTS.json',encoding='utf-8'));print(json.dumps(d.get('main',{}),ensure_ascii=False)[:600])"

# 2) 找对比报告
dir reports\compare_*.md

# 3) 自己算：三次冲突格的均值、极差、标准差
#    期望：均值 ≈ 0.43，极差 0.298，标准差 ≈ 0.12
```

#### 产出物

`notes/d13_方差.md`：

```markdown
## 三次重训
| run | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 |
|---|---:|---:|---:|---:|
| run1 | | | | |
| run2 | | | | |
| run3 | | | | |

## 我的结论（一句话）
## 一个反例检验
如果一个改动让冲突格 +0.03，我能说它有效吗？为什么不能？
```

#### 自测 3 题

1. 种子修好了，为什么三次结果还是不同？（提示：什么没被固定？）
2. 一致格很稳、冲突格很飘，这提示"模型学到的"是什么？
3. 如果面试官问"你的 0.58 可信吗"，你怎么答？

<details><summary>答案要点</summary>

1. 种子只固定了初始化与数据顺序；GPU 上还有非确定性算子（cuDNN benchmark、原子加、
   kernel 调度）、以及数据加载的线程顺序。**同一份代码≠同一条轨迹**。
2. 一致格是"先验与图一致"的简单题，模型很快学会格式与常见答案；
   冲突格需要真正读图，是否学成"读图"取决于优化路径，所以方差大。
3. 答："0.58 是某一次 run 的点估计，同一配方三次是 0.28/0.43/0.58；
   所以我不把单次差异当结论，我报的是跨 run 的区间，并且所有配对比较都用 McNemar 在同一次 run 内做。"
</details>

#### 卡住了怎么办

- `RESULTS.json` 里没有 `main` → 跑一次 `python -m stage9_report.collect` 重新生成。
- 找不到对比文件 → `python -m stage5_intervene.compare_arms --a sft_fulltrain_dev --b trained_dev`。

---

### Day 14 · 周复盘 + Gate（周日）

| 时段 | 内容 | 产出 |
|---|---|---|
| 2 h | 白板画 prefix 布局 + 显存四项账（权重/激活/优化器/缓存），讲 10 分钟并录音 | `notes/d14_录音.m4a` |
| 1 h | 重做 D8–D13 自测题 | 错题本 |
| 1 h | 跑下面两条验收，补齐笔记 | 输出存 `notes/` |

```powershell
python -m stage2_model.verify_stage2 --load     # 期望 7 PASS / 0 SKIP
python -m stage3_train.verify_stage3            # 期望 7 PASS（无 checkpoint 时部分 SKIP）
```

#### 本周 Gate

- [ ] 能画 prefix 布局，标出视觉/问题/答案三段与 `-100` 区间
- [ ] 能列出显存四项账，并解释"为什么 8GB 能塞下 589.5M"
- [ ] 能解释 loss mask 的 4 条关键断言，以及改坏后各自的现象
- [ ] 能说清 LoRA 的 1,081,344 怎么算、EOS 为什么必须用 tokenizer 的
- [ ] 能复述重训方差事故：根因、表现、结论
- [ ] `notes/` 下有 d08–d13 六个文件

#### 本周常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| dry-run 后真 checkpoint 变小 | `--out` 没指 `_scratch` | 重训，或从 `outputs/ckpt/sft_seed17` 恢复 |
| SFT 后答案拖一串字 | 没用 eos_token | 已在 dataset.py 修，检查是否回退 |
| LoRA 参数为 0 | dry-run 替身模型 | 正常，真权重才挂 |

---

## 第 3 周 · 评测与统计（Day 15–21）

> **本周要回答**：这些数字凭什么可信？——这一周最容易被追穿，别赶进度。
>
> **本周结束时你必须有**：能**从原始预测文件独立复算**四格与两个效应，并与报告对到小数点后三位。

### 本周地图

| 天 | 主题 | 主要产出 | 依赖 |
|---|---|---|---|
| D15 | 2×2 与四个条件 | 条件-问题对照表 | D6 |
| D16 | 统计 I：Wilson 与 bootstrap | 手写 wilson + 聚类 bootstrap | D15 |
| D17 | 统计 II：McNemar 与 Holm | 手写 mcnemar + 复算外部基线 p | D16 |
| D18 | **三层结论**（pilot→full→locked） | 《结论为什么反转》 | D15–D17 |
| D19 | 外部基线 | 《我们赢了，但这说明什么》 | D18 |
| D20 | 遮挡与画风 | 四种干预对照表 | D15 |
| D21 | 周复盘：从原始文件复算 | 独立复算脚本 + 对账 | D15–D20 |

---

### Day 15 · 2×2 与四个条件（周一）

**今天的核心问题**：一个"条件"到底改变了什么？四个条件各自能回答什么问题？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage4_eval/run.py`（40 分钟）+ `predictor.py::image_for` 与 `predict_all`（50 分钟） |
| 动手 1.5 h | ① 跑 prior 基线；② 读一条预测记录的全部字段；③ 画条件表 |
| 写笔记 0.5 h | 2×2 表 + 四条件表，标出每个条件"能回答什么问题" |
| 复习 0.5 h | 回答 D13 的 3 题 |

#### 精读清单（带问题读）

1. `predictor.py::image_for`——带着问题：**`mismatched_image` 的图是怎么选的？为什么必须来自同一分布？**
2. `run.py` 的 `suite_of`——带着问题：**`{acuity_bin}_{consistent|conflict|neutral}` 这套命名怎么支撑四格统计？**
3. `INTERVIEW_QA.md` §6.1——带着问题：**`image_only` 条件为什么必要？**

#### 动手清单

```powershell
# 1) 规则先验基线（0 显存，约 30 秒）
python -m stage4_eval.run --model prior --suite dev_test --run-id prior_dev
# 期望：四格 1.000 / 0.000 / 1.000 / 0.000；overall 0.5
#       含义：只靠先验作答，一致格全对、冲突格全错 —— 这就是"盲基线"

# 2) 看一条预测
python -c "import json;print(json.dumps(json.loads(open('outputs/eval/prior_dev/predictions.jsonl',encoding='utf-8').readline()),ensure_ascii=False,indent=1))"

# 3) 出报告
python -m stage4_eval.report --run-id prior_dev --baseline prior_dev
```

#### 产出物

`notes/d15_条件.md`：

| 条件 | 图是什么 | 能回答什么 | 预期表现 |
|---|---|---|---|
| correct_image | 原图 | 基线能力 | 一致格高、冲突格低（若靠先验） |
| mismatched_image | 同分布的另一张图 | 图是否被使用 | 若答案不变 → 没看图 |
| prior_only | 灰图 | 纯文本能答多少 | 接近盲基线 |
| image_only | 原图，问题用模板化问法 | 去掉问句差异 | 与 correct 接近 |

#### 自测 3 题

1. `mismatched_image` 与 `correct_image` 逐格相同，能推出什么？不能推出什么？
2. 为什么需要 `prior_only`（灰图）？它和"只给问题"有什么区别？
3. 如果四个条件的答案一模一样，最可能是什么 bug？

<details><summary>答案要点</summary>

1. 能推出"模型几乎不用图"；不能推出"模型完全瞎"——灰图掉分说明它还用到一些视觉输入，
   只是不足以压过先验。
2. 灰图保留图像张量的形状与统计，只去掉内容，控制住了"有没有图"这个变量；
   纯文本会同时改变输入长度/分布。
3. 大概率是图像根本没进模型（路径错、预处理把图变全零、或 label/mask 把视觉位吃了）。
</details>

#### 卡住了怎么办

- `predictions.jsonl` 为空 → 检查 `PICOVLM_DATA` 是否指对（pilot 用默认，full 用 `data/full`）。
- 四格 n=0 → suite 名与数据里的 `acuity_bin` 不匹配，先跑 `stage1_data.validate`。

---

### Day 16 · 统计 I：Wilson 与聚类 bootstrap（周二）

**今天的核心问题**：20 条样本里对 19 条，准确率能写成 95% 吗？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `picovlm/stats.py::wilson_ci`、`bootstrap_ci`（50 分钟）+ `INTERVIEW_QA.md` §6.2（40 分钟） |
| 动手 1.5 h | ① 手写 wilson；② 与库对齐；③ 手写按 family 聚类的 bootstrap |
| 写笔记 0.5 h | 《为什么 20 条样本的 0.95 不能报成 95%》 |
| 复习 0.5 h | 回答 D15 的 3 题 |

#### 精读清单（带问题读）

1. `wilson_ci`——带着问题：**k=0 与 k=n 时端点会怎样？为什么要夹到 [0,1]？**
2. `bootstrap_ci`——带着问题：**它重采样的是什么单位？为什么本项目要按 family 重采样？**
3. `INTERVIEW_QA.md` §6.2——带着问题：**Wilson 与正态近似在 k=0 时差多少？**

#### 动手清单

```powershell
# 1) 手写 wilson（新建 notes/d16_wilson.py），在 (5,20) / (19,20) / (3,312) 三组上与库对齐
python notes/d16_wilson.py
# 期望：与 picovlm.stats.wilson_ci 差 < 1e-9

# 2) 看一眼真实数字
python -c "from picovlm.stats import wilson_ci;print(wilson_ci(19,20));print(wilson_ci(300,312));print(wilson_ci(3,312))"
# 期望：19/20 的区间明显比 300/312 宽（样本量决定区间宽度）

# 3) 聚类 bootstrap：对 family_id 去重后重采样，再聚合样本
```

#### 产出物

`notes/d16_wilson.py` + `notes/d16_ci.md`：

```markdown
## 三组区间
| k/n | point | Wilson 区间 | 正态近似区间 |
|---|---:|---|---|
| 19/20 | 0.95 | | |
| 300/312 | | | |
| 3/312 | | | |

## 一句话结论
（样本量决定的是"区间的宽度"，不是"点估计的可信度"）
```

#### 自测 3 题

1. 为什么 k=0 时正态近似会给出负的下界？Wilson 怎么避免的？
2. 按 family 聚类重采样与按样本重采样，哪个区间更宽？为什么？
3. CI 的重叠与否能不能直接当显著性检验？

<details><summary>答案要点</summary>

1. 正态近似用 p̂ ± z√(p̂(1-p̂)/n)，p̂=0 时方差为 0，区间退化成 [0,0] 甚至负值；
   Wilson 用 score 区间（解二次方程），端点天然落在 [0,1]。
2. 聚类通常更宽：同一 family 的样本相关，有效样本量小于名义样本量。
3. 不能，重叠不代表不显著、不重叠也不代表显著；配对数据必须用配对检验（McNemar）。
</details>

#### 卡住了怎么办

- 手写公式对不上 → 先抄一遍 `stats.py` 的实现，再合上默写。
- bootstrap 很慢 → 2000 次足够，别调到 20000。

---

### Day 17 · 统计 II：McNemar 与 Holm（周三）

**今天的核心问题**：两个模型在同一批样本上一个 0.705、一个 0.369，这个差是真的吗？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stats.py::mcnemar_exact`、`holm`（50 分钟）+ `INTERVIEW_QA.md` §6.3–6.4（40 分钟） |
| 动手 1.5 h | ① 手写 mcnemar；② 复算外部基线那组（428/72）；③ 跑 holm |
| 写笔记 0.5 h | 《为什么不能只看 p：效应量 + CI + 翻转对数》 |
| 复习 0.5 h | 回答 D16 的 3 题 |

#### 精读清单（带问题读）

1. `mcnemar_exact`——带着问题：**它只看哪两种格子？"都答对"和"都答错"为什么不进检验？**
2. `holm`——带着问题：**p_adj 为什么要保持单调不减？**
3. `INTERVIEW_QA.md` §6.3——带着问题：**五个 p 值一起看，族错误率会膨胀到多少？**

#### 动手清单

```powershell
# 1) 手写 exact McNemar（新建 notes/d17_mcnemar.py）：输入 b、c，输出双侧 p
python notes/d17_mcnemar.py
# 自测：mcnemar(0,10) 应与 stats.mcnemar_exact(0,10) 一致

# 2) 复算外部基线那组（428 / 72）
python -c "from picovlm.stats import mcnemar_exact;print(mcnemar_exact(428,72))"
# 期望：p ≈ 1.2e-62 量级

# 3) Holm 校正
python -c "from picovlm.stats import holm;print(holm([3.0e-90,9.1e-13,1.2e-62,1.95e-08,1.17e-239]))"
```

#### 产出物

`notes/d17_mcnemar.md`：

```markdown
## McNemar 的两个格子
（只有 A 对 B 错 / A 错 B 对 进检验；写成公式）

## 外部基线复算
b = 428, c = 72 → p = ？
结论：差 0.285，且不是偶然（p 极小）

## Holm 前后对比表
| 检验 | 原始 p | Holm p_adj | α=0.05 是否拒绝 |
```

#### 自测 3 题

1. 一致对（都答对）为什么不能进 McNemar？如果放进去会怎样？
2. 两个模型准确率都是 0.70，McNemar 会显著吗？什么情况下会？
3. Holm 与 Bonferroni 的区别是什么？谁更保守？

<details><summary>答案要点</summary>

1. 它们不提供"谁更好"的信息，只会稀释检验；放进去相当于把有效样本量放大，p 值失真。
2. 不一定：如果两模型错的是**同一批**样本（b=c=0），p=1；只有翻转不对称时（b≫c）才显著。
3. Holm 是逐步下降的 Bonferroni（排序后第 i 个乘 (m-i+1)），比 Bonferroni 略宽松，
   在控制 FWER 的前提下功效更高。
</details>

#### 卡住了怎么办

- p 值算成 0 → 用 `_p()` 打印成 `<1e-300`，别直接打印浮点 0。
- 手写二项分布溢出 → 用 `math.comb` + 对数，或直接调 `scipy.stats.binomtest` 对照。

---

### Day 18 · 三层结论：pilot → full → locked（周四）

**今天的核心问题**：同一套模型，为什么 pilot 的结论在 full 规模下反转了？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | 三份报告的四格与效应段：`reports/eval_sft_dev.md`、`eval_sft_fulltrain_dev.md`、`eval_final_locked.md`（各 30 分钟） |
| 动手 1.5 h | ① 把三份抄进一张表；② 自己算 prior_effect / acuity_effect；③ 对照 `INTERVIEW_QA.md` §7 |
| 写笔记 0.5 h | 《同一套模型，为什么结论会反转》 |
| 复习 0.5 h | 回答 D17 的 3 题 |

#### 精读清单（带问题读）

1. pilot 那份（0.950/0.000/1.000/0.100）——带着问题：**训练样本多少条？训练多少步？**
2. full 那份（0.965/0.580/0.939/0.558）——带着问题：**训练样本与步数各是多少倍？**
3. locked 那份（0.947/0.577/0.942/0.584）——带着问题：**它和 full dev 差多少？这点差说明什么？**

#### 动手清单

```powershell
# 1) 三份报告的核心表
python -c "import pathlib;[print(p.name) for p in pathlib.Path('reports').glob('eval_*.md')]"

# 2) 把三份的四格抄进一张表，算：
#    prior_effect = (一致格均值) - (冲突格均值)
#    acuity_effect = (易格均值) - (难格均值)

# 3) 核对：locked 的 grid.json
python -c "import json;d=json.load(open('outputs/eval/final_locked/grid.json',encoding='utf-8'));print({k:d[k] for k in ('cells','prior_effect','acuity_effect','interaction')})"
```

#### 产出物

`notes/d18_三层.md`：

| 层 | 训练样本 | 步数 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior_effect |
|---|---:|---:|---:|---:|---:|---:|---:|
| pilot | 318 | 237 | 0.950 | 0.000 | 1.000 | 0.100 | +0.95 |
| full dev | 19,998 | 2,500 | 0.965 | 0.580 | 0.939 | 0.558 | +0.385 |
| locked | 同上 | 同上 | 0.947 | 0.577 | 0.942 | 0.584 | +0.370 |

#### 自测 3 题

1. pilot 的结论"模型不看图"错了吗？为什么不能这么说？
2. 三层里哪一层的证据最强？为什么？
3. 如果只有 pilot 的数据，你会怎么写结论才不算过度声称？

<details><summary>答案要点</summary>

1. 不算错，是**范围受限**：在 318 条、237 步的设置下成立；换成 63 倍数据后不成立。
   正确表述是"在小数据/短训练下，先验压倒视觉"。
2. locked_test：一次性开封、样本最大（每格 1,250）、且事先没被用于调参。
   但它已被开封过一次，后续使用要声明。
3. 写"在 pilot 规模下观察到 X，尚不能外推到更大规模"，并给出规模外推的实验计划——
   这正是后来真去做的 full 重训。
</details>

#### 卡住了怎么办

- 报告文件缺失 → `python -m stage9_report.collect` 重新生成。
- 数字对不上 → 注意"宽松判分"与"严格判分"两套口径，先确认看的是哪一套。

---

### Day 19 · 外部基线：赢了之后要说什么（周五）

**今天的核心问题**：我们比 SmolVLM-500M 高 0.285，这证明了什么、没证明什么？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `reports/EXTERNAL_BASELINE_PLAN.md`（预注册，40 分钟）+ `EXTERNAL_BASELINE.md` 全表（50 分钟） |
| 动手 1.5 h | ① 复现报告；② 对比严格/宽松两套判分；③ 看空回答率 |
| 写笔记 0.5 h | 《三条如实读法》 |
| 复习 0.5 h | 回答 D18 的 3 题 |

#### 精读清单（带问题读）

1. 预注册文档里的"事前预期"——带着问题：**如果基线在冲突格反而更高，说明什么？**
2. 结果表里 `acuity_effect` 那一列——带着问题：**为什么 500M 是 +0.234，我们是 +0.006？**
3. 空回答率——带着问题：**256M 空回答 38.4%，这说明它的 0.05 准确率该怎么解读？**

#### 动手清单

```powershell
# 1) 重新生成外部基线报告（不重跑模型，只读已有预测）
python -m stage4_eval.external_report --runs ext_smolvlm500m_dev ext_smolvlm256m_dev --vs trained_seed17

# 2) 严格 vs 宽松
python -c "import json;d=json.load(open('reports/EXTERNAL_BASELINE.json',encoding='utf-8'));[print(i['model'],i['cells'],i.get('strict')) for i in d['items']]"

# 3) 看空回答率与延迟
```

#### 产出物

`notes/d19_external.md`：

```markdown
## 三个模型四格
| 模型 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | acuity_effect | 延迟 |
|---|---:|---:|---:|---:|---:|---:|
| 本项目 | 0.984 | 0.429 | 0.978 | 0.429 | +0.006 | 122 ms |
| SmolVLM-500M | 0.728 | 0.304 | 0.494 | 0.154 | +0.234 | 1321 ms |
| SmolVLM-256M | 0.048 | 0.058 | 0.003 | 0.000 | — | 1109 ms |

## 三条如实读法
1. 赢在"同分布 + 同模板"：…
2. 没证明通用能力：…
3. 500M 的 acuity 效应说明它更依赖分辨率：…
```

#### 自测 3 题

1. 为什么 500M 的 acuity_effect 是 +0.234？说明了什么机制？
2. 我们的模型为什么延迟只有它的 1/10？
3. 如果面试官说"你这是在自己的数据上比"，你怎么答？

<details><summary>答案要点</summary>

1. 它的 Resampler 把 576 压到更少 token，小字信息被压掉；分辨率一升（字变大），
   它就能读到——说明它的瓶颈在"看不清"，而非"不看"。
2. 视觉 token 576 + 0.5B 语言模型 + 单图 greedy 8 token；SmolVLM 的视觉编码器更大、
   生成也更啰嗦（爱输出 "A. A." 这类长串）。
3. 答："对，这是同分布评测，公平性协议写在预注册文档里（同一问题文本、原生长宽、
   同一判分）；它证明的是'在我的受控任务上我的方案更好'，不证明通用能力——
   通用能力要上 ChartQA/TextVQA 才谈得上，那部分我明确列为未做。"
</details>

#### 卡住了怎么办

- 报告生成失败 → 确认两个 run 目录存在且 `predictions.jsonl` 非空。
- 数字与 README 不一致 → 以 `EXTERNAL_BASELINE.json` 为准（README 是二手转述）。

---

### Day 20 · 遮挡与画风：证明"看对了地方"（周六）

**今天的核心问题**：换图只能证明"图有用"，怎么证明"用的是对的地方"？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage4_eval/occlusion.py` 三条件与 F 定义（60 分钟）+ `ood.py`（30 分钟） |
| 动手 1.5 h | ① 手算 F；② 看 OOD 的空回答率；③ 复现遮挡报告（可选，需 GPU 约 3 分钟） |
| 写笔记 0.5 h | 《四种干预各自证明什么》 |
| 复习 0.5 h | 回答 D19 的 3 题 |

#### 精读清单（带问题读）

1. `occlusion.py` 的 `gold_masked` 与 `random_masked`——带着问题：**为什么必须要有 random 对照？**
2. `F = (掉金标 − 掉随机) / 掉金标`——带着问题：**F 的取值范围与极端值含义？**
3. `ood.py` 的 `compare`——带着问题：**为什么单独统计"空回答率"？**

#### 动手清单

```powershell
# 1) 手算 F（用报告里的三个数）
#    clean 0.712 / gold 0.603 / random 0.712
#    掉金标 = 0.712-0.603 = 0.109；掉随机 = 0.000 → F = 1.000

# 2) 复现（可选，约 3 分钟 GPU）
python -m stage4_eval.occlusion --limit 312 --run-id occ_check --connector outputs/ckpt/sft_seed17/connector.pt --adapter outputs/ckpt/sft_seed17/lora

# 3) 画风迁移
python -m stage4_eval.ood --in-domain sft_dev --ood sft_ood
```

#### 产出物

`notes/d20_干预.md`：

| 干预 | 改了什么 | 证明什么 | 关键数字 |
|---|---|---|---|
| 换图 | 换成别的图 | 图是否被使用 | 0.705 → 0.369，p=3e-90 |
| 灰图 | 去内容保形状 | 纯文本上限 | 0.138 |
| 遮挡 | 涂掉金标柱 | 用没用对地方 | F=+1.000，p=2e-08 |
| 换画风 | 同数据换样式 | 是否依赖表面统计 | 0.512 → 0.000，97.5% 空串 |

#### 自测 3 题

1. 掩掉金标柱掉 0.109、掩掉随机柱掉 0，这个对比说明了什么？
2. 画风迁移后 97.5% 是空回答，这算"答错"还是"不会答"？为什么这个区分重要？
3. F 可能是负数吗？什么情况下出现？

<details><summary>答案要点</summary>

1. 模型确实定位到了正确的那根柱子；如果它随便看，掩哪根都应该掉差不多的分。
2. 是"根本不出话"（模型没学会这种视觉分布下的输出格式），不是"看错答错"；
   区分它决定了修法：前者要扩数据分布，后者要改注意力/分辨率。
3. 可能：掩掉随机柱反而掉得更多（说明模型依赖的恰好是被掩的那根，而金标柱没被用）。
</details>

#### 卡住了怎么办

- 遮挡跑出 clean 0.000 → 检查是否误设 `HF_HOME`（tokenizer 变 vocab=1）；
- 或没传 `--connector`（用了随机连接器）。

---

### Day 21 · 周复盘：从原始文件独立复算（周日）

**今天只有一个任务**：不看报告，从 `predictions.jsonl` 复算出四格与两个效应。

```powershell
# 新建 notes/d21_recompute.py，要求：
# 1) 读 outputs/eval/final_locked/predictions.jsonl
# 2) 按 acuity_bin + prior 关系分四格，算准确率
# 3) 算 prior_effect 与 acuity_effect
# 4) 与 outputs/eval/final_locked/grid.json 对账，打印 diff
python notes/d21_recompute.py
# 期望：四格数字一致到 1e-9，效应一致到 1e-9
```

| 时段 | 内容 |
|---|---|
| 2 h | 写复算脚本（卡住允许看 `stage4_eval/analyse.py`，但不许直接 import 它） |
| 1 h | 对账 + 解释每一个不一致（若有） |
| 1 h | 跑 `python -m stage8_system.verify --profile core`，逐项解释每个检查在防什么 |

#### 本周 Gate

- [ ] 能不看报告，从预测文件复算出四格与效应
- [ ] 能解释 Wilson 与 McNemar 各自解决什么问题，为什么不能互相替代
- [ ] 能讲清三层结论的差异与原因
- [ ] 能说出外部基线的三条如实读法
- [ ] 能解释 F=+1.000 与 OOD 97.5% 空串各自意味着什么
- [ ] `notes/` 下有 d15–d20 六个文件 + d21 复算脚本

#### 本周常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| 四格 n=0 | suite 名不匹配 | 先 validate，再确认 acuity_bin |
| p 打印成 0 | 浮点下溢 | 用 `<1e-300` 表示 |
| 报告里数字查不到 | 派生值没写进 RESULTS.json | 跑一次 collect |

---

## 第 4 周 · 干预、具身与面试（Day 22–30）

> **本周要回答**：我能不能在压力下讲清楚，而且不装懂？
>
> 前三天半（D22–D24）补完实验部分，D25–D26 补具身，D27–D30 全部用于"讲出来"。

### 本周地图

| 天 | 主题 | 主要产出 | 依赖 |
|---|---|---|---|
| D22 | GRPO 原理 | 手算一组优势 + 《三个前提》 | D12 |
| D23 | RQ2 四臂 | 《为什么必须有 plain 对照》 | D22 |
| D24 | 负结果与"RL 在 VLA 的位置" | 负结果清单 | D23 |
| D25 | 具身 / VLA 扫盲 | VLM→VLA 架构图 | D24 |
| D26 | 具身 12 追问 + 诚实模板 | 12 题录音 | D25 |
| D27 | 题库 Q1–Q36 | 含糊题清单 | D1–D21 |
| D28 | 题库 Q37–Q72 + 三段自述 | 三段音频 + 数字速查 | D27 |
| D29 | 模拟面试 + 手撕 | 复盘记录 | D27–D28 |
| D30 | 总复盘 | 一页 A4 + 自评对照 | 全部 |

---

### Day 22 · GRPO 原理（周一）

**今天的核心问题**：组内比较为什么能替代价值网络？为什么 200 组里有 162 组根本没产生梯度？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `stage5_intervene/grpo.py` 全文（60 分钟）+ `INTERVIEW_QA.md` §7.5（30 分钟） |
| 动手 1.5 h | ① 手算一组优势；② 读 loss 与梯度；③ 跑 2 步探针 |
| 写笔记 0.5 h | 《GRPO 的三个前提》 |
| 复习 0.5 h | 回答 D20 的 3 题 |

#### 精读清单（带问题读）

1. `reward()`——带着问题：**`w_correct=1.0, w_format=0.2, w_conflict=2.0` 这三项各在奖励什么？**
2. `group_advantages()`——带着问题：**全组同分时为什么返回 0？返回 0 意味着什么？**
3. `grpo_loss()`——带着问题：**单次更新时 ratio≡1，clip 为什么不起作用？这个取舍写在哪？**

#### 动手清单

```powershell
# 1) 手算：4 个样本奖励 [1.0, 1.0, 0.2, 0.0] → 均值、标准差、各自优势
#    写到 notes/d22_adv.md，再用代码核对
python -c "from stage5_intervene.grpo import group_advantages;print(group_advantages([1.0,1.0,0.2,0.0]))"

# 2) 2 步探针（约 40 秒，GPU）
python -m stage5_intervene.train --method grpo --steps 2 --limit 4 --group-size 2 --out outputs/ckpt/_scratch_grpo

# 3) 看真实 run 的日志：162/200 组同分意味着什么
python -c "import json;d=json.load(open('reports/train_logs.json',encoding='utf-8'));print(json.dumps(d.get('grpo',{}),ensure_ascii=False)[:500])"
```

#### 产出物

`notes/d22_grpo.md`：

```markdown
## 优势怎么算
（公式 + 一组具体数字）

## 三个前提
1. 组内要有多样性：…
2. 奖励要能分级：…
3. 要有参考/约束：…

## 为什么 162/200 组没梯度
（全对或全错 → 组内方差为 0 → 优势全 0 → loss 的梯度也为 0）
```

#### 自测 3 题

1. GRPO 与 PPO 的核心差别是什么？（提示：有没有 critic）
2. 如果奖励只有 0/1，G=2 时一组内出现 1/0 的概率要多高才有稳定梯度？
3. 本项目 GRPO 没有 KL 项，为什么？这个取舍的代价是什么？

<details><summary>答案要点</summary>

1. GRPO 用"组内均值"当 baseline，不需要 value network（省一个模型、省显存），
   PPO 需要 critic 估计优势。
2. 需要相当高：如果模型对该题的正确率是 p，一组内出现分歧的概率是 2p(1-p)，
   p=0.5 时才 50%；p=0.9 时只有 18% —— 这就是"难题才有效"的来源。
3. 8GB 装不下参考模型（Qwen2.5-0.5B 的另一份副本 + 优化器状态）；代价是没有约束，
   模型可能跑偏到"格式正确但内容退化"，所以必须与 SFT 基线做配对比较。
</details>

#### 卡住了怎么办

- 探针 OOM → 用 `--group-size 2 --limit 4`；关掉桌面程序。
- 优势全 0 → 正常，说明这组全对或全错。

---

### Day 23 · RQ2 四臂：为什么必须有 plain 对照（周二）

**今天的核心问题**：三种干预都"没显著赢"，是干预无效，还是实验设计有问题？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `reports/RQ2_ARMS.md`（60 分钟）+ `stage5_intervene/train.py` 的 `curriculum_order` / `augment_counterfactual`（30 分钟） |
| 动手 1.5 h | ① 逐臂回答"它到底改了什么"；② 读 McNemar 三组 p 值；③ 复算 Δ |
| 写笔记 0.5 h | 《为什么必须有 plain 对照臂》 |
| 复习 0.5 h | 回答 D22 的 3 题 |

#### 精读清单（带问题读）

1. `curriculum_order`——带着问题：**"头 40% 全是 easy/mid"具体怎么排？它想验证什么假设？**
2. `augment_counterfactual`——带着问题：**20 → 60 是怎么来的？增广的是"问法"还是"数值"？**
3. RQ2 表格——带着问题：**为什么 plain 臂（0.929/0.577/0.946/0.538）比基线还低？**

#### 动手清单

```powershell
# 1) 四臂表（每臂会打 correct_image 与 mismatched_image 两行）
python -m stage5_intervene.table_arms

# 2) 三组配对比较（已有的报告，直接读）
Get-ChildItem reports\compare_arm_plain_vs_*.md | ForEach-Object { $_.Name }
Get-Content reports\compare_arm_plain_vs_arm_counterfactual.md -Encoding utf8 | Select-Object -First 25

# 3) 自己算：每臂相对 plain 的 Δ 与翻转对数（从 predictions.jsonl 配对）
```

#### 产出物

`notes/d23_rq2.md`：

| 臂 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | vs plain | p |
|---|---:|---:|---:|---:|---|---:|
| plain | 0.929 | 0.577 | 0.946 | 0.538 | — | — |
| curriculum | 0.933 | 0.551 | 0.942 | 0.529 | ≈ −0.015 | 0.16 |
| counterfactual | 0.923 | 0.596 | 0.913 | 0.577 | ≈ +0.01 | 0.60 |
| grpo G=2 | 0.965 | 0.571 | 0.939 | 0.554 | ≈ +0.004 | 0.25 |

#### 自测 3 题

1. 如果只跑 curriculum vs 基线，会得出什么错误结论？为什么？
2. counterfactual 是"冲突格升、一致格降"，这个 trade-off 该怎么解读？
3. 三种干预相对 plain 都不显著，这个负结果的科学价值是什么？

<details><summary>答案要点</summary>

1. 会得出"课程有害"（相对基线掉了 0.022、p=0.0067）；但 plain 同向掉了 0.036，
   说明掉分来自"小样本多训 1,500 步的遗忘"，不是课程本身。
2. 它确实把注意力往"读图"推了一点（冲突 +0.016/+0.019），但代价是简单题变差；
   在不显著的前提下，不能声称净收益为正。
3. 它排除了"多训一会儿就会更好"这个解释，把"干预无效"与"训练量不足"分开了——
   这正是对照组存在的意义。
</details>

#### 卡住了怎么办

- `table_arms` 找不到 run → 先跑对应的 `stage4_eval.run`。
- p 值对不上 → 确认比较是在**共同样本**上做的（配对要求）。

---

### Day 24 · 负结果与"RL 在 VLA 的位置"（周三）

**今天的核心问题**：一个项目里最值钱的东西，为什么往往是负结果？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `INTERVIEW_QA.md` §9 全部（60 分钟）+ §13.2「训练范式同构」（30 分钟） |
| 动手 1.5 h | ① 列五个负结果，每个写"排除了什么解释"；② 读 `rft.py` 的保留率 |
| 写笔记 0.5 h | 负结果清单（面试时可主动抛） |
| 复习 0.5 h | 回答 D23 的 3 题 |

#### 精读清单（带问题读）

1. §9 的五个负结果——带着问题：**每个负结果"否掉"了哪个看似合理的解释？**
2. `rft.py::build`——带着问题：**拒绝采样的保留率低到多少时，RFT 就不值得做？**
3. §13.2——带着问题：**SFT→RL 的两阶段，与 VLA 里的"行为克隆→RL 微调"是什么关系？**

#### 动手清单

```powershell
# 1) 负结果清单（自己整理，不抄）
# 2) RFT 保留率：跑一次小规模
python -m stage5_intervene.build_rft --limit 40 --group-size 4
# 期望：打印 keep_rate；若为 0，说明模型在该分布上"全错"，RFT 无数据可用
```

#### 产出物

`notes/d24_负结果.md`：

| # | 负结果 | 它排除了什么解释 |
|---|---|---|
| 1 | pilot 的"不看图"在 full 规模反转 | 排除了"模型结构缺陷"，指向"数据量/训练量" |
| 2 | GRPO vs 基座 Δ+0.002、p≈1 | 排除了"RL 一定比 SFT 好" |
| 3 | 三臂 vs plain 全 n.s. | 排除了"干预本身有害/有益" |
| 4 | 检索 recall@1 = 0.083 | 排除了"冻结特征 + 平均池化够用" |
| 5 | OOD 97.5% 空串 | 排除了"模型学到了通用图表理解" |

#### 自测 3 题

1. GRPO 两次重训都是零效应，最可能的原因是什么？（提示：看同分比例）
2. 检索 recall@1 = 0.083，是"检索方法不行"还是"特征不行"？怎么区分？
3. 面试官说"你的负结果是不是说明方法没用"，你怎么接？

<details><summary>答案要点</summary>

1. 任务对当前模型太简单（一致格 0.98+）或太难（冲突格全错），组内没有多样性，
   优势恒为 0，等于没更新——162/200 组同分就是证据。
2. 需要消融：换池化方式（max/attention）、换特征层、或换更强编码器；
   本项目只做了"平均池化 + 冻结 SigLIP"这一种，所以只能结论"这条路线不够"。
3. 接："负结果说明的是'在这个设置下这个干预没有可测收益'，
   它排除了'多训就会好'与'干预有害'两种解释；把它写出来比硬报一个 +0.01 更可信。"
</details>

#### 卡住了怎么办

- RFT keep_rate=0 → 正常，记为结果（说明模型在该 split 上零正确），不是报错。

---

### Day 25 · 具身 / VLA 扫盲（周四）

**今天的核心问题**：一个没做过具身的人，怎么在 40 分钟内把 VLA 讲到"不外行"？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `INTERVIEW_QA.md` §13.1–13.3（VLA 定义、三层关系、三条用处） |
| 动手 1.5 h | 画 `图像 + 指令 → VLM 骨干 → [文本头 / 动作头]`，标出 RT-2 / OpenVLA / π0 的差异点与你项目的位置 |
| 写笔记 0.5 h | 《VLM 与 VLA 的四个区别》 |
| 复习 0.5 h | 回答 D24 的 3 题 |

#### 精读清单（带问题读）

1. §13.1 的 VLA 定义——带着问题：**VLA 与"VLM + 机械臂脚本"的本质差别是什么？**
2. §13.3 三条对 VLA 的用处——带着问题：**"先验 vs 视觉"的诊断，对 VLA 的数据配比有什么用？**
3. 动作三种表示——带着问题：**离散 token / 连续回归 / flow matching，各自适合什么场景？**

#### 动手清单

```markdown
# 在 notes/d25_vla.md 里画（ASCII 或截图）：
图像 + 语言指令
      │
   [VLM 骨干]  ← 视觉编码器 + LLM
      │
   ┌──┴──┐
[文本头] [动作头] → 动作序列（7 维：Δxyz + Δrpy + 夹爪）
```

对照写清：

| 工作 | 动作怎么出 | 关键改动 |
|---|---|---|
| RT-2 | 动作离散成 token | 与文本同表 |
| OpenVLA | 离散 token + 开源 | 大规模机器人数据 |
| π0 | flow matching 连续动作 | 动作专家头 |
| 本项目 | 不出动作 | 只做"读图诊断" |

#### 产出物

`notes/d25_vla.md`：一张图 + 一张表 + 一段 150 字的"我的项目在 VLA 版图里的位置"。

#### 自测 3 题

1. VLA 与 VLM 的四个区别是什么？
2. 为什么动作要离散成 token？离散化有什么代价？
3. 你的项目对 VLA 有什么用？（三条，要具体到"哪个环节省了什么"）

<details><summary>答案要点</summary>

1. 输出空间（文本 vs 连续动作）、时序（单步 vs 闭环多步）、输入（多视角/本体状态）、
   实时性（秒级 vs 10–100 Hz）。
2. 复用 LLM 的词表与交叉熵，训练简单；代价是精度损失（每维几百个 bin）、
   高频控制下延迟高。
3. ① 数据配比：若模型靠先验，就多喂冲突样本；② 评测：acuity 分箱能定位"看不清"还是
   "不看"；③ 选型：token 预算/延迟的取舍表可直接迁移到"控制频率 vs 分辨率"的决策。
</details>

#### 卡住了怎么办

- 名词太多记不住 → 只记四件事：输出是动作、要闭环、要多视角、要实时。

---

### Day 26 · 具身 12 追问 + 诚实模板（周五）

**今天的核心问题**：被问"你做过真机吗"，第一句话怎么答才不掉分？

#### 时间安排

| 时段 | 内容 |
|---|---|
| 精读 1.5 h | `INTERVIEW_QA.md` §13.5 的 12 个追问、§13.6 红线、§13.7 模板 |
| 动手 1.5 h | 每题录音 60–90 秒，回放标记"卡住/编造"处 |
| 写笔记 0.5 h | 把卡住的 3 题写成卡片：一句话定义 + 我知道的边界 |
| 复习 0.5 h | 回答 D25 的 3 题 |

#### 动手清单

```markdown
# 12 题（从 §13.5 抄题目，逐题录音）：
1. 你做过真机吗？
2. sim2real gap 你怎么处理？
3. 动作频率多少？为什么？
4. 多视角怎么融合？
5. 语言指令怎么进模型？
6. 数据从哪来？多少条够？
7. 怎么评估成功率？
8. 失败模式有哪些？
9. 实时性怎么保证？
10. 与 RT-2/OpenVLA 的差别？
11. 你会怎么从零做一个 VLA？
12. 你的项目对 VLA 有什么用？
```

#### 产出物

`notes/d26_12问.md`：每题一行"我的开场句"（≤ 25 字）+ 一句"我的边界"。

#### 自测 3 题

1. "你做过真机吗"的标准答法是什么结构？
2. 三条红线是什么（哪些话绝对不能说）？
3. 如果被追问"那你怎么知道你的结论对真机有用"，怎么答？

<details><summary>答案要点</summary>

1. 结构：先直说"没做过真机"→ 立刻说我做过什么（受控实验/诊断/评测）→
   再说"如果要做，我会先从 X 开始"（给出可执行的第一步）。
2. 不编造实验、不夸大迁移性、不把"没做过"说成"做过但很简单"。
3. "我不知道，这需要真机验证；我能提供的是诊断方法和一个可证伪的假设，
   真机上第一步应该做的是复现同样的 2×2 四格。"
</details>

#### 卡住了怎么办

- 说不下去 → 回到"一句话定义 + 我知道的边界"两段式，别硬撑。

---

### Day 27 · 面试题库第一遍（Q1–Q36，周六）

| 时段 | 内容 |
|---|---|
| 2 h | 按 `INTERVIEW_QA.md` 目录顺序口述 Q1–Q36（每题 90 秒），录音 |
| 1 h | 回放，只记"答得含糊"的题号 |
| 1 h | 重答含糊题，写进 `notes/面试错题.md` |

**产出**：含糊题清单（目标 ≤ 8 题）。

#### 本日 Gate（轻）

- [ ] Q1–Q36 全部过了一遍（哪怕答得差）
- [ ] 含糊题 ≤ 8 道，且已重答一次

---

### Day 28 · 题库第二遍 + 三段自述（周日）

| 时段 | 内容 |
|---|---|
| 2 h | Q37–Q72，同样口述 + 回放 |
| 1 h | 录 30 秒 / 3 分钟 / 10 分钟三段自述，各 2 遍，选最好 |
| 1 h | 对照 §0 检查"四件套"（问题—方法—结论—证据强度）是否齐全 |

**产出**：三段音频 + 数字速查表背下来（见[附录 A](#附录-a--数字速查面试前背这张表)）。

#### 本日 Gate

- [ ] 三段自述各有一版"自己听着不尴尬"的录音
- [ ] 附录 A 的 30 个数字能背出 25 个以上

---

### Day 29 · 模拟面试 + 手撕（周一）

| 时段 | 内容 |
|---|---|
| 1.5 h | 找同学/家人当面试官，按 §1 画像表随机抽 3 种角色，各问 15 分钟 |
| 1.5 h | 手撕四题（限时 15 分钟/题）：多头注意力、LoRA 层、Wilson、McNemar |
| 1 h | 复盘：哪题卡住、哪句话是"背的"而不是"懂的" |

#### 本日 Gate

- [ ] 模拟面试 20 题答对 ≥ 16 题
- [ ] 四道手撕题全部能跑通（不看答案）

---

### Day 30 · 总复盘（周二）

| 时段 | 内容 | 产出 |
|---|---|---|
| 1 h | 把 30 天笔记压缩成一页 A4（只留结论、数字、易错点） | `notes/d30_一页纸.md` |
| 1 h | 重做 §0.5 自评表，对照 Day 1 的分数 | 对照表 |
| 1 h | 面试错题再过一遍 | 错题本关闭 |
| 1 h | 反问清单（§15）+ 简历三行版定稿 | 简历定稿 |

#### 最终验收（九条全打勾才算毕业）

- [ ] 30 秒 / 3 分钟 / 10 分钟自述，各有一版录音
- [ ] 能白板推导 `8 × fs`，并举反例
- [ ] 能从 `predictions.jsonl` 独立复算四格与效应
- [ ] 能手写 Wilson 与 McNemar，并解释为什么不用卡方
- [ ] 能解释 loss mask 四条断言及"改坏会怎样"
- [ ] 能讲清三层结论（pilot → full → locked）
- [ ] 能接住 5 道压力题（"这不是显然的吗"等）
- [ ] 具身 12 问答得上 10 题
- [ ] `verify --profile core` 全绿，且能逐项解释在防什么

---

## 附录 A · 数字速查（面试前背这张表）

### A.1 模型与成本

| 项 | 数值 |
|---|---|
| 总参数 | 589.5M（视觉 93M + 语言 494M + 连接器 2.30M） |
| 可训练参数 | 3.38M（LoRA 1.08M + 连接器 2.30M），占 0.57% |
| 视觉 token | 576（mlp）/ 144（pixelshuffle）/ 64（resampler） |
| 推理延迟 | 196 ms（基准）/ 76 ms（S6 单图） |
| 推理显存 | 1,416 MiB（基准）/ 1,340 MiB（S6） |
| 训练峰值 | align 5.8 GB / SFT 3.77 GB / GRPO 3.7 GB |

### A.2 数据

| 项 | 数值 |
|---|---|
| pilot | 318 train / 78 val / 80 dev / 160 locked，636 图 |
| full | 19,998 / 2,496 / 1,248 / 5,000，28,742 图 |
| 先验强度 ρ | 请求 0.7，实测 0.74（pilot）/ 0.70（full） |
| acuity 阈值 | easy ≥ 6.5 px、mid ≥ 4.5 px、extreme < 3.0 px |
| 实测字形 | 3.0–9.0 px（中位 6.0），≈ 6.2 × font_scale |

### A.3 结果

| 项 | 数值 |
|---|---|
| pilot（dev 80） | 0.950 / 0.000 / 1.000 / 0.100 |
| full dev（312/格） | 0.965 / 0.580 / 0.939 / 0.558 |
| locked（1,250/格） | 0.947 / 0.577 / 0.942 / 0.584 |
| prior_effect（locked） | +0.370 [+0.340, +0.400] |
| acuity_effect（locked） | +0.005 [−0.013, +0.023]（跨 0） |
| 换图（locked） | 0.763 vs 0.342，p < 1e-300 |
| 重训三次冲突格 | 0.282 / 0.429 / 0.580（±0.15） |
| 外部基线 500M | 0.728 / 0.304 / 0.494 / 0.154，acuity +0.234，p=1.2e-62 |
| 外部基线 256M | 0.048 / 0.058 / 0.003 / 0.000，空回答 38.4% |
| 遮挡 | clean 0.712 / gold 0.603 / random 0.712，F=+1.000，p=2.0e-08 |
| 画风迁移 | 0.512 → 0.000，空回答 97.5%，p=9.1e-13 |
| 检索 | recall@1 0.083、recall@3 0.167 |
| GRPO | 200 组 162 组同分，Δ+0.002，p≈0.69 |

---

## 附录 B · 命令清单

```powershell
# 环境与验收
python -m pytest -q
python -m stage8_system.verify --profile core

# 数据
python -m stage1_data.build --profile pilot --seed 17
python -m stage1_data.build --profile full --seed 17 --out data/full
python -m stage1_data.validate
python -m stage1_data.measure --spotcheck 12

# 模型
python -m stage2_model.smoke --load
python -m stage2_model.check_loss_mask
python -m stage2_model.verify_stage2 --load

# 训练（注意 --out 指 _scratch，别覆盖已有 checkpoint）
python -m stage3_train.align --dry-run
python -m stage3_train.align --limit 64 --max-steps 20 --out outputs/ckpt/_scratch_align
python -m stage3_train.sft --dry-run
python -m stage3_train.sft --limit 64 --max-steps 20 --out outputs/ckpt/_scratch_sft --init-connector outputs/ckpt/align/connector.pt

# 评测
python -m stage4_eval.run --model prior --suite dev_test
python -m stage4_eval.report --run-id prior_dev --baseline prior_dev
python -m stage4_eval.occlusion --limit 312
python -m stage4_eval.ood --in-domain sft_dev --ood sft_ood
python -m stage4_eval.external --model smolvlm-500m --rebuild
python -m stage4_eval.external_report --runs ext_smolvlm500m_dev ext_smolvlm256m_dev --vs trained_seed17

# 干预
python -m stage5_intervene.train --method grpo --steps 2 --limit 4 --group-size 2 --out outputs/ckpt/_scratch_grpo
python -m stage5_intervene.build_rft --limit 40 --group-size 4
python -m stage5_intervene.compare_arms --a trained_seed17 --b grpo_seed17_dev

# 成本与记忆
python -m stage6_ablation.measure
python -m stage7_memory.evaluate --part all --limit 24

# 报告
python -m stage9_report.collect
python -m stage9_report.figures
```

---

## 附录 C · 30 天打卡表

| 天 | 主题 | 学 | 做 | 写 | 复习 | 完成 |
|---|---|---|---|---|---|---|
| 1 | 全景与体检 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 2 | Transformer / VLM | ☐ | ☐ | ☐ | ☐ | ☐ |
| 3 | 数据引擎 I | ☐ | ☐ | ☐ | ☐ | ☐ |
| 4 | 先验四类 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 5 | acuity（硬） | ☐ | ☐ | ☐ | ☐ | ☐ |
| 6 | 划分与防泄漏 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 7 | W1 复盘 | ☐ | ☐ | ☐ | ☐ | Gate ☐ |
| 8 | SigLIP | ☐ | ☐ | ☐ | ☐ | ☐ |
| 9 | 连接器与 token | ☐ | ☐ | ☐ | ☐ | ☐ |
| 10 | loss mask | ☐ | ☐ | ☐ | ☐ | ☐ |
| 11 | 对齐 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 12 | SFT / LoRA | ☐ | ☐ | ☐ | ☐ | ☐ |
| 13 | 重训方差 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 14 | W2 复盘 | ☐ | ☐ | ☐ | ☐ | Gate ☐ |
| 15 | 2×2 与四条件 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 16 | 统计 I | ☐ | ☐ | ☐ | ☐ | ☐ |
| 17 | 统计 II | ☐ | ☐ | ☐ | ☐ | ☐ |
| 18 | 三层结论 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 19 | 外部基线 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 20 | 遮挡与画风 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 21 | W3 复盘 | ☐ | ☐ | ☐ | ☐ | Gate ☐ |
| 22 | GRPO | ☐ | ☐ | ☐ | ☐ | ☐ |
| 23 | RQ2 四臂 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 24 | 负结果 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 25 | 具身扫盲 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 26 | 具身 12 问 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 27 | 题库 Q1–36 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 28 | 题库 Q37–72 | ☐ | ☐ | ☐ | ☐ | ☐ |
| 29 | 模拟面试 | ☐ | ☐ | ☐ | ☐ | Gate ☐ |
| 30 | 总复盘 | ☐ | ☐ | ☐ | ☐ | 验收 ☐ |

---

## 附录 D · 笔记与错题本模板

### D.1 每日笔记（`notes/dNN_主题.md`）

```markdown
# Day NN · 主题

## 今天搞懂了什么（3 条，每条第 1 句必须是结论）
1.
2.
3.

## 还没搞懂的（1–3 条，明天第一个问）
1.

## 如果面试官问 X，我答 Y
- Q：
- A：

## 数字/文件锚点
- 引用了：`path:line`
- 关键数字：
```

### D.2 错题本（`notes/错题.md`）

```markdown
| 日期 | 题目 | 我当时的错答 | 正确要点 | 复查 D+2 | 复查 D+7 |
|---|---|---|---|---|---|
```

### D.3 自评量表（每周日打一次，0–3 分）

| 能力 | W1 | W2 | W3 | W4 |
|---|---:|---:|---:|---:|
| 讲清项目定位与三个 RQ | | | | |
| 解释 acuity 与"分辨率假变量" | | | | |
| 讲清数据公平性（family / 预注册 / locked） | | | | |
| 讲清模型结构与显存账 | | | | |
| 解释 loss mask 与训练正确性 | | | | |
| 解释 2×2 与四条件 | | | | |
| 手写 Wilson / McNemar | | | | |
| 解读三层结论 | | | | |
| 讲清外部基线的"赢"与"不说明什么" | | | | |
| 具身 12 问 | | | | |
| 30 秒 / 3 分钟自述 | | | | |

> 目标：W4 结束时，除"具身"外全部 ≥ 2 分；"具身"≥ 1.5 分（能诚实回答即可，不要求做过）。

### D.4 一句话

**这个项目最值钱的不是 0.58，是你知道 0.58 是怎么来的、什么时候会变成 0.28。**
把这句讲出来，比任何数字都有说服力。



