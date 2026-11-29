# 外部基线评测计划（预注册）

> 写于 2026-11-29，**在任何基线结果产生之前**。跑完回来对照，不许改协议。

## 0. 要回答什么

现在项目里所有对照都是"自己的消融"（prior 策略、plain 继续训、三个干预臂），
缺一个同题同图上的**现成小 VLM**。本计划要回答三个问题：

- **Q1 四格准确率**：在 `dev_test`（312 族/格）上，in-domain 微调的 0.59B 与我们自己的
  基线相比，零样本的现成小 VLM 差多少？
- **Q2 基线是否也"先验主导"**：它们的 `prior_effect` 与 VDR 是多少？如果也高，
  说明"先验主导"不是我们训出来的，而是这个任务 + 小模型的通病。
- **Q3 基线是否也受 acuity 影响**：`acuity_effect` 及其 CI。如果基线也跨 0，
  说明"acuity 不是瓶颈"是模型规模/数据的问题，不是我们架构的问题。

## 1. 公平性协议（跑之前写死）

| 项 | 规则 |
|---|---|
| 样本 | `dev_test` 全量 **1,248 条（312/格）**，与 `sft_fulltrain_dev` 逐条同 id |
| 条件 | 三种全跑：`correct_image` / `mismatched_image` / `prior_only`，复用 `stage4_eval.predictor.image_for` 的映射 |
| 图像预处理 | **各模型原生 processor**，不复用我们的 384 resize；报告里必须打印实际输入尺寸/视觉 token 数 |
| 问题文本 | 完全相同（`Sample.question`）；外层按模型 chat 模板包装，统一追加 "Answer with a single word or number, no explanation." |
| 解码 | greedy（`do_sample=False`），`max_new_tokens=8`（最长答案是 "category B"） |
| 判分 | 复用 `picovlm.answers.is_correct(mode="relaxed")`，与主实验同一条代码路径；strict 作附表 |
| 产物 | 每模型一个 run-id：`ext_smolvlm500m_dev` / `ext_smolvlm256m_dev`，结构与我们的 run 完全一致（`predictions.jsonl` / `records.json` / `grid.json`），好让 `stage4_eval.report` 与 `compare_arms` 直接吃 |
| **声明** | 我们的模型是 **in-domain 微调**，基线是 **zero-shot**；所有表格并列写这两个词，不许混着比 |

**基线清单**（都在 huggingface.co 上可达，实测 API 200）：

| key | repo | 参数量 | 选它的理由 |
|---|---|---:|---|
| `smolvlm-500m` | `HuggingFaceTB/SmolVLM-500M-Instruct` | 0.5B | 与我们的 589.5M 同量级，最直接的对照 |
| `smolvlm-256m` | `HuggingFaceTB/SmolVLM-256M-Instruct` | 0.26B | 缩放对照：小一半还能不能读图 |

`Qwen2.5-VL-3B` 暂不跑：bf16 权重 6.2GB，8GB 卡 + 桌面程序余量不够，硬跑会把结论变成"显存不足"而不是"模型不行"。

## 2. 步骤

### Step 1 下载与可用性（40 min）
- 预下载两个 repo 到 `.hf_cache/`（约 2GB）。
- 冒烟：一张图 + 一句问题，记录输出、视觉 token 数、单次延迟、峰值显存。
- 产出：`reports/baseline_smoke.md`。
- 卡点：transformers 5.24.1 的 `AutoModelForImageTextToText` 对 SmolVLM 的 chat template；
  若模板不兼容，回退到手写 `<|im_start|>user<|endoftext|>` 拼接。

### Step 2 适配器（1.5 h）
- 新增 `stage4_eval/external.py`：
  - `EXTERNAL_MODELS`：key → repo / 模板 / max_new_tokens；
  - `class ExternalVLM`：`load()`、`answer(image, question) -> str`、`n_visual_tokens`；
  - `predict_external(model_key, samples, run_id, conditions)`，内部走 `picovlm.eval_utils.predict`；
  - CLI：`python -m stage4_eval.external --model smolvlm-500m --suite dev_test --conditions correct_image --run-id ext_smolvlm500m_dev`。
- 单测 `tests/test_external.py`：模板渲染、答案解析、空串计数（用 fake processor，不加载权重）。

### Step 3 小样本冒烟（30 min）
- 每模型 40 条（每格 10 条），检查 `empty_rate`、是否退化成同一个答案、格式分是否正常。
- 若 `empty_rate > 20%`：先调解码（`min_new_tokens`、stop strings）再全量，不许带着问题跑全量。

### Step 4 全量推理（1.5–2 h）
- 2 模型 × 1,248 条 × 3 条件 = **7,488 次生成**；按 0.4 s/次估，约 50 min/模型。
- 断点续跑：每 100 条 flush，按 sample id 去重，中断不丢。
- 产出：`outputs/eval/ext_*/predictions.jsonl`。

### Step 5 报告与统计（1 h）
- `stage4_eval.report --run-id ext_*` 出 `grid.json` + markdown（四格、prior/acuity 效应、bootstrap）。
- 与 `sft_fulltrain_dev` 做 **McNemar 配对**（同 1,248 条）。
- 表：四格 + `prior_effect` + `acuity_effect` + VDR + `empty_rate` + 延迟/峰值显存。
- 产出：`reports/EXTERNAL_BASELINE.md`。

### Step 6 文档与收尾（1 h）
- README 结论区加"外部基线"小节；`REPORT.md` §6 从 `TODO` 改成实测；
  `CLAIMS.md` 加 1–2 条；`PROJECT_STATUS.md`。
- `stage8_system.verify --profile full` + `pytest`；commit + push。

**总计约 6 小时**（可压缩到 3.5 小时：只跑 500M、只跑两个条件）。

## 3. 做完的定义

1. 两个基线各 3,744 条预测，无崩溃，`empty_rate` 有数；
2. 判分走的是主实验同一条代码（不是另写一套）；
3. McNemar 有 n / 仅 A / 仅 B / p；
4. 文档里每个数字都能回到 `grid.json` 或 `predictions.jsonl`。

## 4. 风险与预案

| 风险 | 预案 |
|---|---|
| SmolVLM 在 transformers 5.24 上 API/模板变动 | 退回手写 chat 模板；仍不行换 `HuggingFaceM4/idefics3-8b` 之外的替代（LLaVA-OneVision-0.5B） |
| 输出不是单词（整句解释） | relaxed 判分支持"金标被包含"；仍不行则加 stop 词，并把 raw 样例贴进报告 |
| 空串率高 | 先查 eos / max_new_tokens；若确实失效，就作为"该模型在此分布崩溃"的结果报出来（与 E5 同构） |
| 显存不足 | 两个 ≤1GB，无风险；不跑 3B |
| 时间超预算 | 先只跑 `correct_image` + `mismatched_image`，`prior_only` 后补 |

## 5. 先写下的预期（事后对照）

- 我们模型在**一致格**应明显更高（in-domain 优势）；
- 基线在**冲突格**大概率也不高——零样本小模型本来就靠先验；
- **若基线在冲突格反而比我们高**，说明我们的训练在"抄先验"，这是比现在所有结果都值钱的发现。
