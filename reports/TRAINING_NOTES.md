# 训练过程记录

由 `python -m stage9_report.train_report --tag run2` 生成，数据源：`outputs/train/pipeline_run2/pipeline.jsonl` + `reports/train_logs.json`。

## 流水线

| # | 步骤 | 退出码 | 耗时 | 日志 |
|---:|---|---:|---:|---|
| 1 | `s0_check` | 0 ✅ | 3.0s | s0_check.log |
| 2 | `s1_validate` | 0 ✅ | 3.3min | s1_validate.log |
| 3 | `s2_smoke` | 0 ✅ | 8.9s | s2_smoke.log |
| 4 | `s3_align` | 0 ✅ | 45.5min | s3_align.log |
| | **合计** | | **49.1min** | |

## 两阶段训练

| 阶段 | 步数 | 墙钟 | loss 首→末(尾20均) | grad_norm 中位 | s/step | 峰值显存 | 尖峰 |
|---|---:|---:|---|---:|---:|---:|---:|
| align | 1249 | 45.3min | 12.1698 → 0.6035 (min 0.4511) | 0.537 | 2.202 | 5850 MiB | 2 |

## loss 尖峰

- `align` step 75：loss 2.836（中位 0.6395，lr 0.0009975065171295425）
- `align` step 80：loss 2.151（中位 0.6395，lr 0.000996818105036186）

## dev_test 四格（各轮对比）

| run | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior 效应 | acuity 效应 |
|---|---:|---:|---:|---:|---:|---:|
| sft_fulltrain_dev | 0.965 | 0.580 | 0.939 | 0.558 | +0.385 | +0.026 |
| final_locked | 0.947 | 0.577 | 0.942 | 0.584 | +0.370 | +0.005 |
