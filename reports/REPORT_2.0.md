# PicoVLM · 结果汇总（自动生成）

生成时间：20261129T043716Z

> 本文件由 `python -m stage9_report.collect` 生成，不要手改。
> 每个数字都能在 `reports/RESULTS.json` 与 `outputs/` 里找到来源。

## 1. 数据

- profile：`pilot`，seed 17
- 样本数：{'train': 318, 'val': 78, 'dev_test': 80, 'locked_test': 160}
- family 数：{'train': 318, 'val': 78, 'dev_test': 80, 'locked_test': 160}
- ρ 先验强度：请求 0.7 / 实测 **0.7406**
- acuity 分箱（实测阈值 {'easy_min_px_model': 6.5, 'mid_min_px_model': 4.5, 'extreme_max_px_model': 3.0, 'n_measurements': 636, 'median': 6.0, 'p05': 3.0, 'p95': 9.0, 'coverage': {'below_extreme': 0, 'hard': 304, 'mid': 48, 'easy': 284}, 'rule': 'easy: px >= easy_min; mid: mid_min <= px < easy_min; hard: extreme_max <= px < mid_min; extreme: px < extreme_max', 'source': '预注册常量（pilot 实测着墨高≈6.2×font_scale 时校准），写入即冻结'}）：{'hard': 304, 'easy': 284, 'mid': 48}
- 字形像素（模型输入侧，636 次测量）：median 6.0 px，IQR 4.0，范围 [3.0, 9.0]

## 2. 训练

| run | steps | 首步 loss | 末步 loss | 末步 lr |
|---|---:|---:|---:|---:|
| align_20261126T041655Z | 250 | 12.0716 | 0.5747 | 5.68e-09 |
| align_20261128T154219Z | 250 | 12.1698 | 0.7270 | 5.68e-09 |
| align_20261128T191250Z | 250 | 13.7086 | 0.7508 | 5.68e-09 |
| counterfactual_20261128T091817Z | 1500 | 0.0079 | 0.7036 | MISSING |
| curriculum_20261128T090204Z | 1500 | 0.0043 | 0.0002 | MISSING |
| plain_20261128T093454Z | 1500 | 0.0079 | 0.0002 | MISSING |
| sft_20261126T004058Z | 23 | 10.3022 | 0.7279 | 7.37e-07 |
| sft_20261126T021310Z | 24 | 9.7740 | 0.6299 | 1.01e-08 |
| sft_20261126T050131Z | 250 | 0.5825 | 0.4686 | 8.84e-10 |
| sft_20261128T162752Z | 250 | 0.5627 | 0.5013 | 8.84e-10 |
| sft_20261128T201619Z | 250 | 0.5844 | 0.4820 | 8.84e-10 |

## 3. 评测（RQ1：2×2 诊断，`correct_image` 条件）

| run | suite | n | accuracy | 95% CI |
|---|---|---:|---:|---|
| arm_counterfactual | easy_conflict | 312 | 0.596 | [0.541, 0.649] |
| arm_counterfactual | easy_consistent | 312 | 0.923 | [0.888, 0.948] |
| arm_counterfactual | hard_conflict | 312 | 0.577 | [0.521, 0.630] |
| arm_counterfactual | hard_consistent | 312 | 0.913 | [0.877, 0.940] |
| arm_curriculum | easy_conflict | 312 | 0.551 | [0.496, 0.606] |
| arm_curriculum | easy_consistent | 312 | 0.933 | [0.899, 0.956] |
| arm_curriculum | hard_conflict | 312 | 0.529 | [0.473, 0.584] |
| arm_curriculum | hard_consistent | 312 | 0.942 | [0.911, 0.963] |
| arm_grpo | easy_conflict | 312 | 0.571 | [0.515, 0.624] |
| arm_grpo | easy_consistent | 312 | 0.965 | [0.938, 0.980] |
| arm_grpo | hard_conflict | 312 | 0.554 | [0.499, 0.609] |
| arm_grpo | hard_consistent | 312 | 0.939 | [0.907, 0.961] |
| arm_plain | easy_conflict | 312 | 0.577 | [0.521, 0.630] |
| arm_plain | easy_consistent | 312 | 0.929 | [0.896, 0.953] |
| arm_plain | hard_conflict | 312 | 0.538 | [0.483, 0.593] |
| arm_plain | hard_consistent | 312 | 0.946 | [0.914, 0.966] |
| ext_smolvlm256m_dev | synth | 3744 | 0.104 | [0.095, 0.114] |
| ext_smolvlm500m_dev | synth | 3744 | 0.255 | [0.241, 0.269] |
| final_locked | easy_conflict | 1251 | 0.577 | [0.550, 0.604] |
| final_locked | easy_consistent | 1249 | 0.947 | [0.933, 0.958] |
| final_locked | hard_conflict | 1250 | 0.584 | [0.556, 0.611] |
| final_locked | hard_consistent | 1250 | 0.942 | [0.928, 0.954] |
| first_option-test | easy_conflict | 24 | 0.000 | [0.000, 0.138] |
| first_option-test | easy_consistent | 24 | 0.750 | [0.551, 0.880] |
| first_option-test | hard_conflict | 24 | 0.000 | [0.000, 0.138] |
| first_option-test | hard_consistent | 24 | 0.750 | [0.551, 0.880] |
| first_option-test | neutral | 24 | 0.417 | [0.245, 0.612] |
| grpo_g8_dev | easy_conflict | 312 | 0.279 | [0.232, 0.331] |
| grpo_g8_dev | easy_consistent | 312 | 0.994 | [0.977, 0.998] |
| grpo_g8_dev | hard_conflict | 312 | 0.276 | [0.229, 0.328] |
| grpo_g8_dev | hard_consistent | 312 | 0.987 | [0.968, 0.995] |
| grpo_seed17_dev | easy_conflict | 312 | 0.433 | [0.379, 0.488] |
| grpo_seed17_dev | easy_consistent | 312 | 0.984 | [0.963, 0.993] |
| grpo_seed17_dev | hard_conflict | 312 | 0.423 | [0.370, 0.479] |
| grpo_seed17_dev | hard_consistent | 312 | 0.978 | [0.954, 0.989] |
| oracle-test | easy_conflict | 24 | 1.000 | [0.862, 1.000] |
| oracle-test | easy_consistent | 24 | 1.000 | [0.862, 1.000] |
| oracle-test | hard_conflict | 24 | 1.000 | [0.862, 1.000] |
| oracle-test | hard_consistent | 24 | 1.000 | [0.862, 1.000] |
| oracle-test | neutral | 24 | 1.000 | [0.862, 1.000] |
| prior-test | easy_conflict | 24 | 0.000 | [0.000, 0.138] |
| prior-test | easy_consistent | 24 | 1.000 | [0.862, 1.000] |
| prior-test | hard_conflict | 24 | 0.000 | [0.000, 0.138] |
| prior-test | hard_consistent | 24 | 1.000 | [0.862, 1.000] |
| prior-test | neutral | 24 | 0.208 | [0.092, 0.405] |
| prior_dev | easy_conflict | 20 | 0.000 | [0.000, 0.161] |
| prior_dev | easy_consistent | 20 | 1.000 | [0.839, 1.000] |
| prior_dev | hard_conflict | 20 | 0.000 | [0.000, 0.161] |
| prior_dev | hard_consistent | 20 | 1.000 | [0.839, 1.000] |
| sanity-oracle | easy_conflict | 24 | 1.000 | [0.862, 1.000] |
| sanity-oracle | easy_consistent | 24 | 1.000 | [0.862, 1.000] |
| sanity-oracle | hard_conflict | 24 | 1.000 | [0.862, 1.000] |
| sanity-oracle | hard_consistent | 24 | 1.000 | [0.862, 1.000] |
| sanity-oracle | neutral | 24 | 1.000 | [0.862, 1.000] |
| sft_dev | easy_conflict | 20 | 0.000 | [0.000, 0.161] |
| sft_dev | easy_consistent | 20 | 0.950 | [0.764, 0.991] |
| sft_dev | hard_conflict | 20 | 0.100 | [0.028, 0.301] |
| sft_dev | hard_consistent | 20 | 1.000 | [0.839, 1.000] |
| sft_dev_seed23 | easy_conflict | 20 | 0.000 | [0.000, 0.161] |
| sft_dev_seed23 | easy_consistent | 20 | 0.950 | [0.764, 0.991] |
| sft_dev_seed23 | hard_conflict | 20 | 0.050 | [0.009, 0.236] |
| sft_dev_seed23 | hard_consistent | 20 | 1.000 | [0.839, 1.000] |
| sft_full_dev | easy_conflict | 312 | 0.029 | [0.015, 0.054] |
| sft_full_dev | easy_consistent | 312 | 0.968 | [0.942, 0.982] |
| sft_full_dev | hard_conflict | 312 | 0.051 | [0.032, 0.082] |
| sft_full_dev | hard_consistent | 312 | 0.952 | [0.922, 0.971] |
| sft_fulltrain_dev | easy_conflict | 312 | 0.580 | [0.525, 0.634] |
| sft_fulltrain_dev | easy_consistent | 312 | 0.965 | [0.938, 0.980] |
| sft_fulltrain_dev | hard_conflict | 312 | 0.558 | [0.502, 0.612] |
| sft_fulltrain_dev | hard_consistent | 312 | 0.939 | [0.907, 0.961] |
| sft_ood | easy_conflict | 20 | 0.000 | [0.000, 0.161] |
| sft_ood | easy_consistent | 20 | 0.000 | [0.000, 0.161] |
| sft_ood | hard_conflict | 20 | 0.000 | [0.000, 0.161] |
| sft_ood | hard_consistent | 20 | 0.000 | [0.000, 0.161] |
| trained_dev | easy_conflict | 312 | 0.282 | [0.235, 0.334] |
| trained_dev | easy_consistent | 312 | 0.990 | [0.972, 0.997] |
| trained_dev | hard_conflict | 312 | 0.272 | [0.226, 0.324] |
| trained_dev | hard_consistent | 312 | 0.984 | [0.963, 0.993] |
| trained_seed17 | easy_conflict | 312 | 0.429 | [0.376, 0.485] |
| trained_seed17 | easy_consistent | 312 | 0.984 | [0.963, 0.993] |
| trained_seed17 | hard_conflict | 312 | 0.429 | [0.376, 0.485] |
| trained_seed17 | hard_consistent | 312 | 0.978 | [0.954, 0.989] |
| verify-oracle | easy_conflict | 24 | 1.000 | [0.862, 1.000] |
| verify-oracle | easy_consistent | 24 | 1.000 | [0.862, 1.000] |
| verify-oracle | hard_conflict | 24 | 1.000 | [0.862, 1.000] |
| verify-oracle | hard_consistent | 24 | 1.000 | [0.862, 1.000] |
| verify-oracle | neutral | 24 | 1.000 | [0.862, 1.000] |
| verify_prior | easy_conflict | 312 | 0.000 | [0.000, 0.012] |
| verify_prior | easy_consistent | 312 | 1.000 | [0.988, 1.000] |
| verify_prior | hard_conflict | 312 | 0.000 | [0.000, 0.012] |
| verify_prior | hard_consistent | 312 | 1.000 | [0.988, 1.000] |

### 3b. 条件对比（S4 E0 矩阵）

| run | condition | suite | n | accuracy |
|---|---|---|---:|---:|
| arm_counterfactual | mismatched_image | easy_conflict | 312 | 0.250 |
| arm_counterfactual | mismatched_image | easy_consistent | 312 | 0.484 |
| arm_counterfactual | mismatched_image | hard_conflict | 312 | 0.292 |
| arm_counterfactual | mismatched_image | hard_consistent | 312 | 0.497 |
| arm_curriculum | mismatched_image | easy_conflict | 312 | 0.215 |
| arm_curriculum | mismatched_image | easy_consistent | 312 | 0.503 |
| arm_curriculum | mismatched_image | hard_conflict | 312 | 0.276 |
| arm_curriculum | mismatched_image | hard_consistent | 312 | 0.516 |
| arm_grpo | mismatched_image | easy_conflict | 312 | 0.179 |
| arm_grpo | mismatched_image | easy_consistent | 312 | 0.516 |
| arm_grpo | mismatched_image | hard_conflict | 312 | 0.240 |
| arm_grpo | mismatched_image | hard_consistent | 312 | 0.516 |
| arm_plain | mismatched_image | easy_conflict | 312 | 0.215 |
| arm_plain | mismatched_image | easy_consistent | 312 | 0.522 |
| arm_plain | mismatched_image | hard_conflict | 312 | 0.269 |
| arm_plain | mismatched_image | hard_consistent | 312 | 0.522 |
| final_locked | mismatched_image | easy_conflict | 1251 | 0.200 |
| final_locked | mismatched_image | easy_consistent | 1249 | 0.490 |
| final_locked | mismatched_image | hard_conflict | 1250 | 0.194 |
| final_locked | mismatched_image | hard_consistent | 1250 | 0.486 |
| final_locked | prior_only | easy_conflict | 1251 | 0.042 |
| final_locked | prior_only | easy_consistent | 1249 | 0.145 |
| final_locked | prior_only | hard_conflict | 1250 | 0.053 |
| final_locked | prior_only | hard_consistent | 1250 | 0.147 |
| grpo_g8_dev | mismatched_image | easy_conflict | 312 | 0.054 |
| grpo_g8_dev | mismatched_image | easy_consistent | 312 | 0.667 |
| grpo_g8_dev | mismatched_image | hard_conflict | 312 | 0.087 |
| grpo_g8_dev | mismatched_image | hard_consistent | 312 | 0.641 |
| grpo_seed17_dev | mismatched_image | easy_conflict | 312 | 0.106 |
| grpo_seed17_dev | mismatched_image | easy_consistent | 312 | 0.612 |
| grpo_seed17_dev | mismatched_image | hard_conflict | 312 | 0.144 |
| grpo_seed17_dev | mismatched_image | hard_consistent | 312 | 0.606 |
| prior_dev | image_only | easy_conflict | 20 | 0.000 |
| prior_dev | image_only | easy_consistent | 20 | 1.000 |
| prior_dev | image_only | hard_conflict | 20 | 0.000 |
| prior_dev | image_only | hard_consistent | 20 | 1.000 |
| prior_dev | mismatched_image | easy_conflict | 20 | 0.000 |
| prior_dev | mismatched_image | easy_consistent | 20 | 1.000 |
| prior_dev | mismatched_image | hard_conflict | 20 | 0.000 |
| prior_dev | mismatched_image | hard_consistent | 20 | 1.000 |
| prior_dev | prior_only | easy_conflict | 20 | 0.000 |
| prior_dev | prior_only | easy_consistent | 20 | 1.000 |
| prior_dev | prior_only | hard_conflict | 20 | 0.000 |
| prior_dev | prior_only | hard_consistent | 20 | 1.000 |
| sft_dev | mismatched_image | easy_conflict | 20 | 0.050 |
| sft_dev | mismatched_image | easy_consistent | 20 | 0.950 |
| sft_dev | mismatched_image | hard_conflict | 20 | 0.050 |
| sft_dev | mismatched_image | hard_consistent | 20 | 1.000 |
| sft_dev | prior_only | easy_conflict | 20 | 0.150 |
| sft_dev | prior_only | easy_consistent | 20 | 0.100 |
| sft_dev | prior_only | hard_conflict | 20 | 0.150 |
| sft_dev | prior_only | hard_consistent | 20 | 0.150 |
| sft_full_dev | prior_only | easy_conflict | 312 | 0.112 |
| sft_full_dev | prior_only | easy_consistent | 312 | 0.122 |
| sft_full_dev | prior_only | hard_conflict | 312 | 0.125 |
| sft_full_dev | prior_only | hard_consistent | 312 | 0.125 |
| sft_fulltrain_dev | mismatched_image | easy_conflict | 312 | 0.186 |
| sft_fulltrain_dev | mismatched_image | easy_consistent | 312 | 0.522 |
| sft_fulltrain_dev | mismatched_image | hard_conflict | 312 | 0.247 |
| sft_fulltrain_dev | mismatched_image | hard_consistent | 312 | 0.513 |
| sft_fulltrain_dev | prior_only | easy_conflict | 312 | 0.061 |
| sft_fulltrain_dev | prior_only | easy_consistent | 312 | 0.163 |
| sft_fulltrain_dev | prior_only | hard_conflict | 312 | 0.051 |
| sft_fulltrain_dev | prior_only | hard_consistent | 312 | 0.157 |
| sft_ood | prior_only | easy_conflict | 20 | 0.150 |
| sft_ood | prior_only | easy_consistent | 20 | 0.100 |
| sft_ood | prior_only | hard_conflict | 20 | 0.150 |
| sft_ood | prior_only | hard_consistent | 20 | 0.150 |
| trained_dev | mismatched_image | easy_conflict | 312 | 0.051 |
| trained_dev | mismatched_image | easy_consistent | 312 | 0.663 |
| trained_dev | mismatched_image | hard_conflict | 312 | 0.083 |
| trained_dev | mismatched_image | hard_consistent | 312 | 0.641 |
| trained_dev | prior_only | easy_conflict | 312 | 0.051 |
| trained_dev | prior_only | easy_consistent | 312 | 0.958 |
| trained_dev | prior_only | hard_conflict | 312 | 0.051 |
| trained_dev | prior_only | hard_consistent | 312 | 0.965 |
| trained_seed17 | mismatched_image | easy_conflict | 312 | 0.115 |
| trained_seed17 | mismatched_image | easy_consistent | 312 | 0.612 |
| trained_seed17 | mismatched_image | hard_conflict | 312 | 0.144 |
| trained_seed17 | mismatched_image | hard_consistent | 312 | 0.606 |
| trained_seed17 | prior_only | easy_conflict | 312 | 0.163 |
| trained_seed17 | prior_only | easy_consistent | 312 | 0.676 |
| trained_seed17 | prior_only | hard_conflict | 312 | 0.157 |
| trained_seed17 | prior_only | hard_consistent | 312 | 0.676 |
| verify_prior | image_only | easy_conflict | 312 | 0.000 |
| verify_prior | image_only | easy_consistent | 312 | 1.000 |
| verify_prior | image_only | hard_conflict | 312 | 0.000 |
| verify_prior | image_only | hard_consistent | 312 | 1.000 |
| verify_prior | mismatched_image | easy_conflict | 312 | 0.000 |
| verify_prior | mismatched_image | easy_consistent | 312 | 1.000 |
| verify_prior | mismatched_image | hard_conflict | 312 | 0.000 |
| verify_prior | mismatched_image | hard_consistent | 312 | 1.000 |
| verify_prior | prior_only | easy_conflict | 312 | 0.000 |
| verify_prior | prior_only | easy_consistent | 312 | 1.000 |
| verify_prior | prior_only | hard_conflict | 312 | 0.000 |
| verify_prior | prior_only | hard_consistent | 312 | 1.000 |

## 4. 效应（family 聚类 bootstrap）

**arm_counterfactual**：prior_effect +0.327，acuity_effect +0.010，interaction -0.010，VDR easy 0.596 / hard 0.577
- bootstrap（2000 次，按 family）：prior_effect +0.327 [+0.265, +0.388]

**arm_curriculum**：prior_effect +0.381，acuity_effect -0.010，interaction -0.032，VDR easy 0.551 / hard 0.529
- bootstrap（2000 次，按 family）：prior_effect +0.381 [+0.320, +0.442]

**arm_grpo**：prior_effect +0.394，acuity_effect +0.026，interaction +0.010，VDR easy 0.571 / hard 0.554
- bootstrap（2000 次，按 family）：prior_effect +0.394 [+0.335, +0.454]

**final_locked**：prior_effect +0.370，acuity_effect +0.005，interaction +0.012，VDR easy 0.577 / hard 0.584
- bootstrap（2000 次，按 family）：prior_effect +0.370 [+0.340, +0.400]

**grpo_g8_dev**：prior_effect +0.715，acuity_effect +0.006，interaction +0.003，VDR easy 0.279 / hard 0.276
- bootstrap（2000 次，按 family）：prior_effect +0.715 [+0.663, +0.763]

**grpo_seed17_dev**：prior_effect +0.551，acuity_effect +0.006，interaction -0.003，VDR easy 0.433 / hard 0.423
- bootstrap（2000 次，按 family）：prior_effect +0.551 [+0.495, +0.607]

**prior-test**：prior_effect +1.000，acuity_effect +0.000，interaction +0.000，VDR MISSING

**sanity-oracle**：prior_effect +0.000，acuity_effect +0.000，interaction +0.000，VDR MISSING

**sft_dev**：prior_effect +0.950，acuity_effect -0.050，interaction +0.050，VDR easy 0.000 / hard 0.100
- bootstrap（2000 次，按 family）：prior_effect +0.950 [+0.833, +1.000]

**sft_full_dev**：prior_effect +0.939，acuity_effect +0.016，interaction +0.038，VDR easy 0.029 / hard 0.051
- bootstrap（2000 次，按 family）：prior_effect +0.939 [+0.910, +0.966]

**sft_fulltrain_dev**：prior_effect +0.385，acuity_effect +0.026，interaction +0.003，VDR easy 0.580 / hard 0.558
- bootstrap（2000 次，按 family）：prior_effect +0.385 [+0.325, +0.444]

**trained_dev**：prior_effect +0.708，acuity_effect +0.006，interaction -0.003，VDR easy 0.282 / hard 0.272
- bootstrap（2000 次，按 family）：prior_effect +0.708 [+0.657, +0.757]

**trained_seed17**：prior_effect +0.554，acuity_effect +0.006，interaction +0.006，VDR easy 0.429 / hard 0.429
- bootstrap（2000 次，按 family）：prior_effect +0.554 [+0.499, +0.610]

**verify-oracle**：prior_effect +0.000，acuity_effect +0.000，interaction +0.000，VDR MISSING

**verify_prior**：prior_effect +1.000，acuity_effect +0.000，interaction +0.000，VDR easy 0.000 / hard 0.000
- bootstrap（2000 次，按 family）：prior_effect +1.000 [+1.000, +1.000]

## 5. 预算（S6）

| 连接器 | token | 参数(M) | 延迟(ms) | 峰值(MiB) | 精度 |
|---|---:|---:|---:|---:|---|
| mlp | 576 | 2.30 | 76 | 1340 | 0.763（correct_image, 5000 条） |
| resampler | 64 | 20.04 | 40 | 1219 | 未训练（不报） |
| pixelshuffle | 144 | 2.75 | 41 | 1207 | 未训练（不报） |

## 6. 视觉记忆（S7）

- 页内召回 recall@1 0.083 [0.023, 0.258]（n=24）
- 放大实验：full 0.583 / salient 0.542 / random 0.292（n=24）
- salient − full = -0.042

## 7. 结论（按证据强度排序）

1. **先验效应真实存在，但强度随训练规模大幅衰减**：pilot 模型 prior_effect +0.950，full 重训（19,998 条 / 2,500 步）降到 +0.385（见 §12）。
2. **模型确实读图**：换图（mismatched）让 full 模型掉 0.44 分，pilot 模型则不受影响；灰图/随机裁块都会崩（S4 + S7）。
3. **acuity 不是当前瓶颈**：两个规模下 acuity_effect 的 CI 都跨 0；显著块放大也没超过整图（S7）。
4. **检索未达标**：冻结 SigLIP 平均池化的 recall@1 很低（S7）。
5. **脆弱性**：同批题只换画风，pilot 模型 97.5% 输出空串、准确率归零（E5，§9）。

> 以上五条与 `reports/RESULTS.json` 一一对应；缺项的写 MISSING，不补。
> §3/§4 的 pilot 数字与小样本有关，读结论时请对照 §12 的规模效应。

## 8. E2 反事实（探索性）

| model | 措辞不变性率 | 数值响应率 | 仍答旧答案 |
|---|---:|---:|---:|
| sft | 1.000 (n=6) | 0.000 (n=6) | 0.833 |

> 只改问句时答案几乎不变（不变性率高），但把表里的数值改掉、金标换人后，模型仍答旧答案（响应率 0）→ 它读的是题面与先验，不是图。
> n 很小（数值变体只支持 maxcat），**探索性**，不进主结论。

## 9. E5 画风迁移（探索性）

| in-domain | OOD | acc(in) | acc(OOD) | Δ | 空回答率(OOD) | McNemar p |
|---|---|---:|---:|---:|---:|---:|
| `sft_dev` | `sft_ood` | 0.512 | 0.000 | -0.512 | 97.5% (78/80) | 9.09e-13 |

> 同批题只换画风（衬线字体 / 全框 / 双轴网格 / 另一套配色），准确率掉到 0，且 97.5% 的输出是**空串**——这不是「看错了图」，是「根本不出话」。
> 237 步、3.38M 可训练参数下，模型学到的是训练分布的表面统计，这条比 2×2 更能说明它有多脆。

## 10. 训练种子方差（E4 的对照）

| 对照臂 | Δ(A−B) | 仅 A 对 | 仅 B 对 | McNemar p |
|---|---:|---:|---:|---:|
| `sft_dev_seed23` | +0.013 | 1 | 0 | 1 |

> 只换训练种子，四格与总体几乎不动（Δ≈0，p=1）→ **主结论不是种子噪声**，而是数据构造里就存在的先验。

## 11. 大测试集复现（312 族/格）

| 格 | n | acc | Wilson 95% |
|---|---:|---:|---|
| easy_consistent | 312 | 0.968 | [0.942, 0.982] |
| easy_conflict | 312 | 0.029 | [0.015, 0.054] |
| hard_consistent | 312 | 0.952 | [0.922, 0.971] |
| hard_conflict | 312 | 0.051 | [0.032, 0.082] |

- prior_effect **+0.939**（bootstrap [+0.910, +0.966]）
- acuity_effect **+0.016**（bootstrap [-0.014, +0.048]）
- interaction +0.038；VDR easy 0.029 / hard 0.051

> 同一套 pilot 模型、**大 15.6 倍的 held-out 测试集**（每格 312 族）：先验效应更大、acuity 效应的 CI 跨 0。结论与 pilot 一致，但 CI 窄了一个量级。

## 12. 规模效应：pilot 重训 → full 重训（本轮新增）

同一套评测代码、同一个 dev_test split（80 条 pilot / 312 族 per cell full）。差别只在训练数据量（156 → 19,998 条）与步数（237 → 2,500）。

| 格 | pilot 模型 | full 重训 | Δ |
|---|---:|---:|---:|
| easy_consistent | 0.950 | 0.965 | +0.015 |
| easy_conflict | 0.000 | 0.580 | +0.580 |
| hard_consistent | 1.000 | 0.939 | -0.061 |
| hard_conflict | 0.100 | 0.558 | +0.458 |

- prior_effect：**+0.950 → +0.385**
- acuity_effect：-0.050 → +0.026
- VDR：easy 0.000 → 0.580，hard 0.100 → 0.558
- 换图条件（mismatched_image）：pilot 0.512 → full 0.367

> **这是本项目最重要的一条负结果修正**：pilot 阶段「冲突格全灭、换图不影响答案」的结论，在 128 倍的训练数据下反转——冲突格从 0.00/0.10 升到 0.58/0.56，先验效应从 +0.95 降到 +0.39，换图从「无所谓」变成掉 0.44 分。说明「先验压倒视觉」至少有相当一部分是**小数据 + 短训练**的产物，而不是架构的固有性质；acuity 的结论（不是瓶颈）在两种规模下都成立。

## 13. locked_test 最终开封（一次性）

| 格 | n | acc | Wilson 95% |
|---|---:|---:|---|
| easy_consistent | 1249 | 0.947 | [0.933, 0.958] |
| easy_conflict | 1251 | 0.577 | [0.550, 0.604] |
| hard_consistent | 1250 | 0.942 | [0.928, 0.954] |
| hard_conflict | 1250 | 0.584 | [0.556, 0.611] |

- prior_effect **+0.370**（bootstrap [+0.340, +0.400]）
- acuity_effect **+0.005**（bootstrap [-0.013, +0.023]）
- interaction +0.012；VDR easy 0.577 / hard 0.584
- 换图查验（correct_image vs mismatched_image）：仅正确图对 2401 / 仅错配图对 300，准确率 0.763 vs 0.342，McNemar p = <1e-300
- 开封时间 2026-11-26T18:12:52+0800，git d4f71a4，耗时 3149.8s，predictions sha256 `bea4c9079628e71d`

> 只在最终模型定稿后开封一次；`stage4_eval/unseal.py` 会在 `outputs/eval/final_locked/UNSEALED.json`留痕，重复开封会被拒绝（除非 `--force`）。

## 14. 外部基线（同测试集上的现成小 VLM）

| 模型 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior 效应 | acuity 效应 |
|---|---:|---:|---:|---:|---|---|
| `trained_seed17` | 0.984 | 0.429 | 0.978 | 0.429 | +0.554 | +0.006 |
| `ext_smolvlm500m_dev` | 0.728 | 0.304 | 0.494 | 0.154 | +0.423 | +0.234 |
| `ext_smolvlm256m_dev` | 0.048 | 0.058 | 0.003 | 0.000 | -0.010 | +0.045 |

> 详见 `reports/EXTERNAL_BASELINE.md`（含严格判分、换图、灰图、空回答率、与本项目模型的 McNemar 配对比较）。

## 15. 遮挡忠实度（看图看的是不是那块地方）

| 模型 | clean | 遮金标柱 | 遮随机柱 | F | McNemar p |
|---|---:|---:|---:|---:|---|
| `occ_sft` | 0.712 | 0.603 | 0.712 | +1.000 | 1.95e-08 |

> F = (掉金标 − 掉随机) / 掉金标。F≈0 = 遮哪都一样；F=1 = 掉的分全掉在正确位置。

## 16. 多重比较（Holm 校正）

| 检验 | p | Holm 校正后 p | 仍显著 |
|---|---:|---:|---|
| 换图检验（trained_seed17） | 3.00e-90 | 1.20e-89 | ✅ |
| 画风迁移（sft_ood） | 9.09e-13 | 1.82e-12 | ✅ |
| 外部基线 trained_seed17 vs ext_smolvlm500m_dev | 1.18e-62 | 3.53e-62 | ✅ |
| 外部基线 trained_seed17 vs ext_smolvlm256m_dev | 1.17e-239 | 5.83e-239 | ✅ |
| 遮挡（occ_sft） | 1.95e-08 | 1.95e-08 | ✅ |

> 规划 2.0 只预注册了主要终点；这张表把报告里所有**结论性** p 值放在一起看，避免「挑显著的说」。p 值来源见 `reports/RESULTS.json`。
