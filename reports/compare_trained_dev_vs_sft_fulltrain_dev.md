### `trained_dev` vs `sft_fulltrain_dev`

| 格 | A | B | Δ(A−B) | n |
|---|---:|---:|---:|---:|
| easy_consistent | 0.990 | 0.965 | +0.026 | 312 |
| easy_conflict | 0.282 | 0.580 | -0.298 | 312 |
| hard_consistent | 0.984 | 0.939 | +0.045 | 312 |
| hard_conflict | 0.272 | 0.558 | -0.285 | 312 |

- McNemar：n=1248，仅 A 对 63，仅 B 对 223，delta=-0.128，p=3.922e-22
