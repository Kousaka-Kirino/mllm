"""把外部基线的 run 与其对照（本项目 run）汇成一张表 + 一份报告。

产出的表与主实验同构：四格准确率、prior/acuity 效应、换图检验、灰图基线、
空回答率、延迟。数字全部从 `outputs/eval/<run>/predictions.jsonl` 现算，
报告里不手抄任何数。

用法::

    python -m stage4_eval.external_report \
        --runs ext_smolvlm500m_dev ext_smolvlm256m_dev \
        --vs trained_seed17 --out reports/EXTERNAL_BASELINE.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from picovlm.config import REPORTS
from stage3_train.dataset import load_samples
from stage4_eval.analyse import (
    CELLS, bootstrap_effect, cell_accuracy, effects, load_run, mcnemar_conditions, mcnemar_vs,
)

LABEL = {"easy_consistent": "易·一致", "easy_conflict": "易·冲突",
         "hard_consistent": "难·一致", "hard_conflict": "难·冲突"}
CONDS = ("correct_image", "mismatched_image", "prior_only")


def _as_strict(preds: list[dict]) -> list[dict]:
    """同一批评测的严格口径：把 relaxed 换成 strict，复用 cell_accuracy。"""
    return [{**p, "correct_relaxed": p["correct_strict"]} for p in preds]


def _empty_rate(preds: list[dict], cond: str) -> tuple[int, int]:
    rows = [p for p in preds if p["condition"] == cond]
    return sum(1 for p in rows if not (p.get("norm") or "").strip()), len(rows)


def _latency(preds: list[dict]) -> float | None:
    vals = [p["latency_ms"] for p in preds if p.get("latency_ms") is not None]
    return sum(vals) / len(vals) if vals else None


def summarize(run_id: str, samples: dict) -> dict:
    preds = load_run(run_id)
    cells = cell_accuracy(preds, samples)
    cells_strict = cell_accuracy(_as_strict(preds), samples)
    boot = bootstrap_effect(preds, samples, n_boot=2000)
    return {
        "run_id": run_id,
        "model_id": preds[0]["model_id"] if preds else "unknown",
        "n": sum(v["n"] for v in cells.values()),
        "cells": cells,
        "cells_strict": cells_strict,
        "effects": effects(cells),
        "bootstrap": boot,
        "mismatch": mcnemar_conditions(preds, "correct_image", "mismatched_image"),
        "prior_only": {c: cell_accuracy(preds, samples, condition="prior_only")[c] for c in CELLS},
        "empty": {c: _empty_rate(preds, c) for c in CONDS},
        "latency_ms": _latency(preds),
        "preds": preds,
    }


def _cell_row(s: dict, cell: str) -> str:
    a, b = s["cells"][cell], s["cells_strict"][cell]
    lo, hi = a["ci"]
    return (f"| {LABEL[cell]} | {a['n']} | **{a['acc']:.3f}** [{lo:.2f}, {hi:.2f}] "
            f"| {b['acc']:.3f} |")


def to_markdown(items: list[dict], vs: str | None = None, want: list[str] | None = None) -> str:
    md = ["# 外部基线：同测试集上的现成小 VLM", "",
          "同一份 `dev_test`（1,248 条、每格 312 族）、同一句问题、同一套判分"
          "（`picovlm.answers.is_correct`），图像交给各模型**自己的** processor。", ""]

    md += ["## 1. 四格准确率（`correct_image`）", "",
           "| 模型 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior 效应 [95% CI] | acuity 效应 |",
           "|---|---|---|---|---|---|---|"]
    for s in items:
        e, b = s["effects"], s["bootstrap"] or {}
        pe = b.get("prior_effect") or {}
        md.append(
            f"| `{s['run_id']}` | {s['cells']['easy_consistent']['acc']:.3f} "
            f"| {s['cells']['easy_conflict']['acc']:.3f} "
            f"| {s['cells']['hard_consistent']['acc']:.3f} "
            f"| {s['cells']['hard_conflict']['acc']:.3f} "
            f"| {e['prior_effect']:+.3f} [{pe.get('lo', 0):+.3f},{pe.get('hi', 0):+.3f}] "
            f"| {e['acuity_effect']:+.3f} |")
    md.append("")
    md.append("严格判分（逐字相等）下的同一批数字，放在这里是为了说明"
              "「宽松判分对爱啰嗦的模型更宽容」这件事有多大：")
    md.append("")
    md.append("| 模型 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 |")
    md.append("|---|---|---|---|---|")
    for s in items:
        c = s["cells_strict"]
        md.append(f"| `{s['run_id']}` | {c['easy_consistent']['acc']:.3f} "
                  f"| {c['easy_conflict']['acc']:.3f} | {c['hard_consistent']['acc']:.3f} "
                  f"| {c['hard_conflict']['acc']:.3f} |")
    md.append("")

    md += ["## 2. 逐格（含 Wilson CI）", ""]
    for s in items:
        md.append(f"### `{s['run_id']}` — {s['model_id']}（n={s['n']}）")
        md += ["", "| 格 | n | relaxed | 严格 |", "|---|---:|---|---|"]
        for c in CELLS:
            md.append(_cell_row(s, c))
        md.append("")

    md += ["## 3. 换图 / 灰图 / 空回答 / 延迟", "",
           "| 模型 | 换图（正确 vs 错配） | McNemar p | 灰图三格均值 | 空回答率 | 延迟 ms/次 |",
           "|---|---|---|---|---|---|"]
    for s in items:
        m = s["mismatch"]
        gray = sum(v["acc"] for v in s["prior_only"].values()) / len(CELLS)
        empt = sum(k for k, _ in s["empty"].values()) / max(sum(n for _, n in s["empty"].values()), 1)
        lat = s["latency_ms"]
        md.append(f"| `{s['run_id']}` | {m['acc_a']:.3f} → {m['acc_b']:.3f} "
                  f"| {m['p_value']:.2e} | {gray:.3f} | {empt:.1%} "
                  f"| {lat:.0f} |" if lat else
                  f"| `{s['run_id']}` | {m['acc_a']:.3f} → {m['acc_b']:.3f} "
                  f"| {m['p_value']:.2e} | {gray:.3f} | {empt:.1%} | — |")
    md.append("")
    md.append("> 空回答率按「输出 normalize 后为空」算。主实验里这个数在 E5 画风迁移上是 97.5%，"
              "所以它是有诊断力的指标，不是凑数的。")
    md += [""]

    if vs:
        base = next((s for s in items if s["run_id"] == vs), None)
        md += ["## 4. 与本项目模型的配对比较（McNemar，同实例）", ""]
        if base:
            md.append(f"参照：`{vs}`。正 delta 表示参照更好。")
            md.append("")
            md.append("| 对比 | n | 参照独有 | 基线独有 | Δ | p |")
            md.append("|---|---:|---:|---:|---:|---|")
            for s in items:
                if s["run_id"] == vs:
                    continue
                r = mcnemar_vs(base["preds"], s["preds"])
                md.append(f"| `{vs}` vs `{s['run_id']}` | {r['n']} | {r['a_only']} "
                          f"| {r['b_only']} | {r['delta']:+.3f} | {r['p_value']:.2e} |")
            md.append("")
        else:
            md.append(f"（`{vs}` 不在本次 runs 里，跳过对比）")
            md.append("")

    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="外部基线汇总报告")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--vs", default=None, help="作为参照的本项目 run-id（做配对比较）")
    ap.add_argument("--suite", default="dev_test")
    ap.add_argument("--out", default=str(REPORTS / "EXTERNAL_BASELINE.md"))
    args = ap.parse_args(argv)

    samples = {s.id: s for s in load_samples(args.suite)}
    if not samples:
        raise SystemExit(f"[external_report] {args.suite} 是空的——检查 PICOVLM_DATA")
    # 参照 run 也要进来（只用于配对比较，表格里会出现两遍），把它排在最前
    runs = list(args.runs)
    if args.vs and args.vs not in runs:
        runs = [args.vs] + runs
    items = [summarize(r, samples) for r in runs]
    md = to_markdown(items, vs=args.vs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"-> {out}")

    # 配对比较也落成机器可读的，S9 的 Holm 表要读它
    comparisons = []
    if args.vs:
        base = next((s for s in items if s["run_id"] == args.vs), None)
        if base:
            for s in items:
                if s["run_id"] == args.vs:
                    continue
                r = mcnemar_vs(base["preds"], s["preds"])
                r.update({"a": args.vs, "b": s["run_id"]})
                comparisons.append(r)

    import json

    (out.parent / "EXTERNAL_BASELINE.json").write_text(json.dumps({
        "items": [{k: v for k, v in s.items() if k != "preds"} for s in items],
        "comparisons": comparisons,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
