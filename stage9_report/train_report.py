"""把流水线记录 + 训练日志汇总成训练报告用的 markdown 表格。

    python -m stage9_report.train_report --tag run2

输出 `reports/TRAINING_NOTES.md`（表格）+ 更新 `reports/train_logs.json`。
写作时把表格贴进 `TRAINING_REPORT.md` 的 §3/§4，而不是手抄数字。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from picovlm.config import OUTPUTS, REPORTS
from picovlm.io_utils import write_json


def read_json(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def fmt_s(sec: float | None) -> str:
    if sec is None:
        return "—"
    sec = float(sec)
    if sec < 90:
        return f"{sec:.1f}s"
    if sec < 5400:
        return f"{sec / 60:.1f}min"
    return f"{sec / 3600:.2f}h"


def pipeline_table(rows: list[dict]) -> str:
    if not rows:
        return "_(没有 pipeline.jsonl)_"
    lines = ["| # | 步骤 | 退出码 | 耗时 | 日志 |", "|---:|---|---:|---:|---|"]
    total = 0.0
    for i, r in enumerate(rows, 1):
        total += float(r.get("elapsed_s") or 0)
        ok = "0 ✅" if r.get("returncode") == 0 else f"{r.get('returncode')} ❌"
        lines.append(f"| {i} | `{r.get('stage')}` | {ok} | "
                     f"{fmt_s(r.get('elapsed_s'))} | {Path(r.get('log', '')).name} |")
    lines.append(f"| | **合计** | | **{fmt_s(total)}** | |")
    return "\n".join(lines)


def train_table(runs: list[dict]) -> str:
    if not runs:
        return "_(没有 train_logs.json)_"
    lines = ["| 阶段 | 步数 | 墙钟 | loss 首→末(尾20均) | grad_norm 中位 | s/step | 峰值显存 | 尖峰 |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in runs:
        if not r.get("n_points"):
            continue
        lines.append(
            f"| {r.get('kind')} | {r.get('steps')} | {fmt_s(r.get('wall_s'))} | "
            f"{r.get('loss_first')} → {r.get('loss_tail_mean')} (min {r.get('loss_min')}) | "
            f"{r.get('grad_norm_median')} | {r.get('s_per_step_median')} | "
            f"{r.get('peak_mib_max')} MiB | {len(r.get('spikes') or [])} |")
    return "\n".join(lines)


def spike_lines(runs: list[dict]) -> str:
    out = []
    for r in runs:
        for s in (r.get("spikes") or [])[:4]:
            out.append(f"- `{r.get('kind')}` step {s.get('step')}：loss {s.get('loss')}"
                       f"（中位 {r.get('loss_median')}，lr {s.get('lr')}）")
    return "\n".join(out) if out else "- 没有检测到 >3× 中位数的 loss 尖峰。"


def eval_summary() -> str:
    """把最近的 grid.json 摊平成四格表（有哪个用哪个）。"""
    rows = []
    for run in ["trained_dev", "sft_fulltrain_dev", "final_locked"]:
        g = read_json(OUTPUTS / "eval" / run / "grid.json")
        if not g:
            continue
        cells = g.get("cells") or {}
        get = lambda k: (cells.get(k) or {}).get("acc")
        rows.append(
            f"| {run} | {_p(get('easy_consistent'))} | {_p(get('easy_conflict'))} | "
            f"{_p(get('hard_consistent'))} | {_p(get('hard_conflict'))} | "
            f"{_signed(g.get('prior_effect'))} | {_signed(g.get('acuity_effect'))} |")
    if not rows:
        return "_(还没有 grid.json)_"
    head = ("| run | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior 效应 | acuity 效应 |\n"
            "|---|---:|---:|---:|---:|---:|---:|")
    return head + "\n" + "\n".join(rows)


def _p(x) -> str:
    return "—" if x is None else f"{float(x):.3f}"


def _signed(x) -> str:
    return "—" if x is None else f"{float(x):+.3f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stage9_report.train_report")
    ap.add_argument("--tag", default="run2")
    args = ap.parse_args(argv)
    pipe = read_jsonl(OUTPUTS / "train" / f"pipeline_{args.tag}" / "pipeline.jsonl")
    logs = read_json(REPORTS / "train_logs.json") or {"runs": []}
    md = [
        "# 训练过程记录", "",
        "由 `python -m stage9_report.train_report --tag run2` 生成，数据源："
        "`outputs/train/pipeline_run2/pipeline.jsonl` + `reports/train_logs.json`。", "",
        "## 流水线", "", pipeline_table(pipe), "",
        "## 两阶段训练", "", train_table(logs.get("runs", [])), "",
        "## loss 尖峰", "", spike_lines(logs.get("runs", [])), "",
        "## dev_test 四格（各轮对比）", "", eval_summary(), "",
    ]
    out = REPORTS / "TRAINING_NOTES.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"saved {out}")
    # 同时把 pipeline 也收进 train_logs.json，方便 RESULTS 侧引用
    logs["pipeline"] = pipe
    write_json(REPORTS / "train_logs.json", logs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
