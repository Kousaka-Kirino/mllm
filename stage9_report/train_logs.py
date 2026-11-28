"""从 `outputs/train/*/log.jsonl`（及 GRPO 的 `grpo_log.jsonl`）提取训练过程指标。

    python -m stage9_report.train_logs                 # 自动挑最长的一次 align / sft / grpo
    python -m stage9_report.train_logs --pick sft --run sft_20261128T162752Z

为什么单独有这个模块：`RESULTS.json` 只收**评测**数字，训练过程（loss 轨迹、尖峰、
吞吐、显存、GRPO 里多少组没产生梯度）以前散在几个 log 里，写报告时靠肉眼翻。
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from picovlm.config import OUTPUTS, REPORTS
from picovlm.io_utils import ensure_dir, write_json

LOG_NAMES = ("log.jsonl", "grpo_log.jsonl")
CKPT = {"align": "align_run2", "sft": "sft_run2", "grpo": "grpo_g8"}


def load_log(p: Path) -> list[dict]:
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def run_log(d: Path) -> Path | None:
    for name in LOG_NAMES:
        p = d / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def find_runs(kind: str) -> list[Path]:
    base = OUTPUTS / "train"
    if not base.exists():
        return []
    return sorted([d for d in base.glob(f"{kind}_*") if run_log(d)],
                  key=lambda d: d.stat().st_mtime)


def pick_run(kind: str, want: str | None = None) -> Path | None:
    runs = find_runs(kind)
    if not runs:
        return None
    if want:
        return next((d for d in runs if d.name == want), None)
    # 目录名最新 ≠ 内容最全（dry-run 也建目录），按日志体积取最长的一次
    return max(runs, key=lambda d: run_log(d).stat().st_size)


def _ckpt_name(kind: str) -> str | None:
    """把训练目录映射到它写的检查点（报告里要能对上号）。"""
    name = CKPT.get(kind, kind)
    p = OUTPUTS / "ckpt" / name
    return name if p.exists() else None


def summarize(rows: list[dict], name: str, kind: str = "") -> dict:
    kept = [r for r in rows if not r.get("skipped")]
    skipped = [r for r in rows if r.get("skipped")]
    losses = [r["loss"] for r in kept if "loss" in r]
    out: dict = {
        "run": name,
        "kind": kind,
        "checkpoint": _ckpt_name(kind),
        "n_records": len(rows),
        "skipped_groups": len(skipped),
        "steps": rows[-1].get("step") if rows else None,
        "wall_s": next((r.get("elapsed_s") for r in reversed(rows)
                        if r.get("elapsed_s")), None),
    }
    if losses:
        # 跳过 warmup：对齐阶段前几十步 loss 从 12 掉到 0.6，那是正常下降不是尖峰
        warm = [r["loss"] for r in kept if (r.get("step") or 0) > 50]
        ref = warm or losses
        med = st.median(ref)
        spikes = [r for r in kept if (r.get("step") or 0) > 50
                  and r.get("loss", 0) > 3 * med and med > 0]
        tail = losses[-min(20, len(losses)):]
        sps = [r["s_per_step"] for r in kept if r.get("s_per_step")]
        peaks = [r["peak_mib"] for r in kept if r.get("peak_mib")]
        out.update({
            "n_points": len(kept),
            "loss_first": round(losses[0], 4),
            "loss_last": round(losses[-1], 4),
            "loss_tail_mean": round(sum(tail) / len(tail), 4),
            "loss_min": round(min(losses), 4),
            "loss_median": round(med, 4),
            "spikes": [{"step": r.get("step"), "loss": round(r["loss"], 3),
                        "lr": r.get("lr")} for r in spikes[:6]],
            "s_per_step_median": round(st.median(sps), 3) if sps else None,
            "peak_mib_max": max(peaks) if peaks else None,
            "lr_first": rows[0].get("lr"),
            "lr_last": rows[-1].get("lr"),
            "grad_norm_median": round(st.median(
                [r["grad_norm"] for r in kept if r.get("grad_norm")]), 3)
            if any(r.get("grad_norm") for r in kept) else None,
        })
    else:
        out["n_points"] = 0
    rewards = [r["reward_mean"] for r in rows if "reward_mean" in r]
    if rewards:
        out["reward_first"] = round(rewards[0], 4)
        out["reward_last"] = round(rewards[-1], 4)
        out["reward_mean"] = round(sum(rewards) / len(rewards), 4)
    return out


def plot(kind: str, rows: list[dict], out: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    kept = [r for r in rows if not r.get("skipped")]
    steps = [r.get("step") for r in kept if "step" in r]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    if any("loss" in r for r in kept):
        xs = [r["step"] for r in kept if "loss" in r]
        ys = [r["loss"] for r in kept if "loss" in r]
        axes[0].plot(xs, ys, lw=0.9)
        axes[0].set_title(f"{kind} loss（{len(xs)} 次有效更新）")
        axes[0].set_xlabel("step")
    else:
        axes[0].axis("off")
    if any("reward_mean" in r for r in rows):
        rx = [r["step"] for r in rows if "reward_mean" in r]
        ry = [r["reward_mean"] for r in rows if "reward_mean" in r]
        axes[1].plot(rx, ry, lw=0.9, color="tab:purple")
        axes[1].set_ylim(0, max(1.2, max(ry) * 1.1))
        axes[1].set_title("reward 均值（含被跳过的组）")
        axes[1].set_xlabel("step")
    elif steps:
        axes[1].plot([r["step"] for r in kept if r.get("lr")],
                     [r["lr"] for r in kept if r.get("lr")],
                     lw=0.9, color="tab:orange")
        axes[1].set_title("learning rate")
    peaks = [r.get("peak_mib") for r in kept]
    if any(peaks):
        axes[2].plot([r["step"] for r in kept if r.get("peak_mib")],
                     [p for p in peaks if p], lw=0.9, color="tab:green")
        axes[2].set_title("peak GPU MiB")
        axes[2].set_xlabel("step")
    else:
        axes[2].axis("off")
    fig.tight_layout()
    ensure_dir(out.parent)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return str(out.name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stage9_report.train_logs")
    ap.add_argument("--pick", nargs="*", default=None,
                    help="要分析的阶段前缀（默认 align sft grpo）")
    ap.add_argument("--run", default=None, help="指定运行目录名，如 sft_20261128T162752Z")
    args = ap.parse_args(argv)
    kinds = args.pick or ["align", "sft", "grpo"]
    prev = {"runs": []}
    old = REPORTS / "train_logs.json"
    if old.exists():
        try:
            prev = json.loads(old.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev = {"runs": []}
    merged = {r.get("kind"): r for r in prev.get("runs", []) if r.get("kind")}
    figures = set(prev.get("figures") or [])
    for kind in kinds:
        d = pick_run(kind, args.run)
        if d is None:
            print(f"[skip] {kind}: 没有日志")
            continue
        rows = load_log(run_log(d))
        s = summarize(rows, d.name, kind)
        merged[kind] = s
        fig = plot(kind, rows, REPORTS / "figs" / f"train_{kind}.png")
        if fig:
            figures.add(fig)
        extra = (f"skipped={s.get('skipped_groups')} reward {s.get('reward_first')}→"
                 f"{s.get('reward_last')}" if s.get("reward_first") is not None
                 else f"spikes={len(s.get('spikes') or [])}")
        print(f"{d.name}: steps={s.get('steps')} loss {s.get('loss_first')}→"
              f"{s.get('loss_tail_mean')} peak={s.get('peak_mib_max')}MiB "
              f"{s.get('s_per_step_median')}s/step {extra}")
    out = {"runs": [merged[k] for k in ("align", "sft", "grpo") if k in merged],
           "figures": sorted(figures)}
    write_json(old, out)
    print(f"saved {old}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
