"""把整条训练流程串起来跑，并把每一步的结果记进 manifest。

    python -m tools.run_full_training --tag run1

为什么要有这个脚本：一次训练跨 5–8 小时、分成 5 个进程，如果只靠手工敲命令，
事后写报告时就说不清"哪一步用的什么参数、跑崩过没有、实际花了多久"。
这里每一步都记：argv、开始/结束时间、退出码、产物路径。

日志：`outputs/train/pipeline_<tag>/pipeline.jsonl`（追加，可中断重跑）
      `outputs/train/pipeline_<tag>/manifest.json`（最后一次的汇总）
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from picovlm.config import OUTPUTS, ROOT
from picovlm.io_utils import ensure_dir, utc_stamp, write_json


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def stage(name: str, argv: list[str], log_dir: Path, *, env_extra: dict | None = None,
          timeout: int | None = None) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    if env_extra:
        env.update(env_extra)
    out_path = log_dir / f"{name}.log"
    t0 = time.time()
    print(f"\n=== [{name}] {' '.join(argv)}", flush=True)
    with out_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run([sys.executable, *argv], cwd=str(ROOT),
                              stdout=fh, stderr=subprocess.STDOUT, env=env,
                              timeout=timeout)
    rec = {"stage": name, "argv": argv, "returncode": proc.returncode,
           "started": round(t0, 1), "elapsed_s": round(time.time() - t0, 1),
           "log": str(out_path.relative_to(ROOT)),
           "finished_at": utc_stamp()}
    print(f"    -> exit {proc.returncode}  {rec['elapsed_s']}s  log {rec['log']}",
          flush=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.run_full_training")
    ap.add_argument("--tag", default=utc_stamp())
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "full"),
                    help="full 规模数据目录")
    ap.add_argument("--grpo-steps", type=int, default=200)
    ap.add_argument("--grpo-group", type=int, default=8)
    ap.add_argument("--skip", default="", help="逗号分隔要跳过的步骤名")
    ap.add_argument("--seed", type=int, default=17, help="训练随机种子（对齐与 SFT 共用）")
    args = ap.parse_args(argv)

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    log_dir = ensure_dir(OUTPUTS / "train" / f"pipeline_{args.tag}")
    pipe = log_dir / "pipeline.jsonl"
    env_data = {"PICOVLM_DATA": args.data_dir}
    records: list[dict] = []

    def run(name: str, mod_args: list[str], **kw) -> None:
        if name in skip:
            print(f"\n=== [{name}] skipped (--skip)", flush=True)
            return
        rec = stage(name, mod_args, log_dir, env_extra=env_data, **kw)
        records.append(rec)
        with pipe.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if rec["returncode"] != 0:
            raise SystemExit(f"stage {name} failed with {rec['returncode']}, see {rec['log']}")

    manifest = {"tag": args.tag, "git_head": git_head(), "started_at": utc_stamp(),
                "data_dir": args.data_dir, "python": sys.version.split()[0],
                "argv": sys.argv[1:]}

    run("s0_check", ["-m", "stage0_env.check", "--no-net"])
    run("s1_validate", ["-m", "stage1_data.validate", "--profile", "full",
                        "--data-dir", args.data_dir])
    run("s2_smoke", ["-m", "stage2_model.smoke", "--load", "--repeats", "1"])
    # 注意：全部写到 run2 目录，不覆盖已有的 align_full / sft_full——
    # 那些是已发表数字（locked_test、RQ2）的依据，重训只用来验证可复现性与记录过程。
    run("s3_align", ["-m", "stage3_train.align", "--config", "align_full.yaml",
                     "--seed", str(args.seed), "--out", f"outputs/ckpt/align_{args.tag}"])
    run("s3_sft", ["-m", "stage3_train.sft", "--config", "sft_full.yaml",
                   "--seed", str(args.seed),
                   "--init-connector", f"outputs/ckpt/align_{args.tag}/connector.pt",
                   "--out", f"outputs/ckpt/sft_{args.tag}"])
    run("s4_eval_dev", ["-m", "stage4_eval.run", "--model", "sft", "--suite", "dev_test",
                        "--conditions", "correct_image,mismatched_image,prior_only",
                        "--connector", f"outputs/ckpt/sft_{args.tag}/connector.pt",
                        "--adapter", f"outputs/ckpt/sft_{args.tag}/lora",
                        "--run-id", f"trained_{args.tag}"])
    run("s4_report_dev", ["-m", "stage4_eval.report", "--run-id", f"trained_{args.tag}"])
    run("s5_grpo", ["-m", "stage5_intervene.train", "--method", "grpo",
                    "--steps", str(args.grpo_steps), "--limit", "400",
                    "--group-size", str(args.grpo_group), "--conflict-weight", "2.0",
                    "--init", f"sft_{args.tag}", "--config", "sft_full.yaml",
                    "--out", f"outputs/ckpt/grpo_{args.tag}"])
    run("s5_eval_grpo", ["-m", "stage4_eval.run", "--model", "sft", "--suite", "dev_test",
                         "--conditions", "correct_image,mismatched_image",
                         "--connector", f"outputs/ckpt/grpo_{args.tag}/connector.pt",
                         "--adapter", f"outputs/ckpt/grpo_{args.tag}/lora",
                         "--run-id", f"grpo_{args.tag}_dev"])
    run("s5_report_grpo", ["-m", "stage4_eval.report", "--run-id", f"grpo_{args.tag}_dev"])
    run("s9_collect", ["-m", "stage9_report.collect"])
    run("s9_figures", ["-m", "stage9_report.figures"])

    manifest["records"] = records
    manifest["finished_at"] = utc_stamp()
    manifest["total_elapsed_s"] = round(sum(r["elapsed_s"] for r in records), 1)
    write_json(log_dir / "manifest.json", manifest)
    print(f"\nmanifest -> {log_dir / 'manifest.json'}  "
          f"total {manifest['total_elapsed_s']/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
