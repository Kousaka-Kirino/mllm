"""外部基线推理：把现成小 VLM 拉到同一份 2×2 测试集上，产物与本项目 run 完全同构。

设计要点（对应 `reports/EXTERNAL_BASELINE_PLAN.md`）：

- **原生预处理**：图像直接交给各模型的 processor（只做 RGB 转换，不预先 resize 到 384），
  这样比较的是"模型能力"，不是"我们的预处理"；
- **同一套判分**：`correct_strict` / `correct_relaxed` 复用 `picovlm.answers.is_correct`，
  与主实验逐字一致；
- **同样本**：`sample_id` 与 `family_id` 原样写入，`stage4_eval.report` 与
  `stage5_intervene.compare_arms` 不需要任何改动就能吃。

用法::

    python -m stage4_eval.external --model smolvlm-500m --suite dev_test \
        --conditions correct_image,mismatched_image,prior_only \
        --run-id ext_smolvlm500m_dev
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from picovlm.answers import is_correct, normalize
from picovlm.config import DATA, OUTPUTS, ROOT
from picovlm.eval_utils import records
from picovlm.io_utils import ensure_dir, read_json, write_json, write_jsonl
from picovlm.schema import Prediction, Sample
from stage3_train.dataset import load_samples

INSTRUCTION = "Answer with a single word or number, no explanation."

#: key -> 元信息。参数量写在这里是为了报告里能直接引用，不用临时去数。
EXTERNAL_MODELS: dict[str, dict] = {
    "smolvlm-500m": {
        "repo": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "params_m": 500,
        "max_new_tokens": 8,
        "note": "与 PicoVLM 的 589.5M 同量级，最直接的对照",
    },
    "smolvlm-256m": {
        "repo": "HuggingFaceTB/SmolVLM-256M-Instruct",
        "params_m": 256,
        "max_new_tokens": 8,
        "note": "缩放对照：小一半还能不能读图",
    },
}

CONDITIONS = ("correct_image", "mismatched_image", "prior_only")


def open_image(rel: str, root: Path | None = None) -> Image.Image:
    """原图（1152²），只转 RGB —— 交给各模型自己的 processor。

    注意 `Sample.image_path` 是**相对项目根**存的（`stage3_train.dataset.load_image`
    的 root 默认也是 ROOT），不是相对 `DATA`——传 DATA 会拼成 `data/full/data/full/...`。
    """
    return Image.open((root or ROOT) / rel).convert("RGB")


def gray_image_like(rel: str, root: Path | None = None) -> Image.Image:
    """`prior_only` 条件：与正确图同尺寸的纯灰图（128/255）。"""
    with Image.open((root or ROOT) / rel) as im:
        size = im.size
    return Image.new("RGB", size, (128, 128, 128))


class ExternalVLM:
    """一个最小的外部模型包装：load 一次，answer 一条。"""

    def __init__(self, key: str, *, device: str = "cuda", dtype: str = "bfloat16") -> None:
        if key not in EXTERNAL_MODELS:
            raise KeyError(f"未知外部模型 {key!r}，可选 {sorted(EXTERNAL_MODELS)}")
        self.key = key
        self.meta = EXTERNAL_MODELS[key]
        self.model_id = f"external:{key}"
        self.device = device
        self.dtype = dtype
        self.processor = None
        self.model = None
        self.visual_tokens: int | None = None

    # ---- 加载 ---------------------------------------------------------
    def load(self) -> "ExternalVLM":
        import torch
        from transformers import AutoProcessor

        try:  # transformers 5.x 的新入口
            from transformers import AutoModelForImageTextToText as _Auto
        except ImportError:  # 4.x 回退
            from transformers import AutoModelForVision2Seq as _Auto

        self.processor = AutoProcessor.from_pretrained(self.meta["repo"])
        self.model = _Auto.from_pretrained(
            self.meta["repo"], dtype=getattr(torch, self.dtype), device_map=self.device
        ).eval()
        return self

    # ---- 推理 ---------------------------------------------------------
    def _inputs(self, image: Image.Image, question: str):
        """Idefics3/SmolVLM 的处理器要求文本里显式出现 ``<image>`` 占位。

        先用最朴素的 ``text + images``（这是 SmolVLM 的官方用法，占位符由我们自己写）；
        若某模型不认 ``<image>`` 标记，再退回 chat template。
        """
        text = f"{question}\n{INSTRUCTION}"
        try:
            return self.processor(text=f"<image>\n{text}", images=[image], return_tensors="pt")
        except Exception:
            messages = [{
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": text}],
            }]
            return self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )

    def answer(self, image: Image.Image, question: str) -> str:
        import torch

        inputs = self._inputs(image, question)
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.dtype))
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.meta["max_new_tokens"],
                do_sample=False, pad_token_id=self.processor.tokenizer.pad_token_id,
            )
        prompt_len = int(inputs["input_ids"].shape[1])
        new = out[:, prompt_len:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()

    def count_visual_tokens(self, image: Image.Image) -> int:
        """视觉 token 数 = 总输入 token − 纯文本 token（SmolVLM 的 tiles 会因图而异）。"""
        if self.processor is None:
            self.load()
        with_img = self._inputs(image, "x")
        text_only = self.processor(text=f"x\n{INSTRUCTION}", return_tensors="pt")
        return int(with_img["input_ids"].shape[1] - text_only["input_ids"].shape[1])


def _rows(model: ExternalVLM, samples: list[Sample], *, run_id: str,
          conditions: tuple[str, ...], root: Path | None = None,
          limit: int | None = None, pred_path: Path | None = None,
          flush_every: int = 20) -> list[dict]:
    """逐条推理；给了 ``pred_path`` 就**边跑边落盘**（中断只丢最后几十条）。"""
    todo = samples[:limit] if limit else samples
    rows: list[dict] = []
    fh = pred_path.open("a", encoding="utf-8") if pred_path else None
    try:
        for i, s in enumerate(todo):
            partner = samples[(i + len(samples) // 2) % len(samples)]
            batch: list[dict] = []
            for cond in conditions:
                rel = s.image_path if cond != "mismatched_image" else partner.image_path
                img = gray_image_like(rel, root) if cond == "prior_only" else open_image(rel, root)
                t0 = time.time()
                raw = model.answer(img, s.question)
                ms = (time.time() - t0) * 1000
                batch.append({
                    "sample_id": s.id,
                    "model_id": model.model_id,
                    "run_id": run_id,
                    "raw": raw,
                    "norm": normalize(raw),
                    "correct_strict": is_correct(raw, s.answer, s.answer_kind, mode="strict"),
                    "correct_relaxed": is_correct(raw, s.answer, s.answer_kind, mode="relaxed"),
                    "latency_ms": round(ms, 1),
                    "visual_tokens": model.visual_tokens,
                    "budget": "native",
                    "extra": {},
                    "condition": cond,
                    "family_id": s.family_id,
                })
            rows.extend(batch)
            if fh is not None:
                import json as _json

                for r in batch:
                    fh.write(_json.dumps(r, ensure_ascii=False) + "\n")
                if (i + 1) % flush_every == 0:
                    fh.flush()
            if (i + 1) % 50 == 0:
                print(f"  [{model.key}] {i + 1}/{len(todo)} 条 · "
                      f"{rows[-1]['latency_ms']:.0f} ms/次", flush=True)
    finally:
        if fh is not None:
            fh.flush()
            fh.close()
    return rows


def _load_done(path: Path) -> set[tuple[str, str]]:
    """断点续跑：已写盘的 (sample_id, condition) 不再重跑。"""
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    import json

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        done.add((r["sample_id"], r["condition"]))
    return done


def run(model_key: str, *, suite: str = "dev_test", run_id: str | None = None,
        conditions: tuple[str, ...] = CONDITIONS, limit: int | None = None,
        resume: bool = True, root: Path | None = None,
        rebuild: bool = False) -> Path:
    run_id = run_id or f"ext_{model_key.replace('-', '')}_{suite}"
    out_dir = ensure_dir(OUTPUTS / "eval" / run_id)
    pred_path = out_dir / "predictions.jsonl"

    samples = load_samples(suite)
    if not samples:
        raise SystemExit(f"[external] {suite} 是空的——检查 PICOVLM_DATA")

    if rebuild:
        # 只重建 records：不加载权重、不推理（推理已跑完但 records 写失败时用）
        if not pred_path.exists():
            raise SystemExit(f"[external] 没有 {pred_path}，无法 --rebuild")
        model_meta = read_json(out_dir / "meta.json") if (out_dir / "meta.json").exists() else {}
        visual_tokens = model_meta.get("visual_tokens")
        repo = model_meta.get("repo", EXTERNAL_MODELS[model_key]["repo"])
        params_m = model_meta.get("params_m", EXTERNAL_MODELS[model_key]["params_m"])
        print(f"[external] rebuild records from {pred_path}（视觉 token={visual_tokens}）", flush=True)
    else:
        model = ExternalVLM(model_key).load()
        model.visual_tokens = model.count_visual_tokens(open_image(samples[0].image_path, root))
        import torch

        peak_mib = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
        print(f"[external] {model_key} 视觉 token={model.visual_tokens} "
              f"峰值 {peak_mib:.0f} MiB（原生输入，样本 {len(samples)} 条）", flush=True)

        done = _load_done(pred_path) if resume else set()
        todo = [s for s in samples if not all((s.id, c) in done for c in conditions)]
        if limit:
            todo = todo[:limit]
        print(f"[external] 待跑 {len(todo)} 条（已完成 {len(samples) - len(todo)}）", flush=True)
        _rows(model, todo, run_id=run_id, conditions=conditions, root=root,
              pred_path=pred_path)
        visual_tokens = model.visual_tokens
        repo = model.meta["repo"]
        params_m = model.meta["params_m"]
        model_meta = {"peak_mib": None}

    # 逐条落盘后重新读全量，保证 records 覆盖"本次 + 之前中断前"的所有行
    import json

    all_rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    # 断点续跑/重跑会留下重复行：按 (sample_id, condition) 去重，保留最后一条
    dedup: dict[tuple[str, str], dict] = {}
    for r in all_rows:
        dedup[(r["sample_id"], r["condition"])] = r
    dup = len(all_rows) - len(dedup)
    if dup:
        print(f"[external] 去重 {dup} 行重复记录（{len(dedup)} 条唯一）", flush=True)
        write_jsonl(pred_path, list(dedup.values()))  # 顺手把文件本身收拾干净
    preds = [Prediction(**{k: r[k] for k in (
        "sample_id", "model_id", "run_id", "raw", "norm", "correct_strict",
        "correct_relaxed", "latency_ms", "visual_tokens", "budget", "extra",
        "condition", "family_id")}) for r in dedup.values()]
    recs = records(preds, samples, run_id=run_id, model_id=f"external:{model_key}")
    write_json(out_dir / "records.json", [r.__dict__ for r in recs] if hasattr(recs[0], "__dict__") else recs)
    write_json(out_dir / "meta.json", {
        "model_key": model_key, "repo": repo, "params_m": params_m,
        "conditions": list(conditions), "suite": suite, "n_samples": len(samples),
        "visual_tokens": visual_tokens, "instruction": INSTRUCTION,
        "peak_mib": round(peak_mib, 1) if not rebuild and peak_mib else model_meta.get("peak_mib"),
        "decoding": {"do_sample": False,
                     "max_new_tokens": EXTERNAL_MODELS[model_key]["max_new_tokens"]},
    })
    print(f"[external] 写好 {pred_path}（{len(all_rows)} 行）", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="外部基线推理（同 2×2 测试集）")
    ap.add_argument("--model", required=True, choices=sorted(EXTERNAL_MODELS))
    ap.add_argument("--suite", default="dev_test")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--rebuild", action="store_true",
                    help="不推理，只从已有 predictions.jsonl 重建 records.json")
    args = ap.parse_args(argv)

    conds = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"未知条件 {bad}，可选 {CONDITIONS}")
    run(args.model, suite=args.suite, run_id=args.run_id, conditions=conds,
        limit=args.limit, resume=not args.no_resume, rebuild=args.rebuild)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
