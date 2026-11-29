"""遮挡忠实度：把"看图"从"图里有信息"推进到"它看的是不是那块地方"。

做法（只用单序列柱状图的 `maxcat` 题，答案就是最高的那根柱子）：

1. 用样本自带的 `meta.spec` + `meta.table` **重渲染**出同一张图（渲染是确定性的），
   从 `RenderResult.regions` 拿到每根柱子的像素 bbox；
2. 三个条件各推理一次：
   - `clean`：原图；
   - `gold_masked`：把**答案那根柱子**涂成灰块；
   - `random_masked`：把**另一根**同尺寸柱子涂成灰块（对照组）；
3. 忠实度 F = (clean − gold) − (clean − random) / (clean − gold)
   = 掉在正确位置的那部分掉点占全部掉点的比例。F≈0 说明"遮哪都一样"，即没看对地方。

只改柱子、不碰坐标轴刻度：如果模型其实靠 y 轴刻度和柱高比例，gold 遮挡不掉点会直接暴露出来。

用法::

    python -m stage4_eval.occlusion --model sft --limit 200 --run-id occ_sft
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from picovlm.answers import is_correct
from picovlm.config import OUTPUTS, REPORTS
from picovlm.io_utils import ensure_dir, write_json
from picovlm.stats import mcnemar_exact, wilson_ci
from stage1_data.render import ChartSpec, render
from stage3_train.dataset import load_samples
from stage4_eval.predictor import PicoPredictor, load_pico

MASK = (128, 128, 128)


def _array(img: Image.Image, size: int = 384) -> np.ndarray:
    im = img.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _mask(img: Image.Image, box: list[int], pad: int = 3) -> Image.Image:
    x, y, w, h = box
    out = img.copy()
    ImageDraw.Draw(out).rectangle(
        [max(0, x - pad), max(0, y - pad), x + w + pad, y + h + pad], fill=MASK)
    return out


def _random_index(gold: int, n: int, sid: str) -> int:
    """确定性的"另一根柱子"：哈希样本 id，保证可复现。"""
    h = int(hashlib.blake2b(sid.encode(), digest_size=4).hexdigest(), 16)
    idx = (gold + 1 + h % max(n - 1, 1)) % n
    return idx if idx != gold else (gold + 1) % n


def eligible(samples: list) -> list:
    return [s for s in samples
            if s.qtype == "maxcat"
            and (s.meta.get("spec") or {}).get("kind") == "bar"
            and s.meta.get("argmax_col") is not None]


def variants(sample) -> dict[str, Image.Image]:
    """返回 clean / gold_masked / random_masked 三张**渲染尺寸**的图。"""
    spec = ChartSpec(**sample.meta["spec"])
    res = render(spec, sample.meta["table"])
    bars = res.regions["bars"][0]
    gold = int(sample.meta["argmax_col"])
    rand = _random_index(gold, len(bars), sample.id)
    return {
        "clean": res.image,
        "gold_masked": _mask(res.image, bars[gold]),
        "random_masked": _mask(res.image, bars[rand]),
    }, {"gold": gold, "random": rand, "n_bars": len(bars),
        "gold_box": bars[gold], "random_box": bars[rand]}


def _p(k: int, n: int) -> list[float]:
    return list(wilson_ci(k, n)) if n else [0.0, 1.0]


def _default_ckpt() -> tuple[str | None, str | None]:
    """默认用最近一次 SFT 产物：优先 `sft_seed17`（文档里的主模型），否则取最新目录。

    踩过的坑：不传 connector 时 `load_pico` 会用**未对齐的随机连接器**，模型输出全是空串，
    看上去像"遮挡让它不会答了"，实际是没加载权重。
    """
    root = OUTPUTS / "ckpt"
    for name in ("sft_seed17", "sft_run2"):
        d = root / name
        if (d / "connector.pt").exists():
            return str(d / "connector.pt"), (str(d / "lora") if (d / "lora").exists() else None)
    cands = [p for p in sorted(root.glob("sft_*"), key=lambda p: p.stat().st_mtime)
             if (p / "connector.pt").exists()]
    if cands:
        d = cands[-1]
        return str(d / "connector.pt"), (str(d / "lora") if (d / "lora").exists() else None)
    return None, None


def run(model_kind: str = "sft", *, limit: int | None = None, run_id: str | None = None,
        connector: str | None = None, adapter: str | None = None,
        split: str = "dev_test") -> dict:
    samples = eligible(load_samples(split))
    if limit:
        samples = samples[:limit]
    if not samples:
        raise SystemExit("[occlusion] 没有可用于遮挡的样本（需要 maxcat + bar）")

    run_id = run_id or f"occ_{model_kind}"
    out_dir = ensure_dir(OUTPUTS / "eval" / run_id)
    if model_kind == "sft" and connector is None:
        connector, adapter2 = _default_ckpt()
        adapter = adapter or adapter2
        print(f"[occlusion] 使用检查点 {connector}", flush=True)
    model, tok = load_pico(model_kind, connector_ckpt=connector, adapter=adapter)
    pred = PicoPredictor(model, tok, model_id=f"pico:{model_kind}")

    rows = []
    for i, s in enumerate(samples):
        imgs, info = variants(s)
        acc = {}
        for cond, img in imgs.items():
            raw = pred.answer(s, _array(img))
            acc[cond] = {
                "raw": raw,
                "relaxed": is_correct(raw, s.answer, s.answer_kind, mode="relaxed"),
                "strict": is_correct(raw, s.answer, s.answer_kind, mode="strict"),
            }
        rows.append({"sample_id": s.id, "family_id": s.family_id, "answer": s.answer,
                     "gold": info["gold"], "random": info["random"], **acc})
        if (i + 1) % 50 == 0:
            print(f"  [occlusion] {i + 1}/{len(samples)}", flush=True)

    n = len(rows)
    clean = sum(r["clean"]["relaxed"] for r in rows)
    gold = sum(r["gold_masked"]["relaxed"] for r in rows)
    rand = sum(r["random_masked"]["relaxed"] for r in rows)
    drop_gold, drop_rand = clean - gold, clean - rand
    faithfulness = (drop_gold - drop_rand) / drop_gold if drop_gold > 0 else None

    # 逐样本配对：clean vs gold_masked
    a_only = sum(1 for r in rows if r["clean"]["relaxed"] and not r["gold_masked"]["relaxed"])
    b_only = sum(1 for r in rows if r["gold_masked"]["relaxed"] and not r["clean"]["relaxed"])
    p_value = mcnemar_exact(a_only, b_only)

    result = {
        "run_id": run_id, "model": f"pico:{model_kind}", "split": split, "n": n,
        "accuracy": {"clean": clean / n, "gold_masked": gold / n, "random_masked": rand / n},
        "ci": {"clean": _p(clean, n), "gold_masked": _p(gold, n), "random_masked": _p(rand, n)},
        "drop_gold": drop_gold / n, "drop_random": drop_rand / n,
        "faithfulness": faithfulness,
        "mcnemar_clean_vs_gold": {"n": n, "clean_only": a_only,
                                  "gold_only": b_only, "p_value": p_value},
        "rows": rows,
    }
    write_json(out_dir / "occlusion.json", result)
    (out_dir / "occlusion_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    fd = REPORTS / f"occlusion_{model_kind}.md"
    fd.write_text(to_markdown(result), encoding="utf-8")
    print(f"-> {out_dir / 'occlusion.json'}\n-> {fd}")
    return result


def to_markdown(r: dict) -> str:
    n = r["n"]
    fa = r["faithfulness"]
    md = [f"# 遮挡忠实度 · `{r['model']}`（{r['split']}，n={n}）", "",
          "只保留 `maxcat` + 单序列柱状图：答案就是最高的那根柱子，"
          "所以「该遮哪」没有解释空间。", "",
          "| 条件 | 准确率 | 95% Wilson |", "|---|---:|---|"]
    for k in ("clean", "gold_masked", "random_masked"):
        lo, hi = r["ci"][k]
        md.append(f"| `{k}` | **{r['accuracy'][k]:.3f}** | [{lo:.2f}, {hi:.2f}] |")
    md += ["", f"- 遮金标柱掉点：**{r['drop_gold']:+.3f}**；遮随机柱掉点：{r['drop_random']:+.3f}",
           f"- 忠实度 F = (掉金标 − 掉随机)/掉金标 = **{fa if fa is None else f'{fa:+.3f}'}**",
           f"- clean vs gold_masked 配对：clean 独对 {r['mcnemar_clean_vs_gold']['clean_only']}、"
           f"gold 独对 {r['mcnemar_clean_vs_gold']['gold_only']}，"
           f"McNemar p={r['mcnemar_clean_vs_gold']['p_value']:.2e}", ""]
    md.append("> F 的定义域是「掉点的构成」，不是准确率本身：F=1 表示掉的分全掉在正确位置；"
              "F≈0 表示遮哪都一样（说明它没在用那根柱子）。")
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="遮挡忠实度实验")
    ap.add_argument("--model", default="sft", choices=("sft", "align", "prior"))
    ap.add_argument("--split", default="dev_test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--connector", default=None)
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args(argv)
    run(args.model, limit=args.limit, run_id=args.run_id, connector=args.connector,
        adapter=args.adapter, split=args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
