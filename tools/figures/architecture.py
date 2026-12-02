"""项目整体架构图（分层）。

生成 `reports/figs/architecture.png`（默认 200 dpi，宽 2,560 px）。

    python tools/figures/architecture.py
    python tools/figures/architecture.py --dpi 300 --out reports/figs/architecture@2x.png

为什么用 matplotlib 而不是 mermaid：这张图要控制每一层的高度、对齐和数字标注，
mermaid 的自动布局做不到「左侧层名 + 右侧一排放框 + 层间箭头带说明」。

改图时只改 LAYERS 里的内容即可；方框宽度按每层的数量自动均分。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "figs"

CJK = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]

TITLE = "PicoVLM 整体架构"
SUBTITLE = "8GB 单卡 · 全模型 589.5M 参数 · 可训练 3.38M（连接器 2.30M + LoRA 1.08M）"

# (层名, stage 目录, 颜色, [方框...])；每个方框 = (粗体标题, [明细行...])
LAYERS = [
    (
        "数据层",
        "stage1_data",
        "#4C6EF5",
        [
            ("render.py", ["三种图型 × 两套画风", "1152² 确定性渲染"]),
            ("make.py", ["六种题型", "答案可从表复算"]),
            ("conflict.py", ["四类先验", "成对造 consistent/conflict"]),
            ("measure.py", ["按墨迹高度实测", "字形像素 3–9 px"]),
            ("build.py", ["family 划分 80/10/5/5", "阈值预注册 6.5/4.5/3.0"]),
        ],
    ),
    (
        "模型层",
        "stage2_model",
        "#12B886",
        [
            ("SigLIP-base-patch16-384", ["93M，冻结", "16×16 patch → 576 个"]),
            ("连接器", ["MLP 2.30M / Resampler 20.0M", "PixelShuffle 2.75M"]),
            ("vlm.py", ["拼接 + loss 掩码", "576 个视觉位 = -100"]),
            ("Qwen2.5-0.5B + LoRA", ["494M 底座 + 1.08M 适配器", "bf16 / 梯度检查点"]),
        ],
    ),
    (
        "训练层",
        "stage3_train",
        "#F08C00",
        [
            ("align.py · 连接器对齐", ["19,998 条，1,250 步", "2,657 s · 峰值 5,850 MiB"]),
            ("sft.py · LoRA SFT", ["2 epoch，2,500 步", "8,586 s · 峰值 3,770 MiB"]),
            ("产物", ["align/connector.pt", "sft/{connector.pt,lora}"]),
        ],
    ),
    (
        "评测层",
        "stage4_eval",
        "#1C7ED6",
        [
            ("run.py", ["四条件：原图 / 错配图", "仅问题 / 仅图像"]),
            ("analyse.py", ["2×2 四格 + 效应", "Wilson · 聚类 bootstrap"]),
            ("occlusion.py", ["遮挡答案柱 vs 随机柱", "F = +1.000（p=2e-08）"]),
            ("external.py", ["SmolVLM-500M / 256M", "同协议，Δ+0.285"]),
            ("unseal.py", ["locked_test 一次性开封", "留时间 / commit / 哈希"]),
        ],
    ),
    (
        "干预层",
        "stage5_intervene",
        "#AE3EC9",
        [
            ("课程学习", ["头 40% 放易样本", "相对对照 n.s."]),
            ("反事实增广", ["改措辞 / 改数值", "冲突格 +0.02，n.s."]),
            ("GRPO（手写）", ["162–190/200 组零优势", "Δ+0.001，p≈0.7–1.0"]),
            ("RFT 拒绝采样", ["按答对 + 格式筛数据", "keep_rate 统计"]),
        ],
    ),
    (
        "汇总层",
        "stage9_report",
        "#0CA678",
        [
            ("RESULTS.json", ["全部数字的单一来源"]),
            ("REPORT_2.0.md", ["16 节 + 图 + 负结果"]),
            ("CLAIMS.md", ["26 条声明逐条溯源"]),
            ("figures.py", ["四格图 / 成本 / 外部对比"]),
        ],
    ),
]

FOOTER = "工程层  stage0_env / stage8_system   环境基准 · 80 项自动验收 · 29 个单测 · 一条命令全量重训（tools/run_full_training.py）"

# 层间箭头上的说明（下层 → 上层方向：从下往上画，箭头朝上更符合「数据往上流」）
FLOWS = [
    "636 张图 / 4 个 split 的 jsonl",
    "connector.pt + lora/",
    "predictions.jsonl（1,248 × 4 条件）",
    "grid.json：四格 + 效应 + 区间",
    "results/ → 报告 / 声明 / 简历",
]


def draw(out: Path, dpi: int) -> None:
    plt.rcParams["font.sans-serif"] = CJK
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(16, 10.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(1, 97.2, TITLE, fontsize=23, fontweight="bold", color="#212529", va="center")
    ax.text(1, 93.6, SUBTITLE, fontsize=10.5, color="#495057", va="center")

    n = len(LAYERS)
    band_h = 11.4
    gap = 2.6
    top = 90.0
    label_w = 11.5
    box_x0 = 14.0
    box_x1 = 98.5

    centers: list[float] = []
    for i, (name, stage, color, boxes) in enumerate(LAYERS):
        y1 = top - i * (band_h + gap)
        y0 = y1 - band_h
        centers.append((y0 + y1) / 2)

        ax.add_patch(
            FancyBboxPatch(
                (label_w - 0.6, y0), 100 - label_w - 0.4, band_h,
                boxstyle="round,pad=0,rounding_size=1.2",
                linewidth=0, facecolor=color, alpha=0.07, zorder=0,
            )
        )
        ax.text(1.2, (y0 + y1) / 2 + 1.5, name, fontsize=14, fontweight="bold", color=color, va="center")
        ax.text(1.2, (y0 + y1) / 2 - 1.8, stage, fontsize=9, color="#6C757D", va="center", family="monospace")

        m = len(boxes)
        inner_x0 = box_x0 + 0.6
        inner_x1 = box_x1 - 0.6
        bw = (inner_x1 - inner_x0 - (m - 1) * 1.1) / m
        for j, (head, lines) in enumerate(boxes):
            bx = inner_x0 + j * (bw + 1.1)
            ax.add_patch(
                FancyBboxPatch(
                    (bx, y0 + 1.3), bw, band_h - 2.6,
                    boxstyle="round,pad=0,rounding_size=0.9",
                    linewidth=1.15, edgecolor=color, facecolor="#FFFFFF", zorder=2,
                )
            )
            ax.text(bx + bw / 2, y0 + band_h - 3.6, head, fontsize=10.2, fontweight="bold",
                    color="#212529", ha="center", va="center", zorder=3)
            for k, line in enumerate(lines):
                ax.text(bx + bw / 2, y0 + band_h - 6.4 - k * 2.35, line, fontsize=8.6,
                        color="#495057", ha="center", va="center", zorder=3)

    # 层间箭头：数据从上往下流（数据 → 模型 → 训练 → 评测 → 汇总）
    for i in range(len(centers) - 1):
        y_from = centers[i] - band_h / 2 + 1.2
        y_to = centers[i + 1] + band_h / 2 - 1.2
        ax.add_patch(
            FancyArrowPatch(
                (7.0, y_from), (7.0, y_to),
                arrowstyle="-|>", mutation_scale=13, linewidth=1.4,
                color="#868E96", shrinkA=0, shrinkB=0, zorder=1,
            )
        )
        ax.text(8.4, (y_from + y_to) / 2, FLOWS[i], fontsize=8.2, color="#868E96", va="center")

    ax.text(1, 3.0, FOOTER, fontsize=9.6, color="#495057", va="center")
    ax.plot([1, 99], [5.6, 5.6], color="#DEE2E6", linewidth=1.0)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"-> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="画 PicoVLM 整体架构图")
    ap.add_argument("--out", default=str(OUT / "architecture.png"))
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    draw(Path(args.out), args.dpi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
