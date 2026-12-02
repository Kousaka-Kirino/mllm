"""技术栈 / 算法 / 整体架构图（不放数据，不放文件名）。

生成 `reports/figs/architecture_stack.png`。

    python tools/figures/architecture_stack.py
    python tools/figures/architecture_stack.py --dpi 300

设计取舍：
- 这张图回答「用了什么技术、跑了什么算法、怎么串起来」，所以**不写数字、不写文件名**；
  数字与文件属于实现细节，由 architecture.png 承担。
- 四段流水线 + 一个反馈框（干预）+ 顶部技术栈 + 底部工程保障，对应面试最常问的四件事：
  数据怎么来、模型怎么搭、怎么训、怎么证明。
- chip 宽度按字符权重动态计算并整体缩放，避免溢出或文字互压。
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "figs"
CJK = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]

TITLE = "PicoVLM 技术架构"
SUBTITLE = "预训练视觉编码器 + 可训练连接器 + 参数高效微调，配套受控实验设计与统计推断"

STACK = ["PyTorch", "HuggingFace Transformers", "PEFT · LoRA", "Matplotlib 程序化渲染",
         "NumPy · SciPy", "YAML 配置继承", "pytest", "Git"]

PIPELINE = [
    (
        "数据合成", "Controlled synthesis", "#4C6EF5",
        ["程序化图表渲染", "四类先验注入", "字形尺寸可测量", "成对反事实构造",
         "按族分组划分", "阈值预注册"],
    ),
    (
        "模型组装", "Multimodal assembly", "#0CA678",
        ["冻结视觉编码器", "可训练连接器", "MLP / Resampler / PixelShuffle",
         "语言模型 + LoRA", "序列拼接与损失掩码", "视觉 token 数可调"],
    ),
    (
        "两阶段训练", "Two-stage training", "#F08C00",
        ["模态对齐（只训连接器）", "指令微调（LoRA + 连接器）", "梯度检查点",
         "梯度累积", "混合精度训练", "warmup + 余弦退火"],
    ),
    (
        "受控评测", "Controlled evaluation", "#1C7ED6",
        ["2×2 析因设计", "四条件反事实", "Wilson 区间", "按族聚类 bootstrap",
         "McNemar 精确检验", "Holm 多重比较"],
    ),
]

INTERVENE = (
    "干预与外部检验", "Intervention & external validity", "#AE3EC9",
    ["课程学习 easy→hard", "反事实数据增广", "GRPO：组内优势 + PPO clip + 掩码 logprob",
     "RFT：拒绝采样筛数据", "遮挡忠实度", "OOD 画风迁移", "外部小模型基线", "重训方差"],
)

ENGINEERING = ["配置继承", "随机种子分段", "一键验收矩阵", "单元测试",
               "数字可溯源", "流水线留痕"]

METHOD = "方法论：受控变量 + 反事实对照 + 不确定性量化 + 多重比较校正 + 主动报告负结果与重训方差"


def _weight(text: str) -> float:
    """字符宽度权重：CJK 记 2，ASCII 记 1。"""
    return sum(2.0 if unicodedata.east_asian_width(ch) in "WF" else 1.0 for ch in text)


def _chips_row(ax, x0: float, x1: float, y_top: float, items, color: str,
               fs: float = 8.8, h: float = 3.3, gap: float = 0.95) -> None:
    """把一行 chip 铺满 [x0, x1]：先按字符宽度分，再整体缩放。"""
    weights = [_weight(t) for t in items]
    unit = 0.46 * fs / 8.8          # 每个权重单位对应的横向长度
    raw = [max(3.2, w * unit + 1.5) for w in weights]
    total = sum(raw) + gap * (len(items) - 1)
    avail = x1 - x0
    scale = min(1.0, avail / total)
    widths = [r * scale for r in raw]
    used = sum(widths) + gap * (len(items) - 1)
    x = x0 + max(0.0, (avail - used) / 2)
    for text, w in zip(items, widths):
        ax.add_patch(FancyBboxPatch((x, y_top - h), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.9",
                                    linewidth=0.9, edgecolor=color, facecolor=color,
                                    alpha=0.09, zorder=3))
        ax.text(x + w / 2, y_top - h / 2, text, fontsize=fs, color="#212529",
                ha="center", va="center", zorder=4)
        x += w + gap


def _chips_column(ax, x0: float, x1: float, y_top: float, items, color: str,
                  fs: float = 8.7, h: float = 3.0, gap: float = 0.42) -> None:
    y = y_top
    for text in items:
        ax.add_patch(FancyBboxPatch((x0, y - h), x1 - x0, h,
                                    boxstyle="round,pad=0,rounding_size=0.9",
                                    linewidth=0.9, edgecolor=color, facecolor=color,
                                    alpha=0.09, zorder=3))
        ax.text((x0 + x1) / 2, y - h / 2, text, fontsize=fs, color="#212529",
                ha="center", va="center", zorder=4)
        y -= h + gap


def _panel(ax, x0: float, y0: float, w: float, h: float, color: str, lw: float = 1.4) -> None:
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=0, facecolor=color, alpha=0.05, zorder=1))
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=lw, edgecolor=color, facecolor="none", zorder=2))


def draw(out: Path, dpi: int) -> None:
    plt.rcParams["font.sans-serif"] = CJK
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(16.2, 10.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(2, 97.2, TITLE, fontsize=24, fontweight="bold", color="#212529", va="center")
    ax.text(2, 93.6, SUBTITLE, fontsize=10.4, color="#495057", va="center")

    # ---------- 技术栈 ----------
    ax.add_patch(FancyBboxPatch((2, 85.8), 96, 5.8, boxstyle="round,pad=0,rounding_size=1.1",
                                linewidth=0, facecolor="#F1F3F5", zorder=0))
    ax.text(3.0, 88.7, "技术栈", fontsize=11, fontweight="bold", color="#495057", va="center")
    _chips_row(ax, 11.0, 97.0, 90.4, STACK, "#868E96", fs=9.0, h=3.2, gap=1.0)

    # ---------- 四段流水线 ----------
    top, h, bottom = 82.0, 31.0, 51.0
    xs = [2.0, 26.0, 50.0, 74.0]
    w = 22.0
    for i, (name, en, color, items) in enumerate(PIPELINE):
        x0 = xs[i]
        _panel(ax, x0, bottom, w, h, color)
        ax.text(x0 + w / 2, top - 2.8, name, fontsize=13.5, fontweight="bold",
                color=color, ha="center", va="center", zorder=3)
        ax.text(x0 + w / 2, top - 6.2, en, fontsize=8.4, color="#868E96",
                ha="center", va="center", zorder=3)
        _chips_column(ax, x0 + 1.6, x0 + w - 1.6, top - 8.6, items, color)
        if i < len(PIPELINE) - 1:
            ax.add_patch(FancyArrowPatch((x0 + w + 0.3, bottom + h / 2),
                                         (x0 + w + 1.9, bottom + h / 2),
                                         arrowstyle="-|>", mutation_scale=17, linewidth=2.0,
                                         color="#868E96", shrinkA=0, shrinkB=0, zorder=3))

    # ---------- 干预（反馈） ----------
    name, en, color, items = INTERVENE
    ix0, iy1, iy0 = 2.0, 46.0, 30.0
    _panel(ax, ix0, iy0, 96.0, iy1 - iy0, color)
    ax.text(ix0 + 2.0, iy1 - 3.0, name, fontsize=12.5, fontweight="bold", color=color,
            va="center", zorder=3)
    ax.text(ix0 + 17.5, iy1 - 3.0, en, fontsize=8.4, color="#868E96", va="center", zorder=3)
    row1, row2 = items[:4], items[4:]
    _chips_row(ax, ix0 + 2.0, ix0 + 94.0, iy1 - 6.4, row1, color, fs=8.6, h=3.6)
    _chips_row(ax, ix0 + 2.0, ix0 + 94.0, iy1 - 11.6, row2, color, fs=8.6, h=3.6)

    # 两条竖直虚线：诊断结果驱动 / 干预后重训
    ax.add_patch(FancyArrowPatch((85.0, bottom - 0.2), (85.0, iy1 + 0.2),
                                 arrowstyle="-|>", mutation_scale=15, linewidth=1.5,
                                 color=color, linestyle=(0, (4, 3)),
                                 shrinkA=0, shrinkB=0, zorder=3))
    ax.text(86.2, (bottom + iy1) / 2, "诊断结果驱动", fontsize=8.4, color=color, va="center", zorder=3)
    ax.add_patch(FancyArrowPatch((61.0, iy1 + 0.2), (61.0, bottom - 0.2),
                                 arrowstyle="-|>", mutation_scale=15, linewidth=1.5,
                                 color=color, linestyle=(0, (4, 3)),
                                 shrinkA=0, shrinkB=0, zorder=3))
    ax.text(62.2, (bottom + iy1) / 2, "干预后重训", fontsize=8.4, color=color, va="center", zorder=3)

    # ---------- 工程保障 ----------
    ax.add_patch(FancyBboxPatch((2, 13.6), 96, 9.0, boxstyle="round,pad=0,rounding_size=1.1",
                                linewidth=0, facecolor="#F1F3F5", zorder=0))
    ax.text(3.0, 18.0, "工程保障", fontsize=11, fontweight="bold", color="#495057", va="center")
    _chips_row(ax, 12.5, 97.0, 20.8, ENGINEERING, "#868E96", fs=9.0, h=3.4, gap=1.0)

    ax.text(2, 8.4, METHOD, fontsize=9.8, color="#495057", va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"-> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="画 PicoVLM 技术架构图（技术栈 / 算法 / 流水线）")
    ap.add_argument("--out", default=str(OUT / "architecture_stack.png"))
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    draw(Path(args.out), args.dpi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
