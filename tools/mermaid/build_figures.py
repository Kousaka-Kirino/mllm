"""从 PICOVLM_项目介绍.md 抽出 mermaid 块，并渲染成 PNG。

用法（在仓库根目录）：

    python tools/mermaid/build_figures.py            # 抽取 + 渲染
    python tools/mermaid/build_figures.py --extract  # 只抽取，不渲染

依赖：Node + @mermaid-js/mermaid-cli（渲染）、本机 Chrome/Edge（puppeteer 需要）。

为什么要脚本而不是手搓命令：PowerShell 按行号替换 mermaid 块极易错位
（曾经把新图插到别的标题下、旧图还留着）。这里一律按「块内容」定位。
"""
from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "PICOVLM_项目介绍.md"
OUT = ROOT / "outputs" / "mermaid_tools"
BLOCKS = OUT / "blocks"
PNGS = OUT / "png"
DEST = ROOT / "reports" / "figs" / "intro"

# 输出文件名（按块顺序）：想改名就改这里，附录表也要跟着改
NAMES = [
    "01_系统全景.png",
    "02_模型结构.png",
    "03_四格诊断树.png",
    "04_文件级数据流.png",
    "05_四类先验.png",
    "06_acuity_换算.png",
    "07_实验矩阵.png",
    "08_训练时序.png",
    "09_三层结论.png",
    "10_证据链.png",
    "11_十二周路线.png",
]


def extract() -> list[Path]:
    text = DOC.read_text(encoding="utf-8")
    blocks = re.findall(r"```mermaid\n(.*?)```", text, re.S)
    BLOCKS.mkdir(parents=True, exist_ok=True)
    out = []
    for i, body in enumerate(blocks, 1):
        p = BLOCKS / f"fig{i:02d}.mmd"
        p.write_text(body, encoding="utf-8")
        out.append(p)
    print(f"抽出 {len(out)} 个 mermaid 块 -> {BLOCKS}")
    return out


def _chrome() -> str | None:
    for c in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if Path(c).exists():
            return c
    return None


def render(blocks: list[Path]) -> int:
    mmdc = OUT / ("node_modules/.bin/mmdc.cmd" if sys.platform == "win32" else "node_modules/.bin/mmdc")
    if not mmdc.exists():
        print("没有找到 mmdc。先在仓库根目录跑：\n"
              "  npm install --prefix outputs/mermaid_tools @mermaid-js/mermaid-cli --ignore-scripts")
        return 1
    chrome = _chrome()
    if not chrome:
        print("没有找到 Chrome/Edge，puppeteer 无法出图")
        return 1
    (OUT / "puppeteer.json").write_text(
        '{"executablePath": "%s", "args": ["--no-sandbox"]}' % chrome.replace("\\", "\\\\"),
        encoding="utf-8",
    )
    PNGS.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(blocks):
        dst = PNGS / f"fig{i + 1:02d}.png"
        subprocess.run(
            [str(mmdc), "-i", str(src), "-o", str(dst),
             "-p", str(OUT / "puppeteer.json"), "-b", "white", "-s", "3", "-q"],
            check=False,
        )
        if dst.exists() and i < len(NAMES):
            shutil.copyfile(dst, DEST / NAMES[i])
            print(f"  {dst.name} -> reports/figs/intro/{NAMES[i]}")
        else:
            print(f"  渲染失败：{src.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="抽取并渲染 PICOVLM_项目介绍.md 里的 mermaid 图")
    ap.add_argument("--extract", action="store_true", help="只抽取，不渲染")
    args = ap.parse_args()
    blocks = extract()
    if args.extract:
        return 0
    return render(blocks)


if __name__ == "__main__":
    raise SystemExit(main())
