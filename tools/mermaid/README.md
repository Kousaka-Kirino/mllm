# mermaid 出图工具

`PICOVLM_项目介绍.md` 里的 11 张图都是 mermaid 源码。这个目录负责把它们渲染成
`reports/figs/intro/*.png`，方便贴进 Word / PDF / 公众号。

## 为什么要有这个脚本

一开始我用 PowerShell 按行号替换 mermaid 块，结果把新图插到了别的标题下面、旧图还留着。
现在一律按**块内容**定位（`re.findall(r"```mermaid\n(.*?)```")`），改完打印块数校验。

## 跑一遍

```bash
# 渲染器（一次就够；--ignore-scripts 跳过 puppeteer 自带的 Chromium 下载）
npm install --prefix outputs/mermaid_tools @mermaid-js/mermaid-cli --ignore-scripts

# 抽取 + 渲染 + 复制到 reports/figs/intro/
python tools/mermaid/build_figures.py

# 只抽取（不渲染，改完图先看源码）
python tools/mermaid/build_figures.py --extract
```

脚本会自己找本机 Chrome / Edge 写进 `puppeteer.json`（渲染器需要浏览器内核）。

## 两个坑

- **中文不换行**：每个 flowchart 顶部加 `%%{init: {"flowchart": {"wrappingWidth": 420}}}%%`，
  否则长中文标签会被撑成一条线。
- **`-w` 参数没用**：输出宽度由内容决定，想放大用 `-s 3`（3 倍缩放，白底）。

## 图与文件对照

正文附录里有完整对照表；文件名固定为 `01_系统全景` … `11_十二周路线`，改名要同时改
`build_figures.py` 的 `NAMES` 和文档附录。
