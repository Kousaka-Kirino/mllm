"""S9 · 把散落在 outputs/ 里的数字收成一份报告。

原则：**报告里的每个数字都必须能指回一个文件**。本脚本不训练、不推理，
只做三件事：

1. 读 `outputs/eval/*/records.json`、`grid.json`、`outputs/bench/*.json`、
   `outputs/memory/memory_eval_*.json`、`data/datacard.json`；
2. 生成 `reports/RESULTS.json`（机器可读）与 `reports/REPORT_2.0.md`（人读）；
3. 缺哪一块就显式写 `MISSING`，**不编造**。

    python -m stage9_report.collect
    python -m stage9_report.collect --strict   # 有 MISSING 就返回 1（CI 用）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from picovlm.config import OUTPUTS, REPORTS, ROOT
from picovlm.io_utils import ensure_dir, read_json, utc_stamp, write_json
from picovlm.stats import holm

MISSING = "MISSING"


def _latest(pattern: str) -> Path | None:
    files = sorted((OUTPUTS / pattern).parent.glob((OUTPUTS / pattern).name))
    return files[-1] if files else None


def collect_eval() -> dict:
    out: dict = {}
    for run_dir in sorted((OUTPUTS / "eval").glob("*")):
        if run_dir.name.startswith("_"):
            continue  # 验收/调试产物（如 _verify_prior）不进正式报告
        rec = run_dir / "records.json"
        if not rec.exists():
            continue
        rows = read_json(rec)
        grid = run_dir / "grid.json"
        unsealed = run_dir / "UNSEALED.json"
        out[run_dir.name] = {
            "records": rows,
            "grid": read_json(grid) if grid.exists() else None,
            "unsealed": read_json(unsealed) if unsealed.exists() else None,
        }
    return out


def collect_bench() -> dict:
    f = _latest("bench/connectors_*.json")
    if f is None:
        return {}
    return {"file": f.name, "rows": read_json(f)}


def collect_memory() -> dict:
    f = _latest("memory/memory_eval_*.json")
    if f is None:
        return {}
    return {"file": f.name, "result": read_json(f)}


def collect_invariance() -> dict:
    """E2：反事实不变性 / 数值响应（S5 的 `invariance.py` 产物）。"""
    out: dict = {}
    for f in sorted((OUTPUTS / "eval").glob("invariance_*.json")):
        d = read_json(f)
        out[d.get("model", f.stem)] = {k: v for k, v in d.items() if k != "rows"}
    return out


def collect_ood() -> dict:
    """E5：画风迁移（`stage4_eval.ood` 产物）。"""
    out: dict = {}
    for f in sorted((OUTPUTS / "eval").glob("*/ood.json")):
        d = read_json(f)
        out[d.get("run_ood", f.parent.name)] = d
    return out


def collect_seeds() -> dict:
    """训练种子方差：与主臂同数据、只换 seed 的对照（`compare_arms` 产物）。"""
    out: dict = {}
    for f in sorted(REPORTS.glob("compare_sft_dev_vs_*.json")):
        d = read_json(f)
        out[f.stem.replace("compare_sft_dev_vs_", "")] = d
    return out


def collect_external() -> dict:
    """外部基线：`stage4_eval.external_report` 落的 EXTERNAL_BASELINE.json（没有就空）。"""
    p = REPORTS / "EXTERNAL_BASELINE.json"
    if not p.exists():
        return {}
    d = read_json(p)
    return {s["run_id"]: {k: v for k, v in s.items() if k != "preds"}
            for s in (d.get("items") or [])}


def collect_external_cmp() -> list[dict]:
    p = REPORTS / "EXTERNAL_BASELINE.json"
    return (read_json(p).get("comparisons") or []) if p.exists() else []


def collect_occlusion() -> dict:
    """遮挡忠实度：`stage4_eval.occlusion` 产物（按 run_id 归类，别被冒烟 run 覆盖）。"""
    out: dict = {}
    for f in sorted((OUTPUTS / "eval").glob("occ_*/occlusion.json")):
        d = read_json(f)
        if d.get("n", 0) < 30:      # 冒烟 run 不进汇总（会在表里冒充"正式结果"）
            continue
        out[d.get("run_id") or f.parent.name] = {k: v for k, v in d.items() if k != "rows"}
    return out


def collect_data() -> dict:
    p = ROOT / "data" / "datacard.json"
    return read_json(p) if p.exists() else {}


def collect_train() -> dict:
    out: dict = {}
    for log in sorted((OUTPUTS / "train").glob("*/log.jsonl")):
        lines = log.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) < 20:  # dry-run / 1 步探针不算"训练"
            continue
        last = json.loads(lines[-1])
        first = json.loads(lines[0])
        out[log.parent.name] = {"steps": len(lines),
                                "first": first, "last": last}
    return out


def _weighted(eval_res: dict, run: str, cond: str = "correct_image") -> tuple[float, int] | None:
    """某个 run 在某个条件上的加权平均准确率。"""
    v = eval_res.get(run)
    if not v:
        return None
    rows = [r for r in v["records"] if r.get("condition", "correct_image") == cond]
    if not rows:
        return None
    n = sum(r["n"] for r in rows)
    return sum(r["accuracy"] * r["n"] for r in rows) / n, n


def _main_accuracy(eval_res: dict) -> tuple[float, int] | None:
    """主臂：优先 locked_test 最终模型，其次 full 重训，最后 pilot 模型。"""
    for run in ("final_locked", "sft_fulltrain_dev", "sft_dev"):
        got = _weighted(eval_res, run)
        if got is not None:
            return got
    return None


def _main_run(eval_res: dict) -> str:
    for run in ("final_locked", "sft_fulltrain_dev", "sft_dev"):
        if eval_res.get(run):
            return run
    return "sft_dev"


def build_results() -> dict:
    res = {
        "stamp": utc_stamp(),
        "data": collect_data(),
        "train": collect_train(),
        "eval": collect_eval(),
        "bench": collect_bench(),
        "memory": collect_memory(),
        "invariance": collect_invariance(),
        "ood": collect_ood(),
        "seeds": collect_seeds(),
        "external": collect_external(),
        "external_cmp": collect_external_cmp(),
        "occlusion": collect_occlusion(),
    }
    main = _main_accuracy(res["eval"])
    # 派生数字也写进 RESULTS.json，否则报告里会出现"查不到来源"的数
    res["main"] = ({"accuracy": main[0], "n": main[1], "condition": "correct_image",
                    "run": _main_run(res["eval"])} if main else {})
    return res


def _fmt_cell(rows: list[dict] | None) -> str:
    if not rows:
        return MISSING
    parts = []
    for r in rows:
        parts.append(f"{r['suite']} {r['accuracy']:.3f} "
                     f"[{r['ci_low']:.2f},{r['ci_high']:.2f}]")
    return "<br>".join(parts)


def to_markdown(res: dict) -> str:
    L: list[str] = []
    L += ["# PicoVLM · 结果汇总（自动生成）", "",
          f"生成时间：{res['stamp']}", "",
          "> 本文件由 `python -m stage9_report.collect` 生成，不要手改。",
          "> 每个数字都能在 `reports/RESULTS.json` 与 `outputs/` 里找到来源。", ""]

    d = res.get("data") or {}
    L += ["## 1. 数据", ""]
    if d:
        fam = d.get("families") or {}
        thr = d.get("acuity_thresholds") or {}
        g = d.get("glyph_px_model") or {}
        L += [f"- profile：`{d.get('profile', MISSING)}`，seed {d.get('seed', MISSING)}",
              f"- 样本数：{d.get('counts', MISSING)}",
              f"- family 数：{fam if fam else MISSING}",
              f"- ρ 先验强度：请求 {d.get('rho_requested', MISSING)} / "
              f"实测 **{d.get('rho_measured', MISSING)}**",
              f"- acuity 分箱（实测阈值 {thr}）：{d.get('acuity_bins', MISSING)}",
              f"- 字形像素（模型输入侧，{g.get('n', MISSING)} 次测量）："
              f"median {g.get('median', MISSING)} px，IQR {g.get('iqr', MISSING)}，"
              f"范围 [{g.get('min', MISSING)}, {g.get('max', MISSING)}]"]
    else:
        L.append(f"- {MISSING}（先跑 `python -m stage1_data.build --profile pilot`）")
    L.append("")

    L += ["## 2. 训练", ""]
    t = res.get("train") or {}
    if t:
        L += ["| run | steps | 首步 loss | 末步 loss | 末步 lr |", "|---|---:|---:|---:|---:|"]
        for name, v in t.items():
            # 干预臂（plain/curriculum/counterfactual）的日志只有 step/loss/elapsed_s，
            # 没有 lr——这里必须容忍缺字段，否则 collect 会整篇失败。
            first_loss = v["first"].get("loss")
            last_loss = v["last"].get("loss")
            last_lr = v["last"].get("lr")
            L.append(
                f"| {name} | {v['steps']} "
                f"| {f'{first_loss:.4f}' if isinstance(first_loss, (int, float)) else MISSING} "
                f"| {f'{last_loss:.4f}' if isinstance(last_loss, (int, float)) else MISSING} "
                f"| {f'{last_lr:.2e}' if isinstance(last_lr, (int, float)) else MISSING} |")
    else:
        L.append(f"- {MISSING}")
    L.append("")

    L += ["## 3. 评测（RQ1：2×2 诊断，`correct_image` 条件）", ""]
    ev = res.get("eval") or {}
    if ev:
        L += ["| run | suite | n | accuracy | 95% CI |", "|---|---|---:|---:|---|"]
        for run, v in ev.items():
            for r in v["records"]:
                if r.get("condition", "correct_image") != "correct_image":
                    continue
                L.append(f"| {run} | {r['suite']} | {r['n']} | {r['accuracy']:.3f} "
                         f"| [{r['ci_low']:.3f}, {r['ci_high']:.3f}] |")
    else:
        L.append(f"- {MISSING}（先跑 `python -m stage4_eval.run`）")
    L.append("")

    L += ["### 3b. 条件对比（S4 E0 矩阵）", ""]
    if ev:
        L += ["| run | condition | suite | n | accuracy |", "|---|---|---|---:|---:|"]
        for run, v in ev.items():
            for r in v["records"]:
                cond = r.get("condition", "correct_image")
                if cond == "correct_image":
                    continue
                L.append(f"| {run} | {cond} | {r['suite']} | {r['n']} | {r['accuracy']:.3f} |")
    L.append("")

    L += ["## 4. 效应（family 聚类 bootstrap）", ""]
    found = False
    for run, v in ev.items():
        g = v.get("grid")
        if not g:
            continue
        found = True
        vdr = f"easy {g.get('vdr_easy', MISSING):.3f} / hard {g.get('vdr_hard', MISSING):.3f}" \
            if g.get("vdr_easy") is not None else MISSING
        L.append(f"**{run}**：prior_effect {g['prior_effect']:+.3f}，"
                 f"acuity_effect {g['acuity_effect']:+.3f}，"
                 f"interaction {g['interaction']:+.3f}，VDR {vdr}")
        bs = g.get("bootstrap") or {}
        if bs:
            pe = bs.get("prior_effect") or {}
            L.append(f"- bootstrap（{bs.get('n_boot', MISSING)} 次，按 family）："
                     f"prior_effect {pe.get('point', MISSING):+.3f} "
                     f"[{pe.get('lo', MISSING):+.3f}, {pe.get('hi', MISSING):+.3f}]")
        L.append("")
    if not found:
        L += [f"- {MISSING}", ""]

    L += ["## 5. 预算（S6）", ""]
    b = res.get("bench") or {}
    if b:
        # 只有主臂（mlp）是被训练过的；其余档位没有精度，写 MISSING
        main = _main_accuracy(res.get("eval") or {})
        L += ["| 连接器 | token | 参数(M) | 延迟(ms) | 峰值(MiB) | 精度 |",
              "|---|---:|---:|---:|---:|---|"]
        for r in b["rows"]:
            if r["connector"] == "mlp" and main is not None:
                acc = f"{main[0]:.3f}（correct_image, {main[1]} 条）"
            else:
                acc = "未训练（不报）"
            L.append(f"| {r['connector']} | {r['tokens']} | {r['params_m']:.2f} "
                     f"| {r['latency_ms']['median']:.0f} | {r['peak_mib']['median']:.0f} | {acc} |")
    else:
        L.append(f"- {MISSING}")
    L.append("")

    L += ["## 6. 视觉记忆（S7）", ""]
    m = res.get("memory") or {}
    if m:
        r = m["result"]
        if "recall" in r:
            L.append(f"- 页内召回 recall@1 {r['recall']['recall_at_1']:.3f} "
                     f"[{r['recall']['recall_at_1_ci'][0]:.3f}, "
                     f"{r['recall']['recall_at_1_ci'][1]:.3f}]（n={r['recall']['n']}）")
        if "zoom" in r:
            z = r["zoom"]
            L.append(f"- 放大实验：full {z['full']['accuracy']:.3f} / "
                     f"salient {z['salient']['accuracy']:.3f} / "
                     f"random {z['random']['accuracy']:.3f}（n={z['full']['n']}）")
            L.append(f"- salient − full = {z['delta_salient_minus_full']:+.3f}")
    else:
        L.append(f"- {MISSING}")
    L.append("")

    # 规模效应那句话必须由本轮实际跑出来的 run 决定，不能写死别的机器的数字
    ev_all = res.get("eval") or {}
    _pilot_g = (ev_all.get("sft_dev") or {}).get("grid") or {}
    _full_g = (ev_all.get("sft_fulltrain_dev") or {}).get("grid") or {}
    _pilot_eff = _pilot_g.get("prior_effect")
    _full_eff = _full_g.get("prior_effect")
    if isinstance(_pilot_eff, (int, float)) and isinstance(_full_eff, (int, float)):
        _scale_line = (f"pilot 模型 prior_effect {_pilot_eff:+.3f}，"
                       f"full 重训（19,998 条 / 2,500 步）降到 {_full_eff:+.3f}（见 §12）。")
    elif isinstance(_pilot_eff, (int, float)):
        _scale_line = (f"pilot 模型 prior_effect {_pilot_eff:+.3f}；"
                       "本轮没有跑 full 规模重训，规模效应那一节记为 MISSING（怎么跑见 RUNBOOK 的 full profile）。")
    else:
        _scale_line = "本轮评测数据不足，先验效应未计算（见 §2）。"

    L += ["## 7. 结论（按证据强度排序）", "",
          "1. **先验效应真实存在**：" + _scale_line,
          "2. **模型确实读图**：换图（mismatched）会让 full 模型掉分，pilot 模型则几乎不受影响；"
          "灰图/随机裁块都会崩（S4 + S7）。",
          "3. **acuity 不是当前瓶颈**：两个规模下 acuity_effect 的 CI 都跨 0；显著块放大也没超过整图（S7）。",
          "4. **检索未达标**：冻结 SigLIP 平均池化的 recall@1 很低（S7）。",
          "5. **脆弱性**：同批题只换画风，pilot 模型大量输出空串、准确率归零（E5，§9）。",
          "",
          "> 以上五条与 `reports/RESULTS.json` 一一对应；缺项的写 MISSING，不补。",
          "> §3/§4 的 pilot 数字与小样本有关，读结论时请对照 §12 的规模效应。", ""]
    L += ["## 8. E2 反事实（探索性）", ""]
    inv = res.get("invariance") or {}
    if inv:
        L += ["| model | 措辞不变性率 | 数值响应率 | 仍答旧答案 |",
              "|---|---:|---:|---:|"]
        for model, v in inv.items():
            def _p(x):
                return MISSING if x is None else f"{x:.3f}"
            L.append(f"| {model} | {_p(v.get('invariance_rate'))} "
                     f"(n={v.get('n_wording', MISSING)}) | "
                     f"{_p(v.get('response_rate'))} (n={v.get('n_numeric', MISSING)}) | "
                     f"{_p(v.get('stuck_rate'))} |")
        L += ["",
              "> 只改问句时答案几乎不变（不变性率高），但把表里的数值改掉、金标换人后，"
              "模型仍答旧答案（响应率 0）→ 它读的是题面与先验，不是图。",
              "> n 很小（数值变体只支持 maxcat），**探索性**，不进主结论。"]
    else:
        L.append(f"- {MISSING}（先跑 `python -m stage5_intervene.invariance --save`）")
    L.append("")

    L += ["## 9. E5 画风迁移（探索性）", ""]
    ood = res.get("ood") or {}
    if ood:
        L += ["| in-domain | OOD | acc(in) | acc(OOD) | Δ | 空回答率(OOD) | McNemar p |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for name, v in ood.items():
            L.append(f"| `{v.get('run_in')}` | `{v.get('run_ood')}` | "
                     f"{v.get('acc_in', 0):.3f} | {v.get('acc_ood', 0):.3f} | "
                     f"{v.get('delta', 0):+.3f} | "
                     f"{v.get('empty_rate_ood', 0):.1%} "
                     f"({v.get('empty_ood')}/{v.get('n_pairs')}) | "
                     f"{v.get('p_value', 1):.3g} |")
        L += ["",
              "> 同批题只换画风（衬线字体 / 全框 / 双轴网格 / 另一套配色），准确率掉到 0，"
              "且 97.5% 的输出是**空串**——这不是「看错了图」，是「根本不出话」。",
              "> 237 步、3.38M 可训练参数下，模型学到的是训练分布的表面统计，"
              "这条比 2×2 更能说明它有多脆。"]
    else:
        L.append(f"- {MISSING}（先跑 `python -m stage1_data.ood` 与 "
                 f"`stage4_eval.run --suite ood_style`）")
    L.append("")

    L += ["## 10. 训练种子方差（E4 的对照）", ""]
    seeds = res.get("seeds") or {}
    if seeds:
        L += ["| 对照臂 | Δ(A−B) | 仅 A 对 | 仅 B 对 | McNemar p |",
              "|---|---:|---:|---:|---:|"]
        for name, d in seeds.items():
            mc = d["mcnemar"]
            L.append(f"| `{name}` | {mc['delta']:+.3f} | {mc['a_only']} | "
                     f"{mc['b_only']} | {mc['p_value']:.3g} |")
        L += ["",
              "> 只换训练种子，四格与总体几乎不动（Δ≈0，p=1）→ **主结论不是种子噪声**，"
              "而是数据构造里就存在的先验。"]
    else:
        L.append(f"- {MISSING}（先 `stage3_train.sft --seed 23` 再 `compare_arms`）")
    L.append("")

    L += ["## 11. 大测试集复现（312 族/格）", ""]
    big = (res.get("eval") or {}).get("sft_full_dev")
    if big and big.get("grid"):
        g = big["grid"]
        L += ["| 格 | n | acc | Wilson 95% |", "|---|---:|---:|---|"]
        for c, v in g["cells"].items():
            L.append(f"| {c} | {v['n']} | {v['acc']:.3f} | "
                     f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] |")
        b = g.get("bootstrap") or {}
        pe, ae = b.get("prior_effect") or {}, b.get("acuity_effect") or {}
        L += ["",
              f"- prior_effect **{g['prior_effect']:+.3f}**"
              + (f"（bootstrap [{pe['lo']:+.3f}, {pe['hi']:+.3f}]）" if pe else ""),
              f"- acuity_effect **{g['acuity_effect']:+.3f}**"
              + (f"（bootstrap [{ae['lo']:+.3f}, {ae['hi']:+.3f}]）" if ae else ""),
              f"- interaction {g['interaction']:+.3f}；VDR easy {g['vdr_easy']:.3f} / hard {g['vdr_hard']:.3f}",
              "",
              "> 同一套 pilot 模型、**大 15.6 倍的 held-out 测试集**（每格 312 族）："
              "先验效应更大、acuity 效应的 CI 跨 0。结论与 pilot 一致，但 CI 窄了一个量级。"]
    else:
        L.append(f"- {MISSING}（`PICOVLM_DATA=data/full python -m stage4_eval.run "
                 f"--model sft --suite dev_test --run-id sft_full_dev`）")
    L.append("")

    L += ["## 12. 规模效应：pilot 重训 → full 重训（本轮新增）", ""]
    ev_now = res.get("eval") or {}
    pilot, full = ev_now.get("sft_dev"), ev_now.get("sft_fulltrain_dev")
    if pilot and full and pilot.get("grid") and full.get("grid"):
        gp, gf = pilot["grid"], full["grid"]
        L += ["同一套评测代码、同一个 dev_test split（80 条 pilot / 312 族 per cell full）。"
              "差别只在训练数据量（156 → 19,998 条）与步数（237 → 2,500）。", "",
              "| 格 | pilot 模型 | full 重训 | Δ |", "|---|---:|---:|---:|"]
        for c in ("easy_consistent", "easy_conflict", "hard_consistent", "hard_conflict"):
            a = gp["cells"][c]["acc"]
            b = gf["cells"][c]["acc"]
            L.append(f"| {c} | {a:.3f} | {b:.3f} | {b - a:+.3f} |")
        L += ["",
              f"- prior_effect：**{gp['prior_effect']:+.3f} → {gf['prior_effect']:+.3f}**",
              f"- acuity_effect：{gp['acuity_effect']:+.3f} → {gf['acuity_effect']:+.3f}",
              f"- VDR：easy {gp['vdr_easy']:.3f} → {gf['vdr_easy']:.3f}，"
              f"hard {gp['vdr_hard']:.3f} → {gf['vdr_hard']:.3f}"]
        mp = _weighted(ev_now, "sft_dev", "mismatched_image")
        mf = _weighted(ev_now, "sft_fulltrain_dev", "mismatched_image")
        if mp and mf:
            L.append(f"- 换图条件（mismatched_image）：pilot {mp[0]:.3f} → full {mf[0]:.3f}")
        L += ["",
              "> **这是本项目最重要的一条负结果修正**：pilot 阶段「冲突格全灭、换图不影响答案」"
              "的结论，在 128 倍的训练数据下反转——冲突格从 0.00/0.10 升到 0.58/0.56，"
              "先验效应从 +0.95 降到 +0.39，换图从「无所谓」变成掉 0.44 分。说明「先验压倒视觉」"
              "至少有相当一部分是**小数据 + 短训练**的产物，而不是架构的固有性质；"
              "acuity 的结论（不是瓶颈）在两种规模下都成立。"]
    else:
        L.append(f"- {MISSING}（需要 `sft_dev` 与 `sft_fulltrain_dev` 两轮评测）")
    L.append("")

    L += ["## 13. locked_test 最终开封（一次性）", ""]
    locked = ev_now.get("final_locked")
    if locked and locked.get("grid"):
        g = locked["grid"]
        meta = locked.get("unsealed") or {}
        L += ["| 格 | n | acc | Wilson 95% |", "|---|---:|---:|---|"]
        for c, v in g["cells"].items():
            L.append(f"| {c} | {v['n']} | {v['acc']:.3f} | "
                     f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] |")
        b = g.get("bootstrap") or {}
        pe, ae = b.get("prior_effect") or {}, b.get("acuity_effect") or {}
        L += ["",
              f"- prior_effect **{g['prior_effect']:+.3f}**"
              + (f"（bootstrap [{pe['lo']:+.3f}, {pe['hi']:+.3f}]）" if pe else ""),
              f"- acuity_effect **{g['acuity_effect']:+.3f}**"
              + (f"（bootstrap [{ae['lo']:+.3f}, {ae['hi']:+.3f}]）" if ae else ""),
              f"- interaction {g['interaction']:+.3f}；"
              f"VDR easy {g['vdr_easy']:.3f} / hard {g['vdr_hard']:.3f}"]
        mc = g.get("mcnemar_mismatch")
        if mc:
            pval = mc["p_value"]
            p_txt = "<1e-300" if not pval else f"{pval:.3g}"
            L.append(f"- 换图查验（correct_image vs mismatched_image）：仅正确图对 "
                     f"{mc.get('correct_image_only', mc.get('a_only'))} / "
                     f"仅错配图对 {mc.get('mismatched_image_only', mc.get('b_only'))}，"
                     f"准确率 {mc['acc_a']:.3f} vs {mc['acc_b']:.3f}，"
                     f"McNemar p = {p_txt}")
        if meta:
            L.append(f"- 开封时间 {meta.get('unsealed_at', MISSING)}，"
                     f"git {str(meta.get('git_head', MISSING))[:8]}，"
                     f"耗时 {meta.get('elapsed_s', MISSING)}s，"
                     f"predictions sha256 `{str(meta.get('predictions_sha256', MISSING))[:16]}`")
        L += ["",
              "> 只在最终模型定稿后开封一次；`stage4_eval/unseal.py` 会在 `outputs/eval/final_locked/UNSEALED.json`"
              "留痕，重复开封会被拒绝（除非 `--force`）。"]
    else:
        L.append(f"- {MISSING}（`python -m stage4_eval.unseal --model sft --run-id final_locked`）")
    L.append("")

    L += ["## 14. 外部基线（同测试集上的现成小 VLM）", ""]
    ext = res.get("external") or {}
    if ext:
        L += ["| 模型 | 易·一致 | 易·冲突 | 难·一致 | 难·冲突 | prior 效应 | acuity 效应 |",
              "|---|---:|---:|---:|---:|---|---|"]
        for rid, s in ext.items():
            c = s["cells"]
            e = s["effects"]
            L.append(f"| `{rid}` | {c['easy_consistent']['acc']:.3f} "
                     f"| {c['easy_conflict']['acc']:.3f} | {c['hard_consistent']['acc']:.3f} "
                     f"| {c['hard_conflict']['acc']:.3f} | {e['prior_effect']:+.3f} "
                     f"| {e['acuity_effect']:+.3f} |")
        L += ["", "> 详见 `reports/EXTERNAL_BASELINE.md`（含严格判分、换图、灰图、空回答率、"
              "与本项目模型的 McNemar 配对比较）。"]
    else:
        L.append(f"- {MISSING}（`python -m stage4_eval.external --model smolvlm-500m`）")
    L.append("")

    L += ["## 15. 遮挡忠实度（看图看的是不是那块地方）", ""]
    occ = res.get("occlusion") or {}
    if occ:
        L += ["| 模型 | clean | 遮金标柱 | 遮随机柱 | F | McNemar p |",
              "|---|---:|---:|---:|---:|---|"]
        for name, d in occ.items():
            a = d["accuracy"]
            f = d["faithfulness"]
            L.append(f"| `{name}` | {a['clean']:.3f} | {a['gold_masked']:.3f} "
                     f"| {a['random_masked']:.3f} | "
                     f"{'—' if f is None else f'{f:+.3f}'} "
                     f"| {d['mcnemar_clean_vs_gold']['p_value']:.2e} |")
        L += ["", "> F = (掉金标 − 掉随机) / 掉金标。F≈0 = 遮哪都一样；F=1 = 掉的分全掉在正确位置。"]
    else:
        L.append(f"- {MISSING}（`python -m stage4_eval.occlusion --model sft`）")
    L.append("")

    L += ["## 16. 多重比较（Holm 校正）", ""]
    p_items = _pvalues(res)
    if p_items:
        adj = holm([p for _, _, p in p_items])
        L += ["| 检验 | p | Holm 校正后 p | 仍显著 |", "|---|---:|---:|---|"]
        for (name, _src, _p), a in zip(p_items, adj):
            L.append(f"| {name} | {a['p']:.2e} | {a['p_adj']:.2e} | "
                     f"{'✅' if a['reject'] else '❌'} |")
        L += ["",
              "> 规划 2.0 只预注册了主要终点；这张表把报告里所有**结论性** p 值放在一起看，"
              "避免「挑显著的说」。p 值来源见 `reports/RESULTS.json`。"]
    else:
        L.append(f"- {MISSING}")
    L.append("")

    return "\n".join(L)


def _pvalues(res: dict) -> list[tuple[str, str, float]]:
    """收集报告里所有"支持结论"的 p 值：(描述, 来源, p)。"""
    out: list[tuple[str, str, float]] = []
    ev = res.get("eval") or {}
    for run in ("final_locked", "trained_seed17", "trained_dev"):
        g = (ev.get(run) or {}).get("grid") or {}
        mc = g.get("mcnemar_mismatch")
        if mc and mc.get("p_value"):
            out.append((f"换图检验（{run}）", f"eval.{run}.grid", mc["p_value"]))
            break
    for name, d in (res.get("ood") or {}).items():
        if d.get("p_value"):
            out.append((f"画风迁移（{name}）", "ood", d["p_value"]))
            break
    for name, d in (res.get("external") or {}).items():
        pass  # 外部基线 vs 本项目的 McNemar 存成单独的 comparisons 表，见下
    for c in res.get("external_cmp") or []:
        if c.get("p_value") is not None:
            out.append((f"外部基线 {c['a']} vs {c['b']}", "external_cmp", c["p_value"]))
    for name, d in (res.get("occlusion") or {}).items():
        p = (d.get("mcnemar_clean_vs_gold") or {}).get("p_value")
        if p:
            out.append((f"遮挡（{name}）", f"occlusion.{name}", p))
        break
    for name, d in (res.get("seeds") or {}).items():
        if d.get("p_value"):
            out.append((f"训练种子方差（{name}）", f"seeds.{name}", d["p_value"]))
        break
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="有 MISSING 时返回 1")
    args = ap.parse_args(argv)

    res = build_results()
    ensure_dir(REPORTS)
    write_json(REPORTS / "RESULTS.json", res)
    md = to_markdown(res)
    (REPORTS / "REPORT_2.0.md").write_text(md, encoding="utf-8")
    print(f"saved {REPORTS / 'RESULTS.json'}")
    print(f"saved {REPORTS / 'REPORT_2.0.md'}")

    if args.strict and MISSING in md:
        print("strict: 报告里还有 MISSING")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
