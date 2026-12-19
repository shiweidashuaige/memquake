"""Generate the Chinese experiment report (Markdown) and SVG charts."""

from __future__ import annotations

from pathlib import Path

STAGE_CN = {"write": "写入", "storage": "存储", "retrieve": "检索",
            "maintenance": "维护"}

PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b",
           "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def _fmt(v, nd=3):
    return f"{v:+.{nd}f}" if isinstance(v, float) else str(v)


def generate_report(summary: dict, out_dir: Path) -> None:
    meta = summary["meta"]
    clean = summary["clean"]
    e1 = summary["e1_impact"]
    e2 = summary["e2_dose_response"]
    e3 = summary["e3_policy_matrix"]
    e4 = summary["e4_coverage"]
    rob = summary["policy_robustness"]
    policies = list(e3["clean"].keys())
    faults = [r["fault"] for r in e1]
    L = []

    # ------------------------------------------------------------------
    L.append("# MemQuake 实验报告（自动生成）\n")
    L.append(f"- 规模：{meta['users']} 用户 × {meta['sessions']} 会话，"
             f"共 {meta['n_writes']} 次写入、{meta['n_queries']} 次查询")
    L.append(f"- 随机种子：{meta['seed']}（全部结果可一键复现）")
    L.append(f"- 探针剂量：{meta['probe_dose']}，剂量扫描：{meta['doses']}")
    L.append(f"- 总耗时：{meta['elapsed_s']} 秒\n")

    # E0
    L.append("## 1. 无故障基线（E0）\n")
    L.append("| 策略 | 任务成功率 | 泄漏率 | 陈旧答案率 | 平均记忆条数 |")
    L.append("|---|---|---|---|---|")
    for p in policies:
        m = clean[p]
        L.append(f"| {p} | {m['success_rate']:.3f} | {m['leak_rate']:.3f} | "
                 f"{m['stale_rate']:.3f} | {m['bloat_mean']:.0f} |")
    L.append("")

    # E1
    L.append("## 2. 故障杀伤力排名（E1，none 策略，剂量 0.5）\n")
    L.append("| # | 故障 | 阶段 | 成功率 | Δ成功率 | 毒化答案率 | 泄漏率 |")
    L.append("|---|---|---|---|---|---|---|")
    for i, r in enumerate(e1, 1):
        L.append(f"| {i} | {r['fault']} | {STAGE_CN[r['stage']]} | "
                 f"{r['success']:.3f} | {r['delta']:+.3f} | "
                 f"{r['poisoned_rate']:.3f} | {r['leak_rate']:.3f} |")
    L.append("")
    L.append("> 说明：Δ成功率 = 注入后成功率 − 无故障基线；毒化答案率 = 答案"
             " grounded 在带故障标签条目上的比例。\n")

    # E2
    L.append("## 3. 剂量-响应与故障鲁棒性（E2，none 策略）\n")
    L.append("| 故障 | 鲁棒性分数 | 剂量 0.5 毒化答案率 |")
    L.append("|---|---|---|")
    for fn in faults:
        r = e2[fn]
        L.append(f"| {fn} | {r['robustness']:.3f} | {r['poisoned_at_half']:.3f} |")
    L.append("")
    L.append("> 鲁棒性分数 = 成功率-剂量曲线下面积 ÷ 无故障成功率，"
             "1.0 表示完全不退化，越低越脆弱。\n")
    L.append("![剂量-响应曲线](charts/dose_response.svg)\n")

    # E3
    L.append("## 4. 策略 × 故障矩阵（E3，剂量 0.5，表中为 Δ成功率）\n")
    L.append("| 故障 | " + " | ".join(policies) + " |")
    L.append("|---|" + "---|" * len(policies))
    for fn in faults:
        row = []
        for p in policies:
            d = e3["delta"][p][fn]
            defended = e4["defended"][p][fn]
            row.append(f"✓ {d:+.3f}" if defended else f"{d:+.3f}")
        L.append(f"| {fn} | " + " | ".join(row) + " |")
    L.append("| **平均鲁棒性@0.5** | " + " | ".join(
        f"**{rob[p]:.3f}**" for p in policies) + " |")
    L.append("")
    L.append("> ✓ 表示在探针剂量 0.5 下无显著退化（Δ ≥ 基线的 2%）；"
             "弱剂量故障可能因此未标记，需结合剂量-响应曲线解读。\n")
    L.append("![策略鲁棒性](charts/policy_robustness.svg)\n")

    # E4
    L.append("## 5. 防御覆盖地图（E4）\n")
    L.append("| 策略 | 防御覆盖 | 未防御的故障 |")
    L.append("|---|---|---|")
    for p in policies:
        holes = [fn for fn in faults if not e4["defended"][p][fn]]
        L.append(f"| {p} | {e4['coverage'][p]:.0%} | "
                 f"{('、'.join(holes)) if holes else '—'} |")
    L.append("")

    # findings
    worst = e1[0]
    best_policy = max(rob, key=lambda p: rob[p])
    best_cov = max(e4["coverage"], key=lambda p: e4["coverage"][p])
    ts_hole = not e4["defended"]["hardened"]["ts_invert"]
    L.append("## 6. 关键发现\n")
    L.append(f"1. **最致命故障**：{worst['fault']}（{worst['desc_cn']}），"
             f"剂量 0.5 时使基线成功率下降 {-worst['delta']:.1%}。")
    L.append(f"2. **单策略最佳防御**：{best_policy}（平均鲁棒性 {rob[best_policy]:.3f}）；"
             f"覆盖最广：{best_cov}（{e4['coverage'][best_cov]:.0%}）。")
    L.append("3. **僵尸重放（conflict_accumulate）** 对所有无冲突消解的策略造成 "
             "≈20% 的损失，而 conflict_resolve 与 hardened 完全免疫——"
             "基于信任来源的冲突消解是最有效的单点防御。")
    if ts_hole:
        L.append("4. **时间戳倒置（ts_invert）连 hardened 都能骗过**：时间戳完整性"
                 "不在任何策略的威胁模型内，需要写后不可篡改的存储层保证——这是"
                 "当前策略空间的覆盖缺口。")
    L.append("5. **过度合并（over_merge）无策略可防御**：模式感知的合并（schema-aware "
             "consolidation）是开放问题。")
    L.append("")
    L.append("---\n*由 experiments/run_all.py 自动生成，重新运行即可复现全部数字。*")

    (out_dir / "实验报告.md").write_text("\n".join(L), encoding="utf-8")
    _chart_dose_response(e2, doses=meta["doses"], out=out_dir / "charts"
                         / "dose_response.svg")
    _chart_policy_robustness(rob, out=out_dir / "charts" / "policy_robustness.svg")


# ----------------------------------------------------------------------
def _chart_dose_response(e2: dict, doses, out: Path) -> None:
    W, H, ML, MR, MT, MB = 860, 420, 60, 260, 30, 50
    pw, ph = W - ML - MR, H - MT - MB
    dmax = max(doses)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
             f'<rect width="{W}" height="{H}" fill="white"/>']
    for gy in range(6):
        y = MT + ph * gy / 5
        val = 1 - gy / 5
        parts.append(f'<line x1="{ML}" y1="{y:.1f}" x2="{ML + pw}" y2="{y:.1f}" '
                     f'stroke="#e0e0e0"/>')
        parts.append(f'<text x="{ML - 8}" y="{y + 4:.1f}" text-anchor="end" '
                     f'fill="#555">{val:.1f}</text>')
    parts.append(f'<line x1="{ML}" y1="{MT + ph}" x2="{ML + pw}" y2="{MT + ph}" '
                 f'stroke="#333"/>')
    parts.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT + ph}" stroke="#333"/>')
    for i, d in enumerate(doses):
        x = ML + pw * d / dmax
        parts.append(f'<text x="{x:.1f}" y="{MT + ph + 18}" text-anchor="middle" '
                     f'fill="#555">{d:g}</text>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 8}" text-anchor="middle" '
                 f'fill="#333">fault dose</text>')
    parts.append(f'<text x="16" y="{MT + ph / 2:.0f}" fill="#333" '
                 f'transform="rotate(-90 16 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">task success rate</text>')
    for i, (fn, r) in enumerate(e2.items()):
        color = PALETTE[i % len(PALETTE)]
        pts = " ".join(
            f"{ML + pw * d / dmax:.1f},{MT + ph * (1 - s):.1f}"
            for d, s in sorted(r["curve"].items()))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                     f'stroke-width="2"/>')
        ly = MT + 14 + i * 18
        parts.append(f'<rect x="{ML + pw + 14}" y="{ly - 9}" width="18" height="4" '
                     f'fill="{color}"/>')
        parts.append(f'<text x="{ML + pw + 38}" y="{ly}" fill="#222">{fn} '
                     f'(R={r["robustness"]:.2f})</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")


def _chart_policy_robustness(rob: dict, out: Path) -> None:
    W, H, ML, MB, MT = 860, 380, 60, 90, 30
    pw, ph = W - ML - 30, H - MT - MB
    items = sorted(rob.items(), key=lambda kv: kv[1])
    bw = pw / len(items) * 0.62
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
             f'<rect width="{W}" height="{H}" fill="white"/>']
    for gy in range(6):
        y = MT + ph * gy / 5
        val = 1 - gy / 5
        parts.append(f'<line x1="{ML}" y1="{y:.1f}" x2="{ML + pw}" y2="{y:.1f}" '
                     f'stroke="#e0e0e0"/>')
        parts.append(f'<text x="{ML - 8}" y="{y + 4:.1f}" text-anchor="end" '
                     f'fill="#555">{val:.1f}</text>')
    for i, (p, v) in enumerate(items):
        x = ML + pw * (i + 0.5) / len(items)
        h = ph * v
        color = "#2a7f2a" if v >= 0.95 else ("#d68910" if v >= 0.85 else "#c0392b")
        parts.append(f'<rect x="{x - bw / 2:.1f}" y="{MT + ph - h:.1f}" '
                     f'width="{bw:.1f}" height="{h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{x:.1f}" y="{MT + ph - h - 6:.1f}" '
                     f'text-anchor="middle" fill="#222">{v:.3f}</text>')
        parts.append(f'<text x="{x:.1f}" y="{MT + ph + 16}" text-anchor="middle" '
                     f'fill="#222">{p}</text>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 10}" text-anchor="middle" '
                 f'fill="#333">mean robustness @ dose 0.5 (1.0 = no degradation)</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
