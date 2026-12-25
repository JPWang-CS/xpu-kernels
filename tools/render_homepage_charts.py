"""Render each operator with the same Matplotlib style and verified benchmark data."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from render_native_comparisons import load, mhc_records
from render_rms_norm import measurements

ASSETS = ROOT / "docs/assets"
MANIFEST = ASSETS / "performance-chart-data.json"
COLORS = {"native": "#94A3B8", "optimized": "#0D9488", "gpu": "#2563EB"}
STYLE = {"columns": 2, "width_inches": 14, "panel_height_inches": 2.6,
         "panel_gap_inches": 1.0, "header_inches": 1.95, "footer_inches": .5,
         "dpi": 160, "background": "#FAFCFE",
         "text": "#0F172A", "muted": "#64748B", "grid": "#E2E8F0",
         "title_size": 24, "panel_title_size": 14, "label_size": 12.5,
         "value_decimals": 2, "bar_width": 0.60, "colors": COLORS}


def _positive_finite(value, field):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be positive and finite")
    return value


def moe_measurements():
    path = ROOT / "results/benchmarks/moe-fixed-capacity-historical.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 5:
        raise ValueError("MoE historical chart requires five cases")
    required_scope = {
        "record_kind": "historical_model_device_interval",
        "operator_group": "fixed_capacity_moe",
        "hardware": "2 x Ascend 910B3",
        "timing_scope": "whole_model_device_business_span_slowest_rank",
        "comparison_scope": "historical combined deployment; not independent kernel timing or migrated JIT measurement",
        "precision_21": "NOT_RUN",
        "suite_precision": "UNRESOLVED_S7_TOKEN_MISMATCH",
        "formal_windows_per_arm": 1,
    }
    cases = []
    seen = set()
    for row in rows:
        for key, expected in required_scope.items():
            if row.get(key) != expected:
                raise ValueError(f"invalid MoE {key}: {row.get(key)!r}")
        case = row.get("case")
        if not isinstance(case, str) or not case or case in seen:
            raise ValueError("MoE cases must be unique non-empty strings")
        seen.add(case)
        if row.get("dtype") != "bfloat16" or row.get("execution_mode") != "FULL_DECODE_ONLY":
            raise ValueError("unexpected MoE dtype or execution mode")
        if row.get("model") != "Pangu 92B" or row.get("expert_weight_dtype") != "int8":
            raise ValueError("unexpected MoE model or expert weight dtype")
        if row.get("hidden_shape") != [16, 2560] or row.get("top_k") != 8:
            raise ValueError("unexpected MoE hidden shape or top_k")
        if row.get("concurrency") != 1 or row.get("parallelism") != {"tp": 2, "dp": 1, "ep": 2, "mtp": 3}:
            raise ValueError("unexpected MoE workload scope")
        if not isinstance(row.get("input_tokens"), int) or not isinstance(row.get("output_tokens"), int):
            raise ValueError("MoE token counts must be integers")
        baseline = _positive_finite(row.get("baseline_us"), "baseline_us") / 1_000_000
        candidate = _positive_finite(row.get("candidate_us"), "candidate_us") / 1_000_000
        cases.append({"case": case, "case_label": f"输入 {row['input_tokens']} · 输出 {row['output_tokens']}",
                      "seconds": [baseline, candidate]})
    selected = [case for case in ("S3", "S6", "S8", "S9") if case in seen]
    if len(selected) != 4:
        raise ValueError("MoE chart requires S3, S6, S8 and S9")
    return [next(item for item in cases if item["case"] == case) for case in selected]


def featured_chart(entries):
    panels = []
    for entry in entries:
        if entry.get("featured"):
            data = entry["result"]
            shape = "×".join(map(str, entry["shape"]))
            panels.append({"case_label": entry["title"], "shape_label": shape,
                           "scope": data["timing"], "winner": data["winner"],
                           "latency_us": data["latency_us"]})
    if not panels:
        return None
    return {"id": "featured", "title": "Ascend 950DT · BF16", "layout": "horizontal-v1",
            "method": "   /   ".join(dict.fromkeys(p["scope"] for p in panels)),
            "series": [{"label": "原生基线", "color": COLORS["native"]},
                       {"label": "最优实现", "color": COLORS["optimized"]}],
            "cases": panels}


def chart_data():
    mhc, _ = mhc_records()
    gpu = load("mhc-post-backward-gpu-ncu.jsonl", "Nsight Compute gpu__time_duration.sum", "mhc_post_backward")
    series = [(mhc, "native", "NPU 950DT（原生）", COLORS["native"]),
              (mhc, "optimized", "NPU 950DT（优化）", COLORS["optimized"]),
              (gpu, "tilelang", "GPU L20X（TileLang）", COLORS["gpu"])]
    cases = []
    for shape in ((2048, 4, 2560), (2048, 4, 6144), (8192, 4, 6144), (32768, 4, 6144)):
        rows = [index[(shape, "bfloat16", impl)] for index, impl, _, _ in series]
        if any(r["correctness"]["status"] != "PASS" for r in rows):
            raise ValueError("unverified mHC chart data")
        values = [r.get("latency_us_median", r.get("latency_ms_median", 0) * 1000) for r in rows]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("invalid latency")
        cases.append({"shape": list(shape), "latency_us": values})
    shared = {"dtype": "bfloat16", "metric": "absolute_latency_us", "lower_is_better": True}
    charts = [{**shared, "id": "mhc", "title": "mHC Post Backward", "method": "BF16 · Kernel time · μs",
               "series": [{"implementation": impl, "label": label, "color": color} for _, impl, label, color in series],
               "cases": cases},
              {**shared, "id": "rmsnorm", "title": "RMSNorm", "method": "BF16 · Kernel time · μs",
               "series": [{"implementation": "native", "label": "NPU 950DT（原生）", "color": COLORS["native"]},
                          {"implementation": "optimized", "label": "NPU 950DT（优化）", "color": COLORS["optimized"]}],
               "cases": measurements()},
              {"dtype": "bfloat16", "metric": "absolute_latency_s", "lower_is_better": True,
               "id": "moe", "title": "MoE · 固定容量路径",
               "method": "Pangu 92B · 2×910B3 · 历史整网设备区间 · s · n=1",
               "note": "固定容量通信 + 三段融合内核 + 独立 EP + 图适配",
               "footer": "各面板独立刻度 · s/次 · 越低越快", "value_key": "seconds", "unit": "s",
               "series": [{"implementation": "native", "label": "原生路径", "color": COLORS["native"]},
                          {"implementation": "optimized", "label": "组合路径", "color": COLORS["optimized"]}],
               "cases": moe_measurements()}]
    from homepage_catalog import catalog, homepage_entries
    entries, _ = catalog()
    entries = homepage_entries(entries)
    featured = featured_chart(entries)
    if featured:
        charts.append(featured)
    sources = ["mhc-post-backward-msprof.jsonl", "mhc-post-backward-gpu-ncu.jsonl",
               "rms_norm-msprof.jsonl", "moe-fixed-capacity-historical.jsonl"]
    sources.extend(e["source"] for e in entries if "result" in e)
    return {"schema_version": 6, "style": STYLE, "speedups": speedup_map(entries),
            "sources": ["results/benchmarks/" + name for name in dict.fromkeys(sources)], "charts": charts}


def speedup_map(entries):
    from homepage_catalog import input_dtype
    points = []
    for entry in entries:
        if "result" not in entry:
            continue
        base, xpu = entry["result"]["latency_us"]
        shape = entry.get("workload") or "×".join(map(str, entry["shape"]))
        points.append(dict(api=entry["api"], title=entry["title"], shape=shape,
                           dtype=input_dtype(entry), category=entry["category"],
                           baseline=entry.get("baseline_label", "CANN"),
                           base_us=base, xpu_us=xpu, source=entry["source"]))
    return sorted(points, key=lambda p: p["base_us"])


def plot_speedups(plt, points):
    """Keep the measured coordinates fixed while the inspector cycles through cases."""
    from PIL import Image
    from matplotlib import patheffects
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from matplotlib.ticker import NullLocator
    import numpy as np

    bg, plot_bg, footer_bg = "#071324", "#0A1A30", "#0C1E36"
    border, grid_color = "#1B3452", "#162C46"
    white, secondary, muted = "#F0F6FF", "#C3D4EA", "#8CA5C4"
    cyan, purple = "#3EE8DC", "#B69AFF"

    fig_w, fig_h = 14.0, 6.8
    aspect = fig_w / fig_h
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100, facecolor=bg)
    ax = fig.add_axes([.072, .252, .892, .600], facecolor=plot_bg)
    ax.set(xscale="log", yscale="log")

    xs = [p["base_us"] for p in points]
    ratios = [p["base_us"] / p["xpu_us"] for p in points]
    x_min = min(14.0, min(xs) * .65)
    x_max = max(8500.0, max(xs) * 1.45)
    y_min = min(.75, min(ratios) * .78)
    y_max = max(20.0, max(ratios) * 1.42)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    x_ticks = [m * (10 ** exp) for exp in range(-1, 7) for m in (1, 2, 5)
               if x_min * 1.12 <= m * (10 ** exp) <= x_max * .94]
    y_ticks = [2 ** k for k in range(-3, 9) if y_min * 1.06 <= 2 ** k <= y_max * .94]
    if 1 not in y_ticks:
        y_ticks = sorted(y_ticks + [1])
    ax.set_xticks(x_ticks, [f"{int(v):,}" if v >= 1000 else (f"{int(v)}" if v >= 1 else f"{v:g}") for v in x_ticks])
    ax.set_yticks(y_ticks, [f"{int(v)}×" if v >= 1 else f"{v:g}×" for v in y_ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(colors=muted, labelsize=12, length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border)
        spine.set_linewidth(1.0)
    ax.set_axisbelow(True)
    ax.grid(True, color=grid_color, linewidth=.85, zorder=0)
    ax.axhline(1.0, color="#6A88A8", ls=(0, (6, 5)), lw=1.25, zorder=1)
    ax.text(x_max * .95, 1.03, "1× 基线", color="#7D9BB9", fontsize=10,
            ha="right", va="bottom", zorder=1)

    fig.text(.036, .935, "算子性能对比", fontsize=21, color=white, weight="bold", va="center")
    fig.text(.217, .932, "Ascend 950DT · msprof · 双对数坐标", fontsize=11.5, color=muted, va="center")
    for pill_x, color, marker, name in ((.734, cyan, "o", "算子优化"), (.856, purple, "D", "融合算子")):
        fig.add_artist(FancyBboxPatch(
            (pill_x, .900), .108, .056,
            boxstyle="round,pad=0,rounding_size=0.006", mutation_aspect=aspect,
            transform=fig.transFigure, facecolor="#0D2038", edgecolor=border, linewidth=1.0
        ))
        fig.add_artist(plt.Line2D(
            [pill_x + .019], [.928], transform=fig.transFigure,
            marker=marker, ms=8.5 if marker == "o" else 7.5, color=color, ls="none"
        ))
        fig.text(pill_x + .035, .928, name, va="center", fontsize=12.5, color=white)

    fig.text(.072, .864, "加速比", fontsize=11.5, color=secondary, weight="bold", ha="left", va="bottom")
    fig.text(.518, .180, "基线耗时 (μs)", fontsize=11.5, color=secondary, weight="bold", ha="center", va="center")

    point_styles = []
    for p, ratio in zip(points, ratios):
        is_fusion = p["category"] == "fusion"
        color, marker = (purple, "D") if is_fusion else (cyan, "o")
        point_styles.append((is_fusion, color, marker))
        ax.scatter(p["base_us"], ratio, s=360, c=color, alpha=.14, linewidth=0, zorder=3)
        ax.scatter(p["base_us"], ratio, marker=marker, s=76 if is_fusion else 92,
                   c=color, edgecolors=plot_bg, linewidths=1.0, zorder=4)

    fig.add_artist(FancyBboxPatch(
        (.036, .024), .928, .120,
        boxstyle="round,pad=0,rounding_size=0.008", mutation_aspect=aspect,
        transform=fig.transFigure, facecolor=footer_bg, edgecolor="#1E3A5C", linewidth=1.1
    ))
    for div_x in (.515, .846):
        fig.add_artist(plt.Line2D(
            [div_x, div_x], [.042, .126], transform=fig.transFigure,
            color="#1E3A5C", linewidth=1.0
        ))
    arrow_txt = fig.text(.703, .058, "→", size=14.5, va="center", ha="center", color=muted)
    xpu_lbl = fig.text(.824, .108, "xpu-kernels", size=10.5, va="center", ha="right", color=muted)
    gain_lbl = fig.text(.948, .108, "加速比", size=10.5, va="center", ha="right", color=muted)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    plot_box = ax.get_window_extent(renderer)
    p_left, p_bottom, p_right, p_top = plot_box.x0, plot_box.y0, plot_box.x1, plot_box.y1
    coords = [ax.transData.transform((p["base_us"], r)) for p, r in zip(points, ratios)]
    y_parity = ax.transData.transform((x_min, 1.0))[1]

    label_sizes = []
    for p in points:
        probe = fig.text(.5, .5, p["title"], fontsize=12.5, weight="bold")
        bb = probe.get_window_extent(renderer)
        label_sizes.append((bb.width + 6, bb.height + 4))
        probe.remove()

    crowd_order = sorted(
        range(len(points)),
        key=lambda i: sum(
            1.0 / (1.0 + ((coords[i][0] - coords[k][0]) ** 2 + (coords[i][1] - coords[k][1]) ** 2) / 2400.0)
            for k in range(len(points)) if k != i
        ),
        reverse=True,
    )
    pt_scale = fig.dpi / 72.0
    placed_boxes = []
    placed_offsets = {}
    for i in crowd_order:
        px, py = coords[i]
        lw, lh = label_sizes[i]
        pref = -1 if px > p_left + (p_right - p_left) * .62 else 1
        best, best_cost = None, float("inf")
        for dy_pt in (0, 18, -18, 34, -34, 52, -52, 70, -70):
            for dx_pt in (13, 22, 34, 48):
                for direction in (pref, -pref):
                    ax_px = px + direction * dx_pt * pt_scale
                    ay_px = py + dy_pt * pt_scale
                    bx0 = ax_px - 2 if direction == 1 else ax_px - lw + 2
                    bx1 = bx0 + lw
                    by0 = ay_px - lh / 2.0
                    by1 = ay_px + lh / 2.0
                    cost = math.hypot(dx_pt - 13, dy_pt * 1.15) + (8.0 if direction != pref else 0.0)
                    if bx0 < p_left + 8:
                        cost += 2e6 + (p_left + 8 - bx0) * 1000
                    if bx1 > p_right - 8:
                        cost += 2e6 + (bx1 - (p_right - 8)) * 1000
                    if by0 < p_bottom + 8:
                        cost += 2e6 + (p_bottom + 8 - by0) * 1000
                    if by1 > p_top - 8:
                        cost += 2e6 + (by1 - (p_top - 8)) * 1000
                    if by0 < y_parity + 4 and by1 > y_parity - 4:
                        cost += 16.0
                    for qx, qy in coords:
                        cx = max(bx0 - 4, min(qx, bx1 + 4))
                        cy = max(by0 - 3, min(qy, by1 + 3))
                        d2 = (qx - cx) ** 2 + (qy - cy) ** 2
                        if d2 < 196.0:
                            cost += 8e5 + (196.0 - d2) * 500
                    for obx0, oby0, obx1, oby1 in placed_boxes:
                        ox = min(bx1 + 5, obx1) - max(bx0 - 5, obx0)
                        oy = min(by1 + 3, oby1) - max(by0 - 3, oby0)
                        if ox > 0 and oy > 0:
                            cost += 2e6 + ox * oy * 600
                    if cost < best_cost:
                        best_cost = cost
                        best = (direction * dx_pt, dy_pt, direction, ax_px, ay_px, (bx0, by0, bx1, by1))
        placed_offsets[i] = best
        placed_boxes.append(best[5])

    halo = [patheffects.withStroke(linewidth=3.5, foreground=plot_bg)]
    labels = []
    for i, (p, ratio) in enumerate(zip(points, ratios)):
        dx_pt, dy_pt, direction, ax_px, ay_px, _ = placed_offsets[i]
        px, py = coords[i]
        _, color, _ = point_styles[i]
        dist = math.hypot(ax_px - px, ay_px - py)
        if dist > 20.0:
            ux, uy = (ax_px - px) / dist, (ay_px - py) / dist
            sx, sy = ax.transData.inverted().transform((px + ux * 9.0, py + uy * 9.0))
            ex, ey = ax.transData.inverted().transform((ax_px - direction * 3.0, ay_px))
            ax.plot([sx, ex], [sy, ey], color=color, alpha=.42, lw=.9, zorder=2)
        labels.append(ax.annotate(
            p["title"], (p["base_us"], ratio), xytext=(dx_pt, dy_pt),
            textcoords="offset points", animated=True, fontsize=12.5,
            va="center", ha="left" if direction == 1 else "right",
            path_effects=halo, zorder=6
        ))

    ring, = ax.plot([], [], "o", mfc="none", mew=1.8, zorder=5, animated=True)
    guide, = ax.plot([], [], lw=1.0, ls=(0, (3, 4)), alpha=.48, zorder=2, animated=True)
    progress = Rectangle((.044, .024), 0, .0045, transform=fig.transFigure, lw=0, animated=True)
    fig.add_artist(progress)
    cat_dot = plt.Line2D([.056], [.084], transform=fig.transFigure, marker="o", ms=9, ls="none", animated=True)
    fig.add_artist(cat_dot)

    def field(x, y, size, color=white, **kw):
        return fig.text(x, y, "", size=size, va="center", color=color, animated=True, **kw)

    title_txt = field(.074, .104, 16, weight="bold")
    meta_txt = field(.074, .058, 11.5, color=muted)
    base_lbl = field(.675, .108, 10.5, ha="right", color=muted)
    base_val = field(.675, .058, 15.5, ha="right", color=secondary, weight="bold")
    xpu_val = field(.824, .058, 15.5, ha="right", weight="bold")
    gain_val = field(.948, .058, 21, ha="right", weight="bold")

    fig.canvas.draw()
    canvas = fig.canvas.copy_from_bbox(fig.bbox)
    renderer = fig.canvas.get_renderer()
    frames, delays = [], []
    for i, (p, ratio) in enumerate(zip(points, ratios)):
        is_fusion, color, marker = point_styles[i]
        cat_name = "融合算子" if is_fusion else "算子优化"
        ring.set_data([p["base_us"]], [ratio])
        ring.set_color(color)
        guide.set_data([x_min, p["base_us"], p["base_us"]], [ratio, ratio, y_min])
        guide.set_color(color)
        progress.set_width(.912 * (i + 1) / len(points))
        progress.set_facecolor(color)
        cat_dot.set_marker(marker)
        cat_dot.set_markersize(8.5 if is_fusion else 9.5)
        cat_dot.set_color(color)
        for j, label in enumerate(labels):
            label.set_color(color if i == j else "#D4E3F5")
            label.set_weight("bold" if i == j else "normal")
        title_txt.set_text(p["title"])
        meta_txt.set_text(f"{cat_name}  ·  {p['dtype']}  ·  {p['shape']}")
        base_lbl.set_text("基线耗时")
        base_val.set_text(f"{p['base_us']:.2f} μs")
        xpu_val.set_text(f"{p['xpu_us']:.2f} μs")
        gain_val.set_text(f"{ratio:.2f}×")
        gain_val.set_color(color)
        for left, right in (
            (title_txt, base_lbl), (base_lbl, xpu_lbl), (xpu_lbl, gain_lbl),
            (meta_txt, base_val), (base_val, arrow_txt), (arrow_txt, xpu_val), (xpu_val, gain_val),
        ):
            if left.get_window_extent(renderer).x1 >= right.get_window_extent(renderer).x0:
                raise ValueError(f"speedup footer overlap: {p['api']}")
        for size, alpha, delay in [(17, .95, 100), (21, .78, 100), (25, .45, 100), (21, .78, 100), (18, 1, 2000)]:
            fig.canvas.restore_region(canvas)
            ring.set_markersize(size)
            ring.set_alpha(alpha)
            for artist in (guide, ring, *labels, cat_dot, title_txt, meta_txt,
                           base_lbl, base_val, xpu_val, gain_val, progress):
                fig.draw_artist(artist)
            frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
            if not frames:
                palette = frame.quantize(256)
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
            delays.append(delay)
    frames[0].save(ASSETS / "benchmark-speedups.gif", save_all=True, append_images=frames[1:],
                   optimize=False, loop=0, duration=delays, disposal=1,
                   comment=json.dumps(points, sort_keys=True).encode())
    plt.close(fig)


def plot_featured(plt, chart, style):
    """Zero-based bars on a separate scale per operator."""
    count = len(chart["cases"])
    fig = plt.figure(figsize=(7 * count, 2.95), dpi=style["dpi"], facecolor="#081528")
    for i, case in enumerate(chart["cases"]):
        ax = fig.add_axes([(i + .048) / count, .09, .904 / count, .84])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        native, optimized = case["latency_us"]
        accent = ("#42E7DD", "#AC99FF")[i % 2]
        ax.text(.01, .87, case["case_label"], color="white", weight="bold", size=18)
        ax.text(.01, .71, case["shape_label"] + "   /   BF16", color="#A9BCD4", size=12)
        ax.text(.985, .805, f"{native/optimized:.2f}×", color=accent, size=24,
                weight="bold", ha="right")
        for y, label, value, color in ((.46, "Native", native, "#7892B0"),
                                       (.19, "XPU", optimized, accent)):
            ax.text(.01, y, label, va="center", color="#DAE6F5", size=13)
            ax.barh(y, .57, left=.18, height=.115, color="#162D46")
            ax.barh(y, .57 * value / max(native, optimized), left=.18, height=.115, color=color)
            ax.text(.985, y, f"{value:.2f} μs", color="white", size=13, va="center", ha="right")
    fig.savefig(ASSETS / "benchmark-featured.png", dpi=style["dpi"], facecolor=fig.get_facecolor(),
                metadata={"BenchmarkData": json.dumps({"style": style, "chart": chart},
                                                      ensure_ascii=False, sort_keys=True)})
    plt.close(fig)


def plot(data, font_path=None):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    if font_path is None and Path("C:/Windows/Fonts/msyh.ttc").is_file():
        font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path:
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        family = next((f.name for f in font_manager.fontManager.ttflist if f.name in
                       ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei")), None)
        if family is None:
            raise RuntimeError("provide an installed Chinese font using --font")
    style = data["style"]
    plt.rcParams.update({"font.family": [family, "DejaVu Sans"], "font.size": style["label_size"],
                         "axes.unicode_minus": False})
    if data["speedups"]:
        plot_speedups(plt, data["speedups"])
    for chart in data["charts"]:
        if chart["id"] == "featured":
            plot_featured(plt, chart, style)
            continue
        header_inches = style["header_inches"] + (0.35 if chart.get("note") else 0)
        columns = min(style["columns"], len(chart["cases"]))
        rows = math.ceil(len(chart["cases"]) / columns)
        height = (header_inches + style["footer_inches"]
                  + rows * style["panel_height_inches"] + (rows-1)*style["panel_gap_inches"])
        fig, axes = plt.subplots(rows, columns, squeeze=False,
                                 figsize=(style["width_inches"], height), dpi=style["dpi"],
                                 facecolor=style["background"])
        fig.subplots_adjust(left=.075, right=.975, top=1-header_inches/height,
                            bottom=style["footer_inches"]/height, wspace=.22,
                            hspace=style["panel_gap_inches"]/style["panel_height_inches"])
        fig.text(.075, 1-.43/height, chart["title"], fontsize=style["title_size"],
                 fontweight="bold", color=style["text"])
        fig.text(.075, 1-.81/height, chart["method"], color=style["muted"])
        handles = [Patch(facecolor=s["color"], label=s["label"]) for s in chart["series"]]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.066, 1-.99/height),
                   ncol=3, frameon=False, handlelength=1.0, columnspacing=1.8)
        for ax, case in zip(axes.flat, chart["cases"]):
            ax.set_facecolor(style["background"])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=style["grid"], linewidth=.7)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#CBD5E1")
            ax.tick_params(axis="both", length=0, labelcolor=style["muted"])
            value_key = chart.get("value_key", "latency_us")
            values = case[value_key]
            bars = ax.bar(range(len(chart["series"])), values, width=style["bar_width"],
                          color=[s["color"] for s in chart["series"]], zorder=3)
            ax.set_ylim(0, max(values)*1.26)
            ax.set_xticks([])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.set_ylabel(chart.get("unit", "μs"), color=style["muted"])
            case_label = case.get("case_label")
            if case_label is None:
                case_label = " × ".join(map(str, case["shape"]))
            ax.set_title(case_label, loc="left", pad=12,
                         fontsize=style["panel_title_size"], color=style["text"])
            for bar, value in zip(bars, values):
                if bar.get_height() != value:
                    raise ValueError("bar geometry differs from benchmark data")
                ax.annotate(f"{value:.{style['value_decimals']}f}",
                            (bar.get_x()+bar.get_width()/2, value), xytext=(0,5),
                            textcoords="offset points", ha="center", va="bottom", color=style["text"])
        for ax in list(axes.flat)[len(chart["cases"]):]:
            ax.set_visible(False)
        fig.text(.075, .13/height, chart.get("footer", "各面板独立刻度 · μs/次 · 越低越快"),
                 fontsize=11, color=style["muted"])
        if chart.get("note"):
            fig.text(.075, 1-1.58/height, chart["note"], fontsize=10.5, color=style["muted"])
        fig.savefig(ASSETS / f"benchmark-{chart['id']}.png", dpi=style["dpi"],
                    facecolor=fig.get_facecolor(), metadata={"Software": "xpu-kernels shared Matplotlib renderer",
                    "BenchmarkData": json.dumps({"style": style, "chart": chart}, ensure_ascii=False, sort_keys=True)})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    data = chart_data()
    if args.check:
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != data:
            raise SystemExit("chart data no longer matches measurements")
        from PIL import Image
        if data["speedups"]:
            with Image.open(ASSETS / "benchmark-speedups.gif") as gif:
                if (gif.format != "GIF" or gif.info.get("loop") != 0
                        or json.loads(gif.info.get("comment", b"null")) != data["speedups"]
                        or gif.n_frames != 5 * len(data["speedups"])):
                    raise SystemExit("speedup animation does not match measured inputs")
        for chart in data["charts"]:
            with Image.open(ASSETS / f"benchmark-{chart['id']}.png") as saved:
                if saved.format != "PNG" or json.loads(saved.info.get("BenchmarkData", "null")) != {"style": STYLE, "chart": chart}:
                    raise SystemExit(f"saved {chart['id']} chart no longer matches data/style")
    else:
        plot(data, args.font)
        MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Rendered {len(data['charts'])} charts ({', '.join(chart['id'] for chart in data['charts'])}); "
          f"{sum(len(chart['cases']) for chart in data['charts'])} panels; data check PASS")


if __name__ == "__main__":
    main()
