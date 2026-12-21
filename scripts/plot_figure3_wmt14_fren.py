"""Generate figure3_wmt14_fren.png: WMT14 Fr->En Forensic Bottleneck Audit & v3 Parity Victory.

Reads verified training trajectories directly from disk:
  - artifacts/wmt14_fren_v2/stage2_v2_k7_s4_results.json
  - artifacts/wmt14_fren_v2/stage2_v2_k11_ema_results.json
  - artifacts/wmt14_fren_v2/stage2_v2_k8_s2_v2k_results.json
Renders a pure-stdlib vector SVG matching figure2.png's Georgia serif styling and
converts it to high-DPI `figure3_wmt14_fren.png` via rsvg-convert.
"""
import html
import json
import math
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_json(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def svg_star(cx, cy, r_outer, r_inner, fill, stroke="white", sw=1.1):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_outer if i % 2 == 0 else r_inner
        pts.append(f"{cx + r * math.cos(ang):.2f},{cy + r * math.sin(ang):.2f}")
    return f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def svg_text(x, y, text, size=10.5, fill="#1f2937", anchor="start", weight="normal", style="normal"):
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Georgia, serif" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">'
        f'{html.escape(text)}</text>'
    )


def extract_curve(data, preferred_keys):
    """Return list of (step_k, bleu) for intermediate N=512 checkpoints (steps <= 45k)."""
    pts = []
    for h in data.get("history", []):
        st = int(h["step"])
        if st > 45000:
            continue
        val = None
        for k in preferred_keys:
            m = h.get(k)
            if isinstance(m, dict) and "bleu" in m:
                val = float(m["bleu"])
                break
        if val is not None:
            pts.append((st / 1000.0, val))
    return pts


def main():
    k7 = load_json("artifacts/wmt14_fren_v2/stage2_v2_k7_s4_results.json")
    k11 = load_json("artifacts/wmt14_fren_v2/stage2_v2_k11_ema_results.json")
    k8 = load_json("artifacts/wmt14_fren_v2/stage2_v2_k8_s2_v2k_results.json")

    c_k7 = extract_curve(k7, ["soft_all", "soft_ema"])
    c_k11 = extract_curve(k11, ["hard_l0_soft", "soft_ema"])
    c_k8 = extract_curve(k8, ["soft_all", "hard_l0_soft"])

    # Verified final full N=3,003 points (CFG=0 from L40S final_evals; +CFG from MPS sweep)
    k7_f0 = 17.37
    k11_f0, k11_cfg = 20.96, 21.12
    k8_f0, k8_cfg = 21.25, 21.79

    W, H = 1080, 415
    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="white"/>',
    ]

    # ==================== PANEL (a): Oracle-Swap Bottleneck Waterfall ====================
    p1_x, p1_y, p1_w, p1_h = 18, 36, 488, 362
    el.append(svg_text(p1_x + p1_w / 2, 22, "(a) Forensic Oracle-Swap Audit on k7_s4 (step 60k, N = 256)", size=12.4, fill="#111827", anchor="middle", weight="bold"))
    el.append(f'<rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" rx="6" fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>')

    # Bar plot coordinates inside Panel (a)
    bx0 = p1_x + 132  # 0 BLEU
    bw_max = 240.0    # 100 BLEU -> 2.40 px per BLEU
    by_top = p1_y + 26
    by_bot = p1_y + 242

    for tick in (0, 25, 50, 75, 100):
        tx = bx0 + tick * (bw_max / 100.0)
        el.append(f'<line x1="{tx:.1f}" y1="{by_top - 6}" x2="{tx:.1f}" y2="{by_bot}" stroke="#e5e7eb" stroke-width="0.9" stroke-dasharray="3,2"/>')
        el.append(svg_text(tx, by_bot + 14, f"{tick}" if tick < 100 else "100 BLEU", size=9.2, fill="#6b7280", anchor="middle"))

    rows = [
        ("A1: S1 Oracle", 89.72, None, "#4b5563", "ceiling", None),
        ("A7: + Pred α", 89.55, 89.72, "#0f766e", "−0.17 ✓", None),
        ("A9: + Pred L6", 80.28, 89.72, "#2563eb", "−9.44", None),
        ("A5: + Pred L5", 48.04, 80.28, "#dc2626", "−32.24", "Cliff 1 (L5)"),
        ("A4: + L1–L4", 19.81, 48.04, "#d97706", "−28.23", "Cliff 2 (EMA)"),
        ("A3: Free-Run", 19.23, 19.81, "#6b7280", "−0.58 (L0 ok)", None),
    ]
    row_step = 35
    for idx, (label, val, prev, color, delta_txt, cliff_tag) in enumerate(rows):
        ry = by_top + idx * row_step
        bar_w = val * (bw_max / 100.0)
        lbl_col = "#991b1b" if "Cliff 1" in (cliff_tag or "") else "#92400e" if "Cliff 2" in (cliff_tag or "") else "#1f2937"
        el.append(svg_text(bx0 - 8, ry + 14, label, size=10.0, fill=lbl_col, anchor="end", weight="bold" if cliff_tag else "normal"))
        el.append(f'<rect x="{bx0:.1f}" y="{ry}" width="{bar_w:.1f}" height="20" rx="3" fill="{color}"/>')

        if cliff_tag and prev is not None:
            drop_w = (prev - val) * (bw_max / 100.0)
            drop_x = bx0 + bar_w
            drop_fill = "#fee2e2" if "Cliff 1" in cliff_tag else "#fef3c7"
            drop_stroke = "#ef4444" if "Cliff 1" in cliff_tag else "#f59e0b"
            el.append(f'<rect x="{drop_x:.1f}" y="{ry}" width="{drop_w:.1f}" height="20" rx="2" fill="{drop_fill}" stroke="{drop_stroke}" stroke-width="1" stroke-dasharray="3,2"/>')
            el.append(svg_text(bx0 + bar_w / 2, ry + 13.5, f"{val:.1f}", size=9.2, fill="white", anchor="middle", weight="bold"))
            el.append(svg_text(drop_x + drop_w / 2, ry + 13.5, delta_txt, size=9.0, fill=lbl_col, anchor="middle", weight="bold"))
            el.append(svg_text(drop_x + drop_w + 6, ry + 13.5, cliff_tag, size=9.2, fill=lbl_col, anchor="start", weight="bold"))
        else:
            el.append(svg_text(bx0 + bar_w + 5, ry + 13.5, f"{val:.2f}", size=9.5, fill="#111827", anchor="start", weight="bold"))
            el.append(svg_text(bx0 + bar_w + 42, ry + 13.5, delta_txt, size=9.0, fill="#0f766e" if "✓" in delta_txt else "#4b5563", anchor="start", style="italic"))

    # Bottom inset: OMP slot truncation strip
    ins_x, ins_y, ins_w, ins_h = p1_x + 14, p1_y + 270, p1_w - 28, 78
    el.append(f'<rect x="{ins_x}" y="{ins_y}" width="{ins_w}" height="{ins_h}" rx="5" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.1"/>')
    el.append(svg_text(ins_x + 12, ins_y + 18, "OMP Slot Truncation on k7_s4 (Why s = 4 Was Overkill):", size=10.0, fill="#92400e", anchor="start", weight="bold"))
    slots = [
        ("s = 1: 13.44", "base slot", "#ffffff", "#d97706", "#374151"),
        ("s = 2: 18.16", "+4.72 BLEU ★", "#ecfdf5", "#0f766e", "#065f46"),
        ("s = 3: 19.13", "+0.97 BLEU", "#ffffff", "#9ca3af", "#4b5563"),
        ("s = 4: 19.23", "+0.10 (noise)", "#fef2f2", "#ef4444", "#991b1b"),
    ]
    sw = 98
    gap = 14
    sx0 = ins_x + 12
    for i, (top_t, bot_t, bg, st, tc) in enumerate(slots):
        sx = sx0 + i * (sw + gap)
        el.append(f'<rect x="{sx}" y="{ins_y + 28}" width="{sw}" height="38" rx="4" fill="{bg}" stroke="{st}" stroke-width="1.1"/>')
        el.append(svg_text(sx + sw / 2, ins_y + 44, top_t, size=9.5, fill="#111827", anchor="middle", weight="bold"))
        el.append(svg_text(sx + sw / 2, ins_y + 58, bot_t, size=8.6, fill=tc, anchor="middle", weight="bold" if i in (1, 3) else "normal"))
        if i < 3:
            el.append(svg_text(sx + sw + gap / 2, ins_y + 50, "→", size=11.0, fill="#b45309", anchor="middle", weight="bold"))

    # ==================== PANEL (b): Training Trajectory & Final N=3,003 Victory ====================
    p2_x, p2_y, p2_w, p2_h = 562, 42, 496, 302
    el.append(svg_text(p2_x + p2_w / 2, 22, "(b) WMT14 Fr→En Learning Curves & Full N = 3,003 Showdown", size=12.4, fill="#111827", anchor="middle", weight="bold"))
    el.append(f'<rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" fill="white" stroke="#374151" stroke-width="1.1"/>')

    # x-axis: 0k..45k (N=512 curve) then a dashed divider at 47.2k, then 50k (N=3,003 CFG=0) and 55k (+CFG=0.25)
    xmin, xmax = 3.0, 58.2
    ymin, ymax = 5.0, 24.8

    def map2(xk, yv):
        px = p2_x + (xk - xmin) / (xmax - xmin) * p2_w
        py = p2_y + p2_h - (yv - ymin) / (ymax - ymin) * p2_h
        return px, py

    # Shaded final N=3,003 zone on right
    div_x, _ = map2(47.2, ymin)
    el.append(f'<rect x="{div_x:.1f}" y="{p2_y + 1}" width="{p2_x + p2_w - div_x - 1:.1f}" height="{p2_h - 2}" fill="#f0fdf4" opacity="0.65"/>')
    el.append(f'<line x1="{div_x:.1f}" y1="{p2_y}" x2="{div_x:.1f}" y2="{p2_y + p2_h}" stroke="#0f766e" stroke-width="1.0" stroke-dasharray="4,3"/>')
    el.append(svg_text((div_x + p2_x + p2_w) / 2, p2_y + 15, "Full N=3,003", size=9.2, fill="#065f46", anchor="middle", weight="bold"))

    # Horizontal gridlines + Y ticks
    for ytick in (6, 10, 14, 18, 22):
        _, py = map2(xmin, ytick)
        el.append(f'<line x1="{p2_x}" y1="{py:.1f}" x2="{p2_x + p2_w}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="0.9"/>')
        el.append(svg_text(p2_x - 8, py + 3.5, f"{ytick}", size=9.6, fill="#374151", anchor="end"))
    el.append(f'<text x="{p2_x - 36}" y="{p2_y + p2_h / 2}" font-family="Georgia, serif" font-size="10.8" fill="#111827" text-anchor="middle" font-weight="bold" transform="rotate(-90 {p2_x - 36} {p2_y + p2_h / 2})">newstest2014 Cased BLEU ↑</text>')

    # X ticks
    xticks = [(5, "5k"), (15, "15k"), (25, "25k"), (35, "35k"), (45, "45k"), (50.2, "50k"), (55.2, "+CFG")]
    for xk, xlbl in xticks:
        px, _ = map2(xk, ymin)
        el.append(f'<line x1="{px:.1f}" y1="{p2_y}" x2="{px:.1f}" y2="{p2_y + p2_h}" stroke="#f3f4f6" stroke-width="0.8"/>')
        el.append(svg_text(px, p2_y + p2_h + 15, xlbl, size=9.4, fill="#065f46" if xk >= 50 else "#374151", anchor="middle", weight="bold" if xk >= 50 else "normal"))
    el.append(svg_text(p2_x + p2_w * 0.42, p2_y + p2_h + 34, "Stage 2 Training Steps (N = 512 dev slice)", size=10.3, fill="#111827", anchor="middle", weight="bold"))
    el.append(svg_text(p2_x + p2_w * 0.89, p2_y + p2_h + 34, "Final Eval", size=10.3, fill="#065f46", anchor="middle", weight="bold"))

    # Plot curves (steps 5k..45k)
    def draw_curve(pts, color, dash="", width=2.2):
        coords = " ".join(f"{map2(x, y)[0]:.1f},{map2(x, y)[1]:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        el.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}"{da}/>')
        for x, y in pts:
            px, py = map2(x, y)
            el.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{color}" stroke="white" stroke-width="0.9"/>')

    draw_curve(c_k7, "#d97706", dash="5,3", width=2.0)
    draw_curve(c_k11, "#2563eb", dash="", width=2.1)
    draw_curve(c_k8, "#0f766e", dash="", width=2.5)

    # Final N=3,003 markers at x=50.2 (CFG=0) and x=55.2 (+CFG)
    x50, xcfg = 50.2, 55.2
    # k7_s4 final (60k, hardL0+soft)
    p7x, p7y = map2(x50, k7_f0)
    el.append(f'<circle cx="{p7x:.1f}" cy="{p7y:.1f}" r="4.8" fill="#d97706" stroke="white" stroke-width="1.1"/>')
    el.append(svg_text(p7x + 7, p7y + 4, "17.37", size=9.2, fill="#92400e", anchor="start", weight="bold"))

    # k11_ema final (50k) -> +CFG=0.25
    p11x, p11y = map2(x50, k11_f0)
    p11cx, p11cy = map2(xcfg, k11_cfg)
    el.append(f'<line x1="{p11x:.1f}" y1="{p11y:.1f}" x2="{p11cx:.1f}" y2="{p11cy:.1f}" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="3,2"/>')
    el.append(f'<circle cx="{p11x:.1f}" cy="{p11y:.1f}" r="4.8" fill="#2563eb" stroke="white" stroke-width="1.1"/>')
    el.append(f'<rect x="{p11cx - 4.5:.1f}" y="{p11cy - 4.5:.1f}" width="9" height="9" fill="#2563eb" stroke="white" stroke-width="1.1"/>')
    el.append(svg_text(p11x - 2, p11y + 15, "20.96", size=9.0, fill="#1d4ed8", anchor="middle", weight="bold"))
    el.append(svg_text(p11cx, p11cy + 16, "21.12", size=9.0, fill="#1d4ed8", anchor="middle", weight="bold"))

    # k8_s2_v2k final (50k) -> +CFG=0.25 (STAR WINNER)
    p8x, p8y = map2(x50, k8_f0)
    p8cx, p8cy = map2(xcfg, k8_cfg)
    el.append(f'<line x1="{p8x:.1f}" y1="{p8y:.1f}" x2="{p8cx:.1f}" y2="{p8cy:.1f}" stroke="#0f766e" stroke-width="2.0"/>')
    el.append(f'<circle cx="{p8x:.1f}" cy="{p8y:.1f}" r="5.0" fill="#0f766e" stroke="white" stroke-width="1.1"/>')
    el.append(svg_star(p8cx, p8cy, 8.2, 3.6, "#0f766e", "white", 1.1))
    el.append(svg_text(p8x, p8y - 10, "21.25", size=9.2, fill="#065f46", anchor="middle", weight="bold"))
    el.append(svg_text(p8cx - 2, p8cy - 11, "21.79 ★", size=9.8, fill="#065f46", anchor="middle", weight="bold"))

    # Clean Legend box inside Panel (b) bottom-right of curve area
    lg_x, lg_y, lg_w, lg_h = p2_x + 128, p2_y + 206, 260, 84
    el.append(f'<rect x="{lg_x}" y="{lg_y}" width="{lg_w}" height="{lg_h}" rx="5" fill="white" fill-opacity="0.94" stroke="#d1d5db" stroke-width="1"/>')

    el.append(f'<line x1="{lg_x + 10}" y1="{lg_y + 18}" x2="{lg_x + 32}" y2="{lg_y + 18}" stroke="#0f766e" stroke-width="2.5"/>')
    el.append(svg_star(lg_x + 21, lg_y + 18, 5.2, 2.3, "#0f766e", "white", 0.7))
    el.append(svg_text(lg_x + 40, lg_y + 21.5, "SNCM K=8 v3 (115M, 1.35×, 49.2 chrF)", size=9.1, fill="#065f46", weight="bold"))

    el.append(f'<line x1="{lg_x + 10}" y1="{lg_y + 42}" x2="{lg_x + 32}" y2="{lg_y + 42}" stroke="#2563eb" stroke-width="2.1"/>')
    el.append(f'<circle cx="{lg_x + 21}" cy="{lg_y + 42}" r="3.4" fill="#2563eb" stroke="white" stroke-width="0.8"/>')
    el.append(svg_text(lg_x + 40, lg_y + 45.5, "EMA K=11 base (120M, 1.00×, 47.8 chrF)", size=9.1, fill="#1d4ed8"))

    el.append(f'<line x1="{lg_x + 10}" y1="{lg_y + 66}" x2="{lg_x + 32}" y2="{lg_y + 66}" stroke="#d97706" stroke-width="2.0" stroke-dasharray="5,3"/>')
    el.append(f'<circle cx="{lg_x + 21}" cy="{lg_y + 66}" r="3.4" fill="#d97706" stroke="white" stroke-width="0.8"/>')
    el.append(svg_text(lg_x + 40, lg_y + 69.5, "SNCM K=7 v2 (139M, 1.49×, s=4)", size=9.1, fill="#92400e"))

    # Speedup & win callout pill top-left of Panel (b)
    el.append(f'<rect x="{p2_x + 10}" y="{p2_y + 10}" width="218" height="44" rx="5" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    el.append(svg_text(p2_x + 19, p2_y + 27, "v3 Fixes: +0.67 BLEU, +1.41 chrF++", size=9.4, fill="#065f46", weight="bold"))
    el.append(svg_text(p2_x + 19, p2_y + 43, "1.35× faster inf · 1.44× faster train", size=8.9, fill="#047857"))

    el.append("</svg>")
    svg_path = os.path.join(ROOT, "artifacts", "wmt14_fren_v2", "figure3_wmt14_fren.svg")
    png_path = os.path.join(ROOT, "paper", "figures", "figure3_wmt14_fren.png")
    with open(svg_path, "w") as f:
        f.write("\n".join(el))
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-z", "2.2", "-o", png_path, svg_path], check=True)
    print(f"Saved {png_path} ({os.path.getsize(png_path)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
