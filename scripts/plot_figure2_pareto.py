"""Generate figure2.png: Depth-vs-Sparsity Pareto Frontier & Asymmetric Slot Decoding.

Reads verified results directly from disk:
  - artifacts/track_a_omp_s2/latency_benchmark.json
  - artifacts/track_a_omp_s2/asym_slot_sampling.json
  - artifacts/track_c/c4_quality_audit.json
  - artifacts/track_a_omp_s2/stage2_*_results.json
Renders a pure-stdlib vector SVG and converts it to high-DPI `figure2.png` via rsvg-convert.
"""
import html
import json
import math
import os
import statistics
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


def svg_marker(kind, cx, cy, fill, r=5.4, stroke="white", sw=1.1):
    if kind == "o":
        return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "s":
        s = r * 1.65
        return f'<rect x="{cx - s/2:.2f}" y="{cy - s/2:.2f}" width="{s:.2f}" height="{s:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "D":
        d = r * 1.25
        pts = f"{cx:.2f},{cy-d:.2f} {cx+d:.2f},{cy:.2f} {cx:.2f},{cy+d:.2f} {cx-d:.2f},{cy:.2f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "^":
        d = r * 1.3
        pts = f"{cx:.2f},{cy-d:.2f} {cx+d:.2f},{cy+d*0.85:.2f} {cx-d:.2f},{cy+d*0.85:.2f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "v":
        d = r * 1.3
        pts = f"{cx:.2f},{cy+d:.2f} {cx+d:.2f},{cy-d*0.85:.2f} {cx-d:.2f},{cy-d*0.85:.2f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    if kind == "*":
        return svg_star(cx, cy, r * 1.65, r * 0.72, fill, stroke, sw)
    return svg_marker("o", cx, cy, fill, r, stroke, sw)


def svg_multiline(x, y, lines, size=10.5, fill="#1f2937", anchor="start", weight="normal", style="normal", lh=12.5):
    y0 = y - (len(lines) - 1) * lh / 2.0
    out = [
        f'<text x="{x:.2f}" y="{y0:.2f}" font-family="Georgia, serif" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">'
    ]
    for i, line in enumerate(lines):
        dy = "0" if i == 0 else f"{lh:.2f}"
        out.append(f'<tspan x="{x:.2f}" dy="{dy}">{html.escape(line)}</tspan>')
    out.append("</text>")
    return "".join(out)


def main():
    lat = load_json("artifacts/track_a_omp_s2/latency_benchmark.json")
    audit = load_json("artifacts/track_c/c4_quality_audit.json")
    asym = load_json("artifacts/track_a_omp_s2/asym_slot_sampling.json")

    k6_s2_r1 = statistics.mean([
        load_json("artifacts/track_a_omp_s2/stage2_a2_k6_chol_s2_coupled_results.json")["final_greedy"]["rouge1"],
        load_json("artifacts/track_a_omp_s2/stage2_a3_k6_chol_s2_coupled_s1_results.json")["final_greedy"]["rouge1"],
        load_json("artifacts/track_a_omp_s2/stage2_a3_k6_chol_s2_coupled_s2_results.json")["final_greedy"]["rouge1"],
    ])
    k5_s4_r1 = statistics.mean([
        load_json(f"artifacts/track_a_omp_s2/stage2_s4_k5_coupled_s{i}_results.json")["final_greedy"]["rouge1"]
        for i in range(3)
    ])
    k9_s2_r1 = load_json("artifacts/track_a_omp_s2/stage2_a1_chol_s2_coupled_results.json")["final_greedy"]["rouge1"]
    k6_ema_r1 = load_json("artifacts/track_a_omp_s2/stage2_a2_k6_ema_results.json")["final_greedy"]["rouge1"]
    k6_s4_r1 = load_json("artifacts/track_a_omp_s2/stage2_s4_k6_coupled_s0_results.json")["final_greedy"]["rouge1"]
    k5_s4_sh_r1 = load_json("artifacts/track_a_omp_s2/stage2_s4_k5_shared_s0_results.json")["final_greedy"]["rouge1"]
    k4_s4_r1 = load_json("artifacts/track_a_omp_s2/stage2_s4_k4_coupled_s0_results.json")["final_greedy"]["rouge1"]
    k4_s4_sh_r1 = load_json("artifacts/track_a_omp_s2/stage2_s4_k4_shared_s0_results.json")["final_greedy"]["rouge1"]

    k9_ema_r1 = 11.52
    k9_s1_r1 = 13.85

    W, H = 1080, 415
    # Panel boxes: (x0, y0, pw, ph)
    p1 = (66, 46, 444, 308)
    p2 = (604, 46, 446, 308)

    def map1(x, y):
        xmin, xmax, ymin, ymax = 5.0, 13.4, 9.8, 19.0
        px = p1[0] + (x - xmin) / (xmax - xmin) * p1[2]
        py = p1[1] + p1[3] - (y - ymin) / (ymax - ymin) * p1[3]
        return px, py

    def map2(x, y):
        xmin, xmax, ymin, ymax = 500.0, 2040.0, 0.24, 1.54
        px = p2[0] + (x - xmin) / (xmax - xmin) * p2[2]
        py = p2[1] + p2[3] - (y - ymin) / (ymax - ymin) * p2[3]
        return px, py

    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '<marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#6b7280"/></marker>',
        '<marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker>',
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="white"/>',
    ]

    # ---- Panel (a) frame & grid ----
    el.append(f'<text x="{p1[0] + p1[2]/2:.1f}" y="26" font-family="Georgia, serif" font-size="13.5" font-weight="bold" fill="#111827" text-anchor="middle">(a) XSum Depth-vs.-Sparsity Pareto Frontier</text>')
    for xv in range(6, 14):
        gx, _ = map1(xv, 10)
        el.append(f'<line x1="{gx:.1f}" y1="{p1[1]}" x2="{gx:.1f}" y2="{p1[1]+p1[3]}" stroke="#e5e7eb" stroke-width="1"/>')
        el.append(f'<text x="{gx:.1f}" y="{p1[1]+p1[3]+17}" font-family="Georgia, serif" font-size="10.5" fill="#374151" text-anchor="middle">{xv}</text>')
    for yv in range(10, 19):
        _, gy = map1(6, yv)
        el.append(f'<line x1="{p1[0]}" y1="{gy:.1f}" x2="{p1[0]+p1[2]}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        el.append(f'<text x="{p1[0]-9}" y="{gy+4:.1f}" font-family="Georgia, serif" font-size="10.5" fill="#374151" text-anchor="end">{yv}</text>')
    el.append(f'<rect x="{p1[0]}" y="{p1[1]}" width="{p1[2]}" height="{p1[3]}" fill="none" stroke="#4b5563" stroke-width="1.1"/>')
    el.append(f'<text x="{p1[0] + p1[2]/2:.1f}" y="{p1[1]+p1[3]+40}" font-family="Georgia, serif" font-size="11.5" fill="#111827" text-anchor="middle">NCM rollout latency (ms/summary, uncontended MPS; lower = faster)</text>')
    el.append(f'<text x="20" y="{p1[1]+p1[3]/2:.1f}" font-family="Georgia, serif" font-size="11.5" fill="#111827" text-anchor="middle" transform="rotate(-90 20 {p1[1]+p1[3]/2:.1f})">XSum greedy ROUGE-1 (higher = better)</text>')

    # Better badge (top-right of Panel a, clean open space)
    el.append(f'<rect x="{p1[0]+p1[2]-148}" y="{p1[1]+8}" width="138" height="22" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1"/>')
    el.append(f'<text x="{p1[0]+p1[2]-79}" y="{p1[1]+23}" font-family="Georgia, serif" font-size="10.5" font-weight="bold" fill="#15803d" text-anchor="middle">\u2190 Faster &amp; Higher R1</text>')

    # EMA degradation arrow
    x_e9, y_e9 = map1(lat["K=9 baseline EMA"]["ncm_ms_per_sum"], k9_ema_r1)
    x_e6, y_e6 = map1(lat["K=6 A2 EMA control"]["ncm_ms_per_sum"], k6_ema_r1)
    el.append(f'<line x1="{x_e9-7:.1f}" y1="{y_e9+1.5:.1f}" x2="{x_e6+9:.1f}" y2="{y_e6-1:.1f}" stroke="#6b7280" stroke-width="1.3" stroke-dasharray="4,3" marker-end="url(#arr-gray)"/>')
    el.append(svg_multiline((x_e9 + x_e6) / 2 + 8, (y_e9 + y_e6) / 2 + 19, ["EMA degrades", "at K=6"], size=9.2, fill="#6b7280", anchor="middle", style="italic", lh=11))

    # Pareto guide line
    x_k4, y_k4 = map1(lat["K=4 s=4 coupled"]["ncm_ms_per_sum"], k4_s4_r1)
    x_k5, y_k5 = map1(lat["K=5 s=4 coupled"]["ncm_ms_per_sum"], k5_s4_r1)
    x_k6s4, y_k6s4 = map1(lat["K=6 s=4 coupled"]["ncm_ms_per_sum"], k6_s4_r1)
    el.append(f'<polyline points="{x_k4:.1f},{y_k4:.1f} {x_k6s4:.1f},{y_k6s4:.1f}" fill="none" stroke="#cbd5e1" stroke-width="1.1" stroke-dasharray="4,3"/>')

    pts = [
        (["EMA K=9", "(52.0M, 3s)"], "K=9 baseline EMA", k9_ema_r1, "#6b7280", "o", 0, -21, "middle"),
        (["EMA K=6", "(47.5M)"], "K=6 A2 EMA control", k6_ema_r1, "#6b7280", "s", -10, 0, "end"),
        (["s=1 K=9", "(52.0M, 3s)"], "K=9 hybrid s=1", k9_s1_r1, "#2563eb", "o", -11, 0, "end"),
        (["s=2 K=9", "(56.1M)"], "K=9 A1 s=2 coupled", k9_s2_r1, "#0d9488", "o", -11, -3, "end"),
        (["s=2 K=6", "(51.5M, 3s)"], "K=6 A2 s=2 coupled", k6_s2_r1, "#0d9488", "D", 10, 12, "start"),
        (["s=4 K=6", "(59.8M)"], "K=6 s=4 coupled", k6_s4_r1, "#d97706", "^", 11, -2, "start"),
        (["s=4 K=5 coupled", "(54.2M, 3s, R2=1.82)"], "K=5 s=4 coupled", k5_s4_r1, "#dc2626", "*", 18, -42, "start"),
        (["s=4 K=5 shared", "(47.8M, 1.71x)"], "K=5 s=4 shared", k5_s4_sh_r1, "#b91c1c", "D", 8, 42, "middle"),
        (["s=4 K=4 coupled", "(52.7M, 2.10x)"], "K=4 s=4 coupled", k4_s4_r1, "#7c3aed", "^", -28, -28, "start"),
        (["s=4 K=4 shared", "(46.3M)"], "K=4 s=4 shared", k4_s4_sh_r1, "#6d28d9", "v", -28, 30, "start"),
    ]
    for lines, lkey, r1, color, mk, dx, dy, anchor in pts:
        px, py = map1(lat[lkey]["ncm_ms_per_sum"], r1)
        el.append(svg_marker(mk, px, py, color, r=5.6 if mk != "*" else 6.4))
        wt = "bold" if lkey == "K=5 s=4 coupled" else "normal"
        el.append(svg_multiline(px + dx, py + dy, lines, size=8.8, fill="#111827", anchor=anchor, weight=wt, lh=10.6))
    # Subtle leader lines for clustered K=4 / K=5 points
    el.append(f'<line x1="{x_k5+3:.1f}" y1="{y_k5-8:.1f}" x2="{x_k5+16:.1f}" y2="{y_k5-30:.1f}" stroke="#dc2626" stroke-width="0.9" opacity="0.7"/>')
    x_k5s, y_k5s = map1(lat["K=5 s=4 shared"]["ncm_ms_per_sum"], k5_s4_sh_r1)
    el.append(f'<line x1="{x_k5s+1:.1f}" y1="{y_k5s+8:.1f}" x2="{x_k5s+5:.1f}" y2="{y_k5s+29:.1f}" stroke="#b91c1c" stroke-width="0.9" opacity="0.7"/>')
    x_k4s, y_k4s = map1(lat["K=4 s=4 shared"]["ncm_ms_per_sum"], k4_s4_sh_r1)
    el.append(f'<line x1="{x_k4s-1:.1f}" y1="{y_k4s+8:.1f}" x2="{x_k4s-4:.1f}" y2="{y_k4s+18:.1f}" stroke="#6d28d9" stroke-width="0.9" opacity="0.7"/>')

    # ---- Panel (b) frame & grid ----
    el.append(f'<text x="{p2[0] + p2[2]/2:.1f}" y="26" font-family="Georgia, serif" font-size="13.5" font-weight="bold" fill="#111827" text-anchor="middle">(b) Greedy Tail-Slot Refinement (Sampled T=0.7)</text>')
    for xv in (600, 900, 1200, 1500, 1800):
        gx, _ = map2(xv, 0.5)
        el.append(f'<line x1="{gx:.1f}" y1="{p2[1]}" x2="{gx:.1f}" y2="{p2[1]+p2[3]}" stroke="#e5e7eb" stroke-width="1"/>')
        el.append(f'<text x="{gx:.1f}" y="{p2[1]+p2[3]+17}" font-family="Georgia, serif" font-size="10.5" fill="#374151" text-anchor="middle">{xv:,}</text>')
    for yv in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4):
        _, gy = map2(900, yv)
        el.append(f'<line x1="{p2[0]}" y1="{gy:.1f}" x2="{p2[0]+p2[2]}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        el.append(f'<text x="{p2[0]-9}" y="{gy+4:.1f}" font-family="Georgia, serif" font-size="10.5" fill="#374151" text-anchor="end">{yv:.1f}</text>')
    el.append(f'<rect x="{p2[0]}" y="{p2[1]}" width="{p2[2]}" height="{p2[3]}" fill="none" stroke="#4b5563" stroke-width="1.1"/>')
    el.append(f'<text x="{p2[0] + p2[2]/2:.1f}" y="{p2[1]+p2[3]+40}" font-family="Georgia, serif" font-size="11.5" fill="#111827" text-anchor="middle">External GPT-2-Medium (355M) PPL (lower = more fluent)</text>')
    el.append(f'<text x="{p2[0]-46}" y="{p2[1]+p2[3]/2:.1f}" font-family="Georgia, serif" font-size="11.5" fill="#111827" text-anchor="middle" transform="rotate(-90 {p2[0]-46} {p2[1]+p2[3]/2:.1f})">Sampled ROUGE-2 (higher = better)</text>')

    el.append(f'<rect x="{p2[0]+10}" y="{p2[1]+8}" width="160" height="22" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1"/>')
    el.append(f'<text x="{p2[0]+90}" y="{p2[1]+23}" font-family="Georgia, serif" font-size="10.5" font-weight="bold" fill="#15803d" text-anchor="middle">\u2190 More Fluent &amp; Higher R2</text>')

    # XSum sampled points
    x_ema_ppl = audit["K=9 EMA baseline (s0)"]["sampled"]["gpt2m_ppl"]
    x_ema_r2 = audit["K=9 EMA baseline (s0)"]["sampled"]["rouge2"]
    x_u = asym["XSum K=5 s=4 coupled (s0)"]["uniform (all 0.7)"]
    x_t = asym["XSum K=5 s=4 coupled (s0)"]["ema=0.7, s0=0.7, tail=0.0"]

    c_ema_ppl = audit["CNN/DM K=9 EMA baseline"]["sampled"]["gpt2m_ppl"]
    c_ema_r2 = audit["CNN/DM K=9 EMA baseline"]["sampled"]["rouge2"]
    c_u = asym["CNN/DM K=5 s=4 coupled"]["uniform (all 0.7)"]
    c_t = asym["CNN/DM K=5 s=4 coupled"]["ema=0.7, s0=0.7, tail=0.0"]

    xe_x, xe_y = map2(x_ema_ppl, x_ema_r2)
    xu_x, xu_y = map2(x_u["gpt2m_ppl"], x_u["rouge2"])
    xt_x, xt_y = map2(x_t["gpt2m_ppl"], x_t["rouge2"])

    ce_x, ce_y = map2(c_ema_ppl, c_ema_r2)
    cu_x, cu_y = map2(c_u["gpt2m_ppl"], c_u["rouge2"])
    ct_x, ct_y = map2(c_t["gpt2m_ppl"], c_t["rouge2"])

    # Arrows
    el.append(f'<line x1="{xu_x-7:.1f}" y1="{xu_y-5:.1f}" x2="{xt_x+11:.1f}" y2="{xt_y+6:.1f}" stroke="#dc2626" stroke-width="2.0" marker-end="url(#arr-red)"/>')
    el.append(f'<line x1="{cu_x-5:.1f}" y1="{cu_y-6:.1f}" x2="{ct_x+8:.1f}" y2="{ct_y+9:.1f}" stroke="#0f766e" stroke-width="2.0" marker-end="url(#arr-teal)"/>')

    # Markers
    el.append(svg_marker("o", xe_x, xe_y, "#6b7280", r=5.6))
    el.append(svg_marker("o", xu_x, xu_y, "#f59e0b", r=5.6))
    el.append(svg_marker("*", xt_x, xt_y, "#dc2626", r=6.6))

    el.append(svg_marker("s", ce_x, ce_y, "#6b7280", r=5.4))
    el.append(svg_marker("s", cu_x, cu_y, "#0ea5e9", r=5.4))
    el.append(svg_marker("D", ct_x, ct_y, "#0f766e", r=6.0))

    # Labels (Panel b)
    el.append(svg_multiline(xe_x - 10, xe_y + 18, ["XSum EMA K=9", "(sampled T=0.7)"], size=9.0, fill="#374151", anchor="end", lh=10.8))
    el.append(svg_multiline(xu_x - 4, xu_y + 22, ["XSum K=5 s=4", "uniform T=0.7"], size=9.0, fill="#b45309", anchor="middle", lh=10.8))
    el.append(svg_multiline(xt_x - 14, xt_y - 4, ["XSum K=5 s=4", "tail-greedy (T=0)"], size=9.3, fill="#b91c1c", anchor="end", weight="bold", lh=11.0))
    el.append(svg_multiline((xu_x + xt_x) / 2 + 44, (xu_y + xt_y) / 2 - 26, ["tail=0.0:", "+66% R2, -42% PPL"], size=9.0, fill="#b91c1c", anchor="middle", style="italic", lh=11))

    el.append(svg_multiline(ce_x + 11, ce_y + 2, ["CNN/DM EMA K=9", "(sampled T=0.7)"], size=9.0, fill="#374151", anchor="start", lh=10.8))
    el.append(svg_multiline(cu_x + 2, cu_y + 22, ["CNN/DM K=5 s=4", "uniform T=0.7"], size=9.0, fill="#0369a1", anchor="middle", lh=10.8))
    el.append(svg_multiline(ct_x + 12, ct_y - 16, ["CNN/DM K=5 s=4", "tail-greedy (T=0)"], size=9.3, fill="#0f766e", anchor="start", weight="bold", lh=11.0))
    el.append(svg_multiline((cu_x + ct_x) / 2 + 42, (cu_y + ct_y) / 2 + 2, ["+74% R2,", "-38% PPL vs EMA"], size=8.8, fill="#0f766e", anchor="start", style="italic", lh=10.6))

    el.append("</svg>")
    svg_path = os.path.join(ROOT, "artifacts", "track_a_omp_s2", "figure2.svg")
    png_path = os.path.join(ROOT, "paper", "figures", "figure2.png")
    with open(svg_path, "w") as f:
        f.write("\n".join(el))
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-z", "2.2", "-o", png_path, svg_path], check=True)
    print(f"Saved {png_path} ({os.path.getsize(png_path)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
