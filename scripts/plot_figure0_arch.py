"""Generate figure0_arch.png: Minimalist monochrome schematic of Sparse-NCM.

Pure-stdlib SVG generator converted to high-DPI PNG via `/opt/homebrew/bin/rsvg-convert`.
Uses distinct box border/fill styles instead of colors:
  (a) 5-pass hybrid hierarchy: coarse 1-NN EMA levels (dashed) + fine s-atom OMP levels (double border)
  (b) Inside one fine OMP level: coupled micro-head predicting s atoms and weights from one Transformer pass
"""
import html
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = "Times New Roman, Times, serif"


def txt_raw(x, y, inner_svg, size=13.5, fill="#111111", anchor="middle", weight="normal", style="normal", fam=FONT):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">'
        f"{inner_svg}</text>"
    )


def txt(x, y, s, size=13.5, fill="#111111", anchor="middle", weight="normal", style="normal", fam=FONT):
    return txt_raw(x, y, html.escape(s), size=size, fill=fill, anchor=anchor, weight=weight, style=style, fam=fam)


def sub(s, sz=9.8, italic=False):
    st = "italic" if italic else "normal"
    return f'<tspan baseline-shift="sub" font-size="{sz}" font-style="{st}">{html.escape(s)}</tspan>'


def m(s):
    """Italic math variable."""
    return f'<tspan font-style="italic">{html.escape(s)}</tspan>'


def box(x, y, w, h, fill="white", stroke="#111111", sw=1.25, rx=5, dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'
    )


def double_box(x, y, w, h, fill="white", stroke="#111111", sw_out=1.8, sw_in=0.85, inset=3.5, rx=6):
    outer = box(x, y, w, h, fill=fill, stroke=stroke, sw=sw_out, rx=rx)
    inner = box(x + inset, y + inset, w - 2 * inset, h - 2 * inset, fill="none", stroke=stroke, sw=sw_in, rx=max(2, rx - 2))
    return outer + "\n" + inner


def arrow(x1, y1, x2, y2, color="#222222", sw=1.4):
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{sw}" marker-end="url(#arr)"/>'
    )


def main():
    W, H = 980, 332
    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        '<path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="#222222"/></marker>',
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="white"/>',
    ]

    # ==================== TOP PANEL (a): HYBRID PIPELINE ====================
    el.append(txt(16, 25, "(a) Hybrid Coarse-to-Fine Hierarchy", size=15.5, weight="bold", anchor="start"))

    # 1. Source Prefix (thin solid, light gray fill)
    el.append(box(16, 40, 120, 98, fill="#f3f4f6", stroke="#555555", sw=1.15, rx=5))
    el.append(txt(76, 80, "Source", size=14.2, weight="bold"))
    el.append(txt(76, 99, "Prefix", size=14.2, weight="bold"))
    el.append(txt(76, 120, "(optional)", size=12.0, style="italic", fill="#555555"))

    el.append(arrow(136, 89, 162, 89))

    # 2. Coarse EMA 1-NN Levels (dashed outer border)
    el.append(box(166, 40, 266, 98, fill="white", stroke="#333333", sw=1.35, rx=6, dash="5,3"))
    el.append(txt(299, 63, "Coarse EMA 1-NN (L0–L2)", size=14.0, weight="bold"))
    for i, lbl in enumerate(["L0", "L1", "L2"]):
        bx = 180 + i * 84
        el.append(box(bx, 75, 70, 50, fill="#f9fafb", stroke="#555555", sw=1.05, rx=4))
        el.append(txt(bx + 35, 97, lbl, size=13.5, weight="bold"))
        el.append(txt(bx + 35, 115, "1 code", size=11.8, fill="#444444"))
        if i < 2:
            el.append(arrow(bx + 70, 100, bx + 82, 100, sw=1.15))

    el.append(arrow(432, 89, 458, 89))

    # 3. Fine Multi-Atom OMP Levels (double border = focal stage)
    el.append(double_box(462, 40, 326, 98, fill="white", stroke="#111111", sw_out=1.85, sw_in=0.85, inset=3.5, rx=6))
    el.append(txt_raw(625, 63, f'Fine {m("s")}-Atom OMP (L3–L4)', size=14.2, weight="bold"))
    for i, lbl in enumerate(["L3", "L4"]):
        bx = 482 + i * 154
        el.append(box(bx, 76, 134, 48, fill="#f3f4f6", stroke="#111111", sw=1.2, rx=4))
        el.append(txt(bx + 67, 97, lbl, size=13.5, weight="bold"))
        el.append(txt_raw(bx + 67, 115, f'{m("s")} atoms + {m("α")}', size=12.4, fill="#222222"))
    el.append(arrow(616, 100, 634, 100, sw=1.25))

    el.append(arrow(788, 89, 814, 89))

    # 4. Latent Sum + Parallel Decoder (thin solid, light gray fill)
    el.append(box(818, 40, 146, 98, fill="#f3f4f6", stroke="#555555", sw=1.15, rx=5))
    el.append(txt_raw(891, 74, f'Sum {m("ẑ")}', size=14.2, weight="bold"))
    el.append(txt(891, 97, "Stage-1 Decoder", size=13.0))
    el.append(txt(891, 118, "(parallel tokens)", size=11.8, style="italic", fill="#555555"))

    # Zoom-in dashed callout lines from Fine OMP box corners to Panel (b)
    el.append('<line x1="472" y1="138" x2="24" y2="180" stroke="#666666" stroke-width="1.05" stroke-dasharray="4,3"/>')
    el.append('<line x1="778" y1="138" x2="956" y2="180" stroke="#666666" stroke-width="1.05" stroke-dasharray="4,3"/>')

    # ==================== BOTTOM PANEL (b): MICRO-HEAD ====================
    el.append(box(16, 180, 948, 138, fill="#fafafa", stroke="#333333", sw=1.15, rx=7))
    el.append(txt(32, 205, "(b) Inside One Fine OMP Level: Coupled Micro-Head", size=15.0, weight="bold", anchor="start"))

    # 1. Transformer Hidden State h (light gray fill, thin solid)
    el.append(box(32, 221, 136, 82, fill="#f3f4f6", stroke="#555555", sw=1.15, rx=5))
    el.append(txt(100, 249, "Transformer", size=13.8, weight="bold"))
    el.append(txt_raw(100, 270, f'1 pass → {m("h")}', size=13.2, fill="#222222"))
    el.append(txt(100, 290, "(shared)", size=11.8, style="italic", fill="#555555"))

    el.append(arrow(168, 262, 194, 262))

    # 2. Slot 1 (solid medium border, white fill)
    el.append(box(198, 221, 146, 82, fill="white", stroke="#111111", sw=1.45, rx=5))
    el.append(txt(271, 247, "Slot 1", size=13.8, weight="bold"))
    el.append(txt_raw(271, 269, f'{m("h")} → {m("d")}{sub("1")}', size=13.6))
    el.append(txt(271, 290, "sampled or greedy", size=11.8, style="italic", fill="#444444"))

    el.append(arrow(344, 262, 370, 262))

    # 3. Slots 2..s (dashed medium border, white fill = deterministic refinement)
    el.append(box(374, 221, 212, 82, fill="white", stroke="#111111", sw=1.45, rx=5, dash="5,3"))
    el.append(txt_raw(480, 247, f'Slots 2 … {m("s")}', size=13.8, weight="bold"))
    el.append(txt_raw(480, 269, f'[{m("h")}, {m("d")}{sub("1")}, …, {m("d")}{sub("k−1", italic=True)}] → {m("d")}{sub("k", italic=True)}', size=13.0))
    el.append(txt(480, 290, "greedy tail", size=11.8, style="italic", fill="#444444"))

    el.append(arrow(586, 262, 612, 262))

    # 4. Weight Head (shaded solid = continuous regression)
    el.append(box(616, 221, 174, 82, fill="#efefef", stroke="#111111", sw=1.35, rx=5))
    el.append(txt(703, 247, "Weight Head", size=13.8, weight="bold"))
    el.append(txt_raw(703, 268, f'[{m("h")}, {m("d")}{sub("1")}, …, {m("d")}{sub("s", italic=True)}]', size=13.0))
    el.append(txt_raw(703, 289, f'→ ({m("α")}{sub("1")}, …, {m("α")}{sub("s", italic=True)})', size=13.0))

    el.append(arrow(790, 262, 816, 262))

    # 5. Level Update (double border = sparse update output)
    el.append(double_box(820, 221, 128, 82, fill="white", stroke="#111111", sw_out=1.7, sw_in=0.8, inset=3.2, rx=5))
    el.append(txt(884, 250, "Level Update", size=13.4, weight="bold"))
    el.append(txt_raw(884, 276, f'Δ{m("ẑ")} = Σ {m("α")}{sub("k", italic=True)}{m("d")}{sub("k", italic=True)}', size=13.4))

    el.append("</svg>")

    svg_path = os.path.join(ROOT, "artifacts", "track_a_omp_s2", "figure0_arch.svg")
    png_path = os.path.join(ROOT, "paper", "figures", "figure0_arch.png")
    os.makedirs(os.path.dirname(svg_path), exist_ok=True)
    with open(svg_path, "w") as f:
        f.write("\n".join(el))
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-z", "2.4", "-o", png_path, svg_path], check=True)
    print(f"Saved {png_path} ({os.path.getsize(png_path)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
