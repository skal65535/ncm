"""Generate figure0_arch.png: Publication schematic of Hybrid Coarse-EMA + Multi-Atom OMP NCM.

Pure-stdlib SVG generator converted to high-DPI PNG via `/opt/homebrew/bin/rsvg-convert`.
Illustrates:
  (a) 5-pass coarse-to-fine hybrid NCM pipeline (3 coarse EMA anchors + 2 fine s=4 OMP levels)
  (b) Inside the zero-extra-Transformer-pass Coupled Multi-Atom Micro-Head & tail-greedy decoding
"""
import html
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def txt_raw(x, y, inner_svg, size=11, fill="#111827", anchor="middle", weight="normal", style="normal", fam="Georgia, serif"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" font-style="{style}">'
        f"{inner_svg}</text>"
    )


def sub(s, sz=7.5):
    return f'<tspan baseline-shift="sub" font-size="{sz}">{html.escape(s)}</tspan>'


def sup(s, sz=7.5):
    return f'<tspan baseline-shift="super" font-size="{sz}">{html.escape(s)}</tspan>'


def txt(x, y, s, size=11, fill="#111827", anchor="middle", weight="normal", style="normal", fam="Georgia, serif"):
    return txt_raw(x, y, html.escape(s), size=size, fill=fill, anchor=anchor, weight=weight, style=style, fam=fam)


def box(x, y, w, h, fill, stroke, sw=1.4, rx=8):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(x1, y1, x2, y2, color="#475569", sw=1.6, marker="arr-slate", dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{da} marker-end="url(#{marker})"/>'


def main():
    W, H = 1080, 445
    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker>',
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/></marker>',
        '<marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/></marker>',
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="white"/>',
    ]

    # ==================== TOP BAND (a): 5-PASS HYBRID PIPELINE ====================
    el.append(txt(24, 26, "(a) Hybrid Coarse-to-Fine Next-Concept Pipeline (K = 5 passes vs. K = 9 EMA baseline)", size=13.5, weight="bold", anchor="start"))

    # Box 1: Source + Frozen Prefix Encoder
    el.append(box(24, 44, 152, 114, "#f8fafc", "#64748b"))
    el.append(txt(100, 68, "Source Context", size=11.5, weight="bold", fill="#1e293b"))
    el.append(txt(100, 87, "BBC article / De /", size=10, fill="#475569"))
    el.append(txt(100, 101, "Python docstring", size=10, fill="#475569"))
    el.append(box(38, 114, 124, 32, "#e2e8f0", "#64748b", sw=1.0, rx=5))
    el.append(txt(100, 134, "Frozen GPT-2 / Qwen3", size=9.8, weight="bold", fill="#0f172a"))

    el.append(arrow(176, 101, 204, 101))

    # Box 2: Coarse EMA Anchors (L0-L2)
    el.append(box(208, 44, 246, 114, "#eff6ff", "#2563eb", sw=1.5))
    el.append(txt(331, 66, "Coarse EMA 1-NN Anchors (L0–L2)", size=11.2, weight="bold", fill="#1e3a8a"))
    el.append(txt(331, 82, "Locks global structure • low rollout drift", size=9.6, style="italic", fill="#3b82f6"))
    # 3 mini level pills
    for i, (lbl, n) in enumerate([("L0", "4"), ("L1", "10"), ("L2", "18")]):
        bx = 224 + i * 74
        el.append(box(bx, 95, 64, 46, "white", "#60a5fa", sw=1.2, rx=6))
        el.append(txt(bx + 32, 114, f"{lbl}: {n}", size=10.5, weight="bold", fill="#1e40af"))
        el.append(txt(bx + 32, 130, "1 code", size=9.2, fill="#475569"))
        if i < 2:
            el.append(arrow(bx + 64, 118, bx + 72, 118, color="#3b82f6", sw=1.2))

    el.append(arrow(454, 101, 482, 101, color="#0f766e", marker="arr-teal"))

    # Box 3: Fine s-Atom Cholesky-OMP Levels (L3-L4)
    el.append(box(486, 44, 344, 114, "#ecfdf5", "#0f766e", sw=1.8))
    el.append(txt(658, 66, "Fine Multi-Atom Cholesky-OMP (L3–L4, s = 4)", size=11.2, weight="bold", fill="#065f46"))
    el.append(txt(658, 82, "Signed match • Decoupled STE • Coherence cap τ ≤ 0.60", size=9.5, style="italic", fill="#0f766e"))
    for i, (lbl, n) in enumerate([("L3", "30 pos"), ("L4", "48 pos")]):
        bx = 508 + i * 154
        el.append(box(bx, 95, 138, 46, "white", "#10b981", sw=1.3, rx=6))
        el.append(txt(bx + 69, 114, f"{lbl}: {n}", size=10.5, weight="bold", fill="#065f46"))
        el.append(txt(bx + 69, 130, "4 atoms + weights α", size=9.2, fill="#047857"))
    el.append(arrow(646, 118, 660, 118, color="#0f766e", sw=1.3, marker="arr-teal"))

    el.append(arrow(830, 101, 858, 101, color="#0f766e", marker="arr-teal"))

    # Box 4: Latent Canvas + Parallel Decode
    el.append(box(862, 44, 194, 114, "#fefce8", "#ca8a04", sw=1.5))
    el.append(txt(959, 68, "Cumulative Latent ẑ", size=11.2, weight="bold", fill="#854d0e"))
    el.append(txt(959, 86, "Sum of all 5 level updates", size=9.6, fill="#713f12"))
    el.append(box(880, 99, 158, 42, "white", "#eab308", sw=1.1, rx=6))
    el.append(txt(959, 117, "Stage-1 Decoder", size=10.4, weight="bold", fill="#713f12"))
    el.append(txt(959, 132, "All 48 tokens in parallel", size=9.4, fill="#854d0e"))

    # Zoom-in dashed connector lines from Box 3 to Bottom Band (b)
    el.append('<line x1="560" y1="158" x2="54" y2="206" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.65"/>')
    el.append('<line x1="760" y1="158" x2="1032" y2="206" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.65"/>')

    # ==================== BOTTOM BAND (b): COUPLED MULTI-ATOM MICRO-HEAD ====================
    el.append(box(24, 206, 1032, 222, "#f8fafc", "#0f766e", sw=1.4, rx=10))
    el.append(txt(42, 230, "(b) Inside One Fine OMP Level: Coupled Multi-Atom Micro-Head (zero extra Transformer passes)", size=13.0, weight="bold", fill="#065f46", anchor="start"))

    # Stage 2 Transformer Hidden State h
    el.append(box(44, 256, 138, 120, "white", "#475569", sw=1.3))
    el.append(txt(113, 282, "Stage-2 Hidden", size=11.0, weight="bold", fill="#1e293b"))
    el.append(txt(113, 300, "State h", size=11.0, weight="bold", fill="#1e293b"))
    el.append(txt(113, 323, "6-layer Transformer", size=9.4, fill="#475569"))
    el.append(txt(113, 338, "runs ONCE per level", size=9.4, fill="#475569"))
    el.append(txt(113, 358, "(shared across slots)", size=9.0, style="italic", fill="#64748b"))

    el.append(arrow(182, 316, 212, 316, color="#0f766e", marker="arr-teal"))

    # Slot 1: Primary atom (stochastic T=0.7 or greedy)
    el.append(box(216, 250, 174, 132, "#ecfeff", "#0891b2", sw=1.5))
    el.append(txt(303, 272, "Slot 1: Primary Atom", size=11.0, weight="bold", fill="#155e75"))
    el.append(txt_raw(303, 291, f'h → logits(i{sub("1")}) → d{sub("1")}', size=10.2, fill="#0e7490", fam="Menlo, monospace"))
    el.append(box(232, 306, 142, 30, "white", "#06b6d4", sw=1.0, rx=5))
    el.append(txt(303, 325, "Sampled at T = 0.7", size=9.8, weight="bold", fill="#0e7490"))
    el.append(txt(303, 355, "Captures main concept", size=9.4, fill="#475569"))
    el.append(txt(303, 369, "direction (diversity)", size=9.4, fill="#475569"))

    el.append(arrow(390, 316, 422, 316, color="#b45309", marker="arr-amber"))

    # Slots 2..s: Orthogonal refinement (greedy T_tail=0.0 + coherence mask)
    el.append(box(426, 250, 246, 132, "#fffbeb", "#d97706", sw=1.6))
    el.append(txt(549, 272, "Slots 2 .. s: Refinement Atoms", size=11.0, weight="bold", fill="#92400e"))
    el.append(txt_raw(549, 291, f'[h, d{sub("1")}..d{sub("k−1")}] → logits(i{sub("k")})', size=10.0, fill="#b45309", fam="Menlo, monospace"))
    el.append(box(442, 306, 214, 30, "white", "#f59e0b", sw=1.1, rx=5))
    el.append(txt_raw(549, 325, f'Greedy tail (T{sub("tail", 7.2)} = 0.0) ★', size=9.8, weight="bold", fill="#b45309"))
    el.append(txt_raw(549, 354, f'Masks near-duplicates |d{sub("a", 7.0)}{sup("T", 6.8)}d{sub("b", 7.0)}| ≥ 0.60', size=9.3, fill="#78350f"))
    el.append(txt(549, 369, "Optional shared vocab head (−6.4M params)", size=9.1, style="italic", fill="#78350f"))

    el.append(arrow(672, 316, 704, 316, color="#0f766e", marker="arr-teal"))

    # Coupled Alpha Head
    el.append(box(708, 250, 174, 132, "#ecfdf5", "#10b981", sw=1.5))
    el.append(txt(795, 272, "Coupled Weight Head", size=11.0, weight="bold", fill="#065f46"))
    el.append(txt_raw(795, 293, f'[h, d{sub("1")}..d{sub("s")}, Gram]', size=9.8, fill="#047857", fam="Menlo, monospace"))
    el.append(txt_raw(795, 311, f'→ (α{sub("1")}, ..., α{sub("s")})', size=10.4, weight="bold", fill="#047857", fam="Menlo, monospace"))
    el.append(box(724, 324, 142, 26, "white", "#10b981", sw=1.0, rx=5))
    el.append(txt(795, 341, "0.0% negative α", size=9.8, weight="bold", fill="#065f46"))
    el.append(txt(795, 369, "All weights well-conditioned", size=9.2, fill="#475569"))

    el.append(arrow(882, 316, 912, 316, color="#0f766e", marker="arr-teal"))

    # Sparse Update Output
    el.append(box(916, 268, 122, 96, "#fefce8", "#ca8a04", sw=1.4))
    el.append(txt(977, 294, "Level Update", size=10.8, weight="bold", fill="#854d0e"))
    el.append(txt_raw(977, 319, f'Δẑ = Σ α{sub("k")} d{sub("k")}', size=11.2, weight="bold", fill="#713f12", fam="Menlo, monospace"))
    el.append(txt(977, 344, "Added to ẑ", size=9.5, fill="#854d0e"))

    # Footer summary note inside Box (b)
    el.append(txt(540, 408, "Cost of +2 extra OMP slots at fixed depth: +0.25 ms (+3%)   •   Savings per removed Transformer level: −1.3 ms (−15%)", size=10.4, weight="bold", fill="#334155"))

    el.append("</svg>")

    svg_path = os.path.join(ROOT, "artifacts", "track_a_omp_s2", "figure0_arch.svg")
    png_path = os.path.join(ROOT, "figure0_arch.png")
    os.makedirs(os.path.dirname(svg_path), exist_ok=True)
    with open(svg_path, "w") as f:
        f.write("\n".join(el))
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-z", "2.2", "-o", png_path, svg_path], check=True)
    print(f"Saved {png_path} ({os.path.getsize(png_path)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
