from __future__ import annotations

TS_LARGE_VARIANT_SPECS = [
    {
        "id": "baseline",
        "label": "Large TinyStories Baseline (12 EMA, V=2048)",
        "short": "Baseline EMA",
        "color": "#38bdf8",
        "description": "16.0M S1 + 20.2M S2, 200k stories: 99.68% S1, 4.15% flip, 258.6 PPL @ T=1.0, 124.9 @ T=0.85",
    },
    {
        "id": "hybrid_signed",
        "label": "Hybrid Signed V=2048 (8 EMA + 4 OMP, clean_ste)",
        "short": "Hybrid Signed (V=2048)",
        "color": "#fbbf24",
        "description": "8 EMA + 4 signed-OMP (V=2048): 99.93% S1 (4.6x lower MSE), 8.61% flip, 200.0 PPL @ T=0.85",
    },
    {
        "id": "hybrid_signed_omp1024",
        "label": "Hybrid Signed OMP-V1024 (8 EMA V=2048 + 4 OMP V=1024)",
        "short": "Hybrid Signed (OMP V=1024)",
        "color": "#a78bfa",
        "description": "8 EMA (V=2048) + 4 signed-OMP (V=1024): 3.64% flip (lowest), 62.7% TF acc (highest), yet 178.9 PPL @ T=0.85",
    },
    {
        "id": "hybrid_signed_omp512",
        "label": "Hybrid Signed OMP-V512 (8 EMA V=2048 + 4 OMP V=512)",
        "short": "Hybrid Signed (OMP V=512)",
        "color": "#34d399",
        "description": "8 EMA (V=2048) + 4 signed-OMP (V=512): 4.06% flip, 152.1 PPL @ T=0.85 (~64% gap closed), lowest word-rep",
    },
    {
        "id": "hybrid_signed_omp512_depth",
        "label": "Hybrid OMP-V512 + Depth Revival (§22.5 Causal Test)",
        "short": "OMP V=512 + Depth",
        "color": "#f472b6",
        "description": "Revives L2–L4 (70–95% util) & cuts L11 burden 7.8×, but over-activates L0–L1 (260.6 PPL @ T=0.85)",
    },
]
