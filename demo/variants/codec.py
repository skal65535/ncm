from __future__ import annotations

VARIANT_SPECS = [
    {
        "id": "baseline",
        "label": "Baseline (EMA 0-11)",
        "short": "Baseline EMA",
        "kind": "rvq",
        "color": "#38bdf8",
        "stage1_ckpt": "phase1_train_baseline_ckpt.pt",
        "stage2_ckpt": "phase2_train_baseline_gen_ckpt.pt",
        "summary": "1-NN EMA codebook across all 12 levels (Stage 1: 87.38%, Gen. PPL: 1,119)",
    },
    {
        "id": "track_d0",
        "label": "Pure abs() OMP (0-11)",
        "short": "Pure abs() OMP",
        "kind": "omp",
        "color": "#f87171",
        "stage1_ckpt": "phase1_train_track_b_s1_k12_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_d0_gen_ckpt.pt",
        "summary": "Unit-sphere abs() Cholesky-OMP s=1 on all 12 levels (Stage 1: 92.6%, Gen. PPL: 4,960)",
    },
    {
        "id": "track_hybrid",
        "label": "Hybrid abs() (EMA 0-7, OMP 8-11)",
        "short": "Hybrid abs()",
        "kind": "hybrid",
        "color": "#fbbf24",
        "stage1_ckpt": "phase1_train_track_hybrid_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_gen_ckpt.pt",
        "summary": "EMA 0-7 + abs() OMP 8-11 under fixed STE (Stage 1: 93.00%, Gen. PPL: 1,534)",
    },
    {
        "id": "track_hybrid_signed",
        "label": "Hybrid Signed (EMA 0-7, signed OMP 8-11)",
        "short": "Hybrid Signed (Ours)",
        "kind": "hybrid",
        "color": "#34d399",
        "stage1_ckpt": "phase1_train_track_hybrid_signed_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_signed_gen_ckpt.pt",
        "summary": "Strongest result: EMA 0-7 + signed=True OMP 8-11 (Stage 1: 92.96%, Gen. PPL: 1,123)",
    },
]

# Verified benchmark table from RESULT2.md (SS1-SS18)
RESULT_POINTS = [
    {"id": "baseline_gen", "label": "Baseline (EMA)", "s1_acc": 87.38, "s2_acc": 36.8, "rel_mse": 0.674, "gen_ppl": 1119, "entropy": 4.109, "repeat": 16.0, "group": "baseline"},
    {"id": "track_a_gen", "label": "Track A (ITAD)", "s1_acc": 88.00, "s2_acc": 36.7, "rel_mse": 0.611, "gen_ppl": 1153, "entropy": 4.111, "repeat": 17.0, "group": "itad"},
    {"id": "control_a_gen", "label": "Control A (Grad. Euclid)", "s1_acc": 86.46, "s2_acc": 34.65, "rel_mse": 0.700, "gen_ppl": 1168, "entropy": 4.142, "repeat": 17.5, "group": "control"},
    {"id": "track_d0_gen", "label": "Pure abs() OMP (s=1)", "s1_acc": 92.60, "s2_acc": 21.4, "rel_mse": 0.661, "gen_ppl": 4960, "entropy": 4.057, "repeat": 10.5, "group": "omp"},
    {"id": "track_c1_gen", "label": "Pure abs() OMP (s=2)", "s1_acc": 95.97, "s2_acc": 13.8, "rel_mse": 0.668, "gen_ppl": 3940, "entropy": 3.721, "repeat": 17.5, "group": "omp"},
    {"id": "track_c1_signed_gen", "label": "Signed OMP (s=2)", "s1_acc": 95.87, "s2_acc": 15.8, "rel_mse": 0.778, "gen_ppl": 3278, "entropy": 4.550, "repeat": 8.0, "group": "signed"},
    {"id": "control_b0a_gen", "label": "Control B0a (Signed s=1)", "s1_acc": 92.76, "s2_acc": 20.5, "rel_mse": 0.770, "gen_ppl": 1697, "entropy": 4.355, "repeat": 4.1, "group": "signed"},
    {"id": "control_b0b_gen", "label": "Control B0b (abs+margin)", "s1_acc": 92.58, "s2_acc": 18.7, "rel_mse": 0.736, "gen_ppl": 6082, "entropy": 3.843, "repeat": 7.1, "group": "omp"},
    {"id": "track_hybrid_gen", "label": "Hybrid abs() (EMA+OMP)", "s1_acc": 93.00, "s2_acc": 26.9, "rel_mse": 0.737, "gen_ppl": 1534, "entropy": 4.194, "repeat": 18.5, "group": "hybrid"},
    {"id": "track_hybrid_l11_gen", "label": "Hybrid L11 only", "s1_acc": 91.47, "s2_acc": 38.93, "rel_mse": 0.740, "gen_ppl": 1576, "entropy": 4.252, "repeat": 15.1, "group": "hybrid"},
    {"id": "track_hybrid_signed_gen", "label": "Hybrid Signed (OURS)", "s1_acc": 92.96, "s2_acc": 28.3, "rel_mse": 0.699, "gen_ppl": 1123, "entropy": 4.153, "repeat": 15.0, "group": "ours"},
    {"id": "track_d0_gen_corr", "label": "OMP + Corrupt (collapse)", "s1_acc": 92.60, "s2_acc": 21.4, "rel_mse": 0.678, "gen_ppl": 228, "entropy": 2.540, "repeat": 47.5, "group": "collapse"},
    {"id": "track_c3_gen_corr", "label": "Coupled + Corrupt (collapse)", "s1_acc": 95.97, "s2_acc": 14.2, "rel_mse": 0.681, "gen_ppl": 455, "entropy": 2.740, "repeat": 50.5, "group": "collapse"},
    {"id": "control_b0a_upred_gen", "label": "Signed + u_pred (collapse)", "s1_acc": 92.76, "s2_acc": 21.1, "rel_mse": 0.758, "gen_ppl": 386, "entropy": 2.717, "repeat": 41.6, "group": "collapse"},
]

# Verified 3-seed TinyStories replication from RESULT2.md SS20
SEED_REPLICATION = [
    {"variant": "baseline_gen (EMA)", "seed": 0, "s1_acc": 87.38, "s2_acc": 36.80, "rel_mse": 0.674, "gen_ppl": 1118.67, "entropy": 4.109, "repeat": None, "group": "baseline"},
    {"variant": "baseline_gen (EMA)", "seed": 1, "s1_acc": 87.59, "s2_acc": 36.44, "rel_mse": 0.685, "gen_ppl": 1157.04, "entropy": 4.120, "repeat": 18.6, "group": "baseline"},
    {"variant": "baseline_gen (EMA)", "seed": 2, "s1_acc": 87.50, "s2_acc": 36.04, "rel_mse": 0.686, "gen_ppl": 1130.07, "entropy": 4.124, "repeat": 18.5, "group": "baseline"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 0, "s1_acc": 92.96, "s2_acc": 28.35, "rel_mse": 0.700, "gen_ppl": 1123.06, "entropy": 4.153, "repeat": 15.0, "group": "ours"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 1, "s1_acc": 92.90, "s2_acc": 28.21, "rel_mse": 0.698, "gen_ppl": 1133.66, "entropy": 4.164, "repeat": 14.2, "group": "ours"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 2, "s1_acc": 92.90, "s2_acc": 28.22, "rel_mse": 0.690, "gen_ppl": 1142.03, "entropy": 4.158, "repeat": 13.6, "group": "ours"},
]

# Single source of truth for WMT14 domain-transfer results (RESULT2.md SS15, SS19)
