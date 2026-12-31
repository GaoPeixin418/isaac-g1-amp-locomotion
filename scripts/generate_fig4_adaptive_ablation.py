# -*- coding: utf-8 -*-
"""Regenerate Figure 4 (English IEEE RA-L):
  (a) 6-Scenario Blind Terrain & 3D Push Robustness (Flat vs Fixed-lambda={0.50,0.65,0.78} vs Adaptive v2 3-seed)
  (b) Pareto Trade-off: Flat-Ground Human Naturalness (KS_leg12 @1.0 m/s) vs 6-Scenario Survival
Reads directly from the single-protocol master audit CSV docs/data/ral_master_metrics.csv!
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(REPO, "docs", "data", "ral_master_metrics.csv")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_master():
    out = {}
    with open(DATA_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["model"]] = r
    return out


def main():
    m = load_master()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.32, 1.05]})

    # Panel (a): 6-scenario survival bars
    scens = [
        ("tb_flat_push_3d", "3D Push\n(Flat)"),
        ("tb_run_push_extreme", "Run Push\n(2.0 m/s)"),
        ("tb_ice_turn_push", "Ice Turn\n(μ=0.18)"),
        ("tb_rough_gravel_5cm", "Rough\n(±4.5 cm)"),
        ("tb_slope_11deg", "Slopes\n(11.3°)"),
        ("tb_curbs_grid_4cm", "Curbs\n(±3.8 cm)"),
        ("tb_mean", "6-Scen\nMean"),
    ]
    x = np.arange(len(scens))
    w = 0.19

    def arr_of(names):
        mat = np.array([[float(m[n][k]) for k, _ in scens] for n in names])
        return mat.mean(axis=0), mat.std(axis=0)

    v_flat, e_flat = arr_of(["Sym-VCAMP-3000", "Sym-VCAMP-3000 (s43)", "Sym-VCAMP-3000 (s44)"])
    v_f50, e_f50 = arr_of(["Fixed-lam-0.50 (s42)", "Fixed-lam-0.50 (s43)", "Fixed-lam-0.50 (s44)"])
    v_f65, e_f65 = arr_of(["Fixed-lam-0.65 (s42)", "Fixed-lam-0.65 (s43)", "Fixed-lam-0.65 (s44)"])
    v_f78, e_f78 = arr_of(["Fixed-lam-0.78 (s42)", "Fixed-lam-0.78 (s43)", "Fixed-lam-0.78 (s44)"])
    v_adp, e_adp = arr_of(["Adaptive-v2 (s42)", "Adaptive-v2 (s43)", "Adaptive-v2 (s44)"])

    ax1.bar(x - 1.6 * w, v_flat, w, yerr=e_flat, capsize=2, label="Sym-VCAMP (Flat, 3-seed)", color="#94A3B8", edgecolor="#475569", lw=0.6)
    ax1.bar(x - 0.6 * w, v_f50, w, yerr=e_f50, capsize=2, label="Fixed-λ=0.50 (3-seed)", color="#FBBF24", edgecolor="#B45309", lw=0.6)
    ax1.bar(x + 0.4 * w, v_f65, w, yerr=e_f65, capsize=2, label="Fixed-λ=0.65 (3-seed)", color="#FB923C", edgecolor="#C2410C", lw=0.6)
    ax1.bar(x + 1.4 * w, v_adp, w, yerr=e_adp, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#065F46"},
            label="Adaptive Sym-VCAMP v2 (Ours, 3-seed)", color="#10B981", edgecolor="#065F46", lw=0.8)

    ax1.axvline(5.5, color="#CBD5E1", linestyle="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scens])
    ax1.set_ylabel("20 s Survival Rate (%)")
    ax1.set_ylim(0, 120)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.set_title("(a) Blind Terrain & 3D Push Robustness (24 envs × 6 scenarios)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    ax1.text(6 + 1.4 * w, v_adp[-1] + e_adp[-1] + 2.2, f"{v_adp[-1]:.1f}%", ha="center", va="bottom",
             fontsize=8.0, fontweight="bold", color="#065F46")
    ax1.text(6 - 0.6 * w, v_f50[-1] + e_f50[-1] + 2.2, f"{v_f50[-1]:.1f}%", ha="center", va="bottom",
             fontsize=7.3, color="#B45309")

    # Panel (b): Pareto Frontier with explicit 3-seed Static-lambda curve (0.50 -> 0.65 -> 0.78)
    def grp_xy(names):
        ks = np.array([float(m[n]["ks_leg12_10"]) for n in names])
        sv = np.array([float(m[n]["tb_mean"]) for n in names])
        return ks, sv, float(ks.mean()), float(ks.std()), float(sv.mean()), float(sv.std())

    f50_k, f50_s, f50_km, f50_ke, f50_sm, f50_se = grp_xy(["Fixed-lam-0.50 (s42)", "Fixed-lam-0.50 (s43)", "Fixed-lam-0.50 (s44)"])
    f65_k, f65_s, f65_km, f65_ke, f65_sm, f65_se = grp_xy(["Fixed-lam-0.65 (s42)", "Fixed-lam-0.65 (s43)", "Fixed-lam-0.65 (s44)"])
    f78_k, f78_s, f78_km, f78_ke, f78_sm, f78_se = grp_xy(["Fixed-lam-0.78 (s42)", "Fixed-lam-0.78 (s43)", "Fixed-lam-0.78 (s44)"])

    # Shaded "Static-lambda naturalness wall" region (KS >= 0.265, min across all 9 static runs)
    ax2.axvspan(0.265, 0.370, color="#FEF3C7", alpha=0.38, zorder=0, label="Static-λ floor (all 9 runs KS ≥ 0.265)")
    ax2.axvline(0.265, color="#D97706", linestyle="--", lw=1.0, alpha=0.75, zorder=1)

    # Static-lambda 3-seed curve with 2D error bars + individual seed scatter
    ax2.scatter(np.concatenate([f50_k, f65_k, f78_k]), np.concatenate([f50_s, f65_s, f78_s]),
                s=22, color="#F59E0B", alpha=0.45, edgecolor="#92400E", lw=0.4, zorder=3)
    ax2.plot([f50_km, f65_km, f78_km], [f50_sm, f65_sm, f78_sm], "--", color="#D97706", lw=1.8, zorder=4)
    ax2.errorbar([f50_km, f65_km, f78_km], [f50_sm, f65_sm, f78_sm],
                 xerr=[f50_ke, f65_ke, f78_ke], yerr=[f50_se, f65_se, f78_se],
                 fmt="o", markersize=7.5, color="#D97706", markeredgecolor="black", markeredgewidth=0.6,
                 ecolor="#B45309", elinewidth=1.0, capsize=2.5, zorder=5,
                 label="Static Fixed-λ (3-seed each: 0.50/0.65/0.78)")
    ax2.annotate("λ=0.50\n(3-seed)", xy=(f50_km, f50_sm), xytext=(-6, -28), textcoords="offset points", ha="center", fontsize=7.5, color="#92400E")
    ax2.annotate("λ=0.65\n(3-seed)", xy=(f65_km, f65_sm), xytext=(-6, 20), textcoords="offset points", ha="center", fontsize=7.6, color="#92400E", fontweight="bold")
    ax2.annotate("λ=0.78\n(3-seed)", xy=(f78_km, f78_sm), xytext=(-26, 15), textcoords="offset points", ha="center", fontsize=7.6, color="#92400E", fontweight="bold")

    # Other baselines (flat 2x2 upgraded to 3-seed mean ± population std; v1 remains single diagnostic run)
    flat_3seed_pts = [
        ("AMP-Base\n(3-seed)", ["AMP-Base-3000", "AMP-Base-3000 (s43)", "AMP-Base-3000 (s44)"], "#DC2626", "v", (6, -18)),
        ("Sym-AMP\n(3-seed)", ["Sym-AMP-3000", "Sym-AMP-3000 (s43)", "Sym-AMP-3000 (s44)"], "#64748B", "s", (6, -8)),
        ("VC-AMP\n(3-seed)", ["VC-AMP-3000", "VC-AMP-3000 (s43)", "VC-AMP-3000 (s44)"], "#64748B", "^", (-46, 10)),
        ("Sym-VCAMP\n(Flat, 3-seed)", ["Sym-VCAMP-3000", "Sym-VCAMP-3000 (s43)", "Sym-VCAMP-3000 (s44)"], "#2563EB", "D", (8, -22)),
    ]
    for lbl, names, col, mk, off in flat_3seed_pts:
        _, _, km_b, ke_b, sm_b, se_b = grp_xy(names)
        ax2.errorbar(km_b, sm_b, xerr=ke_b, yerr=se_b, fmt=mk, markersize=6.8, color=col,
                     markeredgecolor="black", markeredgewidth=0.6, ecolor=col, elinewidth=0.9,
                     capsize=2.0, alpha=0.9, zorder=4)
        ax2.annotate(lbl, xy=(km_b, sm_b), xytext=off, textcoords="offset points", fontsize=7.0, color=col,
                     fontweight="bold" if "Sym-VCAMP" in lbl or "AMP-Base" in lbl else "normal")

    # Adaptive v1 (single diagnostic run)
    ks_v1, sv_v1 = float(m["Adaptive-v1 (Sens.)"]["ks_leg12_10"]), float(m["Adaptive-v1 (Sens.)"]["tb_mean"])
    ax2.scatter(ks_v1, sv_v1, s=75, color="#7C3AED", marker="P", edgecolor="black", lw=0.6, zorder=4)
    ax2.annotate("Adaptive v1\n(Sens.)", xy=(ks_v1, sv_v1), xytext=(8, -10), textcoords="offset points", fontsize=7.2, color="#7C3AED")

    # Adaptive v2 (3 individual seeds + mean)
    adp_names = ["Adaptive-v2 (s42)", "Adaptive-v2 (s43)", "Adaptive-v2 (s44)"]
    adp_ks = np.array([float(m[n]["ks_leg12_10"]) for n in adp_names])
    adp_sv = np.array([float(m[n]["tb_mean"]) for n in adp_names])
    km, ks_std = float(adp_ks.mean()), float(adp_ks.std())
    sm, sv_std = float(adp_sv.mean()), float(adp_sv.std())

    ax2.scatter(adp_ks, adp_sv, s=42, color="#34D399", edgecolor="#065F46", lw=0.6, alpha=0.88, zorder=4)
    ax2.errorbar(km, sm, xerr=ks_std, yerr=sv_std, fmt="*", markersize=15, color="#059669",
                 markeredgecolor="black", markeredgewidth=0.7, ecolor="#065F46", elinewidth=1.2,
                 capsize=3, zorder=5, label="Adaptive v2 (Ours, 3-seed)")
    ax2.annotate(f"Adaptive v2\n(3-seed mean)\n{sm:.1f}% | KS={km:.3f}",
                 xy=(km, sm), xytext=(-68, -48), textcoords="offset points",
                 fontsize=7.6, fontweight="bold", color="#065F46",
                 arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=0.8))

    ax2.set_xlim(0.365, 0.195)  # reversed: right = MORE human-like
    ax2.set_ylim(25, 97)
    ax2.set_xlabel("Flat-Ground Human Naturalness: KS_leg12 @1.0 m/s (→ Better)")
    ax2.set_ylabel("6-Scenario Survival Rate (%)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.set_title("(b) Robustness vs. Naturalness Pareto Trade-off")
    ax2.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(pad=1.2)
    out_pdf = os.path.join(FIG_DIR, "fig4_adaptive_terrain_ablation.pdf")
    out_png = os.path.join(FIG_DIR, "fig4_adaptive_terrain_ablation.png")
    plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved updated Fig 4 ->", out_pdf, "and", out_png)


if __name__ == "__main__":
    main()
