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

    v_flat, _ = arr_of(["Sym-VCAMP-3000"])
    v_f50, e_f50 = arr_of(["Fixed-lam-0.50 (s42)", "Fixed-lam-0.50 (s43)"])
    v_f65, _ = arr_of(["Fixed-lam-0.65 (s42)"])
    v_f78, _ = arr_of(["Fixed-lam-0.78 (s42)"])
    v_adp, e_adp = arr_of(["Adaptive-v2 (s42)", "Adaptive-v2 (s43)", "Adaptive-v2 (s44)"])

    ax1.bar(x - 1.6 * w, v_flat, w, label="Sym-VCAMP (Flat)", color="#94A3B8", edgecolor="#475569", lw=0.6)
    ax1.bar(x - 0.6 * w, v_f50, w, yerr=e_f50, capsize=2, label="Fixed-λ=0.50 (2-seed)", color="#FBBF24", edgecolor="#B45309", lw=0.6)
    ax1.bar(x + 0.4 * w, v_f65, w, label="Fixed-λ=0.65 (Static Mid)", color="#FB923C", edgecolor="#C2410C", lw=0.6)
    ax1.bar(x + 1.4 * w, v_adp, w, yerr=e_adp, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#065F46"},
            label="Adaptive Sym-VCAMP v2 (Ours, 3-seed)", color="#10B981", edgecolor="#065F46", lw=0.8)

    ax1.axvline(5.5, color="#CBD5E1", linestyle="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scens])
    ax1.set_ylabel("20 s Survival Rate (%)")
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.set_title("(a) Blind Terrain & 3D Push Robustness (24 envs × 6 scenarios)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    ax1.text(6 + 1.4 * w, v_adp[-1] + e_adp[-1] + 2.2, f"{v_adp[-1]:.1f}%", ha="center", va="bottom",
             fontsize=8.0, fontweight="bold", color="#065F46")
    ax1.text(6 - 0.6 * w, v_f50[-1] + e_f50[-1] + 2.2, f"{v_f50[-1]:.1f}%", ha="center", va="bottom",
             fontsize=7.3, color="#B45309")

    # Panel (b): Pareto Frontier with explicit Static-lambda curve (0.50 -> 0.65 -> 0.78)
    # Shaded "Static-lambda naturalness wall" region (KS >= 0.288)
    ax2.axvspan(0.288, 0.370, color="#FEF3C7", alpha=0.38, zorder=0, label="Static-λ ceiling (KS ≥ 0.288)")
    ax2.axvline(0.288, color="#D97706", linestyle="--", lw=1.0, alpha=0.75, zorder=1)

    # Static-lambda curve
    f50_ks = np.mean([float(m[n]["ks_leg12_10"]) for n in ["Fixed-lam-0.50 (s42)", "Fixed-lam-0.50 (s43)"]])
    f50_sv = np.mean([float(m[n]["tb_mean"]) for n in ["Fixed-lam-0.50 (s42)", "Fixed-lam-0.50 (s43)"]])
    f65_ks, f65_sv = float(m["Fixed-lam-0.65 (s42)"]["ks_leg12_10"]), float(m["Fixed-lam-0.65 (s42)"]["tb_mean"])
    f78_ks, f78_sv = float(m["Fixed-lam-0.78 (s42)"]["ks_leg12_10"]), float(m["Fixed-lam-0.78 (s42)"]["tb_mean"])

    ax2.plot([f50_ks, f65_ks, f78_ks], [f50_sv, f65_sv, f78_sv], "o--", color="#D97706", lw=2.0, ms=8,
             markeredgecolor="black", markeredgewidth=0.6, zorder=4, label="Static Fixed-λ sweep (0.50/0.65/0.78)")
    ax2.annotate("λ=0.50\n(2-seed)", xy=(f50_ks, f50_sv), xytext=(-4, -25), textcoords="offset points", ha="center", fontsize=7.6, color="#92400E")
    ax2.annotate("λ=0.65", xy=(f65_ks, f65_sv), xytext=(12, 6), textcoords="offset points", fontsize=7.8, color="#92400E", fontweight="bold")
    ax2.annotate("λ=0.78", xy=(f78_ks, f78_sv), xytext=(-26, -14), textcoords="offset points", fontsize=7.8, color="#92400E", fontweight="bold")

    # Other baselines
    other_pts = [
        ("AMP-Base", "AMP-Base-3000", "#DC2626", "v", (6, -12)),
        ("Sym-AMP", "Sym-AMP-3000", "#64748B", "s", (6, -6)),
        ("VC-AMP", "VC-AMP-3000", "#64748B", "^", (6, 4)),
        ("Sym-VCAMP\n(Flat)", "Sym-VCAMP-3000", "#2563EB", "D", (8, -12)),
        ("Adaptive v1\n(Sens.)", "Adaptive-v1 (Sens.)", "#7C3AED", "P", (8, -10)),
    ]
    for lbl, key, col, mk, off in other_pts:
        ks, sv = float(m[key]["ks_leg12_10"]), float(m[key]["tb_mean"])
        ax2.scatter(ks, sv, s=75, color=col, marker=mk, edgecolor="black", lw=0.6, zorder=4)
        ax2.annotate(lbl, xy=(ks, sv), xytext=off, textcoords="offset points", fontsize=7.4, color=col,
                     fontweight="bold" if "Sym-VCAMP" in lbl or "AMP-Base" in lbl else "normal")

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
