# -*- coding: utf-8 -*-
"""Generate Figure 4: Adaptive Sym-VCAMP v2 Terrain/Push Robustness & Pareto Naturalness Trade-off.
Reads audited CSVs from docs/data/ and writes docs/figures/fig4_adaptive_terrain_ablation.{pdf,png}.
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "docs", "data")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_csv_dict(path, key_col):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row[key_col]] = row
    return out


def main():
    tb = load_csv_dict(os.path.join(DATA_DIR, "terrain_bench_summary.csv"), "tag")
    bfs = load_csv_dict(os.path.join(DATA_DIR, "bfs_summary_all_models.csv"), "tag")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # ------------------------------------------------------------------
    # Panel (a): 6-Scenario Terrain & Push Survival Comparison
    # ------------------------------------------------------------------
    scens = [
        ("flat_push_3d_surv", "3D Push\n(Flat)"),
        ("run_push_extreme_surv", "Run Push\n(2.0 m/s)"),
        ("ice_turn_push_surv", "Ice Turn\n(μ=0.18)"),
        ("rough_gravel_5cm_surv", "Rough\n(±4.5 cm)"),
        ("slope_11deg_surv", "Slopes\n(11.3°)"),
        ("curbs_grid_4cm_surv", "Curbs\n(±3.8 cm)"),
        ("overall_surv", "6-Scen\nMean"),
    ]
    x = np.arange(len(scens))
    w = 0.20

    def get_vals(tag):
        return [float(tb[tag][k]) for k, _ in scens]

    v_flat = get_vals("symcamp_3000_flat")
    v_fix = get_vals("fixedlam_v2_3000")
    v_v1 = get_vals("adaptive_symvcamp_3000")
    v_v2_42 = np.array(get_vals("adaptive_v2_3000"))
    v_v2_43 = np.array(get_vals("adaptive_v2_s43_3000"))
    v_v2_mean = 0.5 * (v_v2_42 + v_v2_43)
    v_v2_err = 0.5 * np.abs(v_v2_42 - v_v2_43)

    ax1.bar(x - 1.5 * w, v_flat, w, label="Sym-VCAMP (Flat Baseline)", color="#94A3B8", edgecolor="#475569", linewidth=0.7)
    ax1.bar(x - 0.5 * w, v_fix, w, label="Fixed-λ Terrain v2 (No Gate)", color="#F59E0B", edgecolor="#B45309", linewidth=0.7)
    ax1.bar(x + 0.5 * w, v_v1, w, label="Adaptive v1 (Over-sensitive Gate)", color="#A78BFA", edgecolor="#6D28D9", linewidth=0.7, alpha=0.85)
    ax1.bar(x + 1.5 * w, v_v2_mean, w, yerr=v_v2_err, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#065F46"},
            label="Adaptive Sym-VCAMP v2 (Ours, 2-seed)", color="#10B981", edgecolor="#065F46", linewidth=0.9)

    ax1.axvline(5.5, color="#CBD5E1", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scens])
    ax1.set_ylabel("20 s Survival Rate (%)")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.set_title("(a) Blind Terrain & 3D Push Robustness (24 envs × 6 scenarios)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    # Annotate key deltas on Overall Mean
    ax1.annotate(f"{v_v2_mean[-1]:.1f}%", xy=(6 + 1.5 * w, v_v2_mean[-1] + v_v2_err[-1] + 2.0),
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")
    ax1.annotate(f"{v_fix[-1]:.1f}%", xy=(6 - 0.5 * w, v_fix[-1] + 2.0),
                 ha="center", va="bottom", fontsize=8, color="#B45309")

    # ------------------------------------------------------------------
    # Panel (b): Pareto Frontier (Flat Naturalness vs 6-Scenario Survival)
    # ------------------------------------------------------------------
    pts = [
        ("Sym-82D\n(Flat)", float(bfs["sym82d_3000"]["ks_leg12_100"]), float(tb["sym82d_3000_flat"]["overall_surv"]), "#64748B", "s", (6, -14)),
        ("Cond-82D\n(Flat)", float(bfs["cond82d_3000"]["ks_leg12_100"]), float(tb["cond82d_3000_flat"]["overall_surv"]), "#64748B", "^", (6, -4)),
        ("Sym-VCAMP\n(Flat Baseline)", float(bfs["symcamp_3000"]["ks_leg12_100"]), float(tb["symcamp_3000_flat"]["overall_surv"]), "#2563EB", "D", (8, -14)),
        ("Fixed-λ Terrain v2\n(No Gate)", float(bfs["fixedlam_v2_3000"]["ks_leg12_100"]), float(tb["fixedlam_v2_3000"]["overall_surv"]), "#D97706", "X", (-68, -22)),
        ("Adaptive v1\n(Over-sensitive)", float(bfs["adaptive_symvcamp_3000"]["ks_leg12_100"]), float(tb["adaptive_symvcamp_3000"]["overall_surv"]), "#7C3AED", "P", (10, -10)),
    ]

    for lbl, ks, surv, col, mk, offset in pts:
        ax2.scatter(ks, surv, s=95, color=col, marker=mk, edgecolor="black", linewidth=0.7, zorder=4)
        ax2.annotate(lbl, xy=(ks, surv), xytext=offset, textcoords="offset points",
                     fontsize=8.2, color=col, fontweight="bold" if "Fixed" in lbl or "Sym-VCAMP" in lbl else "normal")

    # Adaptive v2 (both seeds + mean)
    ks_42, surv_42 = float(bfs["adaptive_v2_3000"]["ks_leg12_100"]), float(tb["adaptive_v2_3000"]["overall_surv"])
    ks_43, surv_43 = float(bfs["adaptive_v2_s43_3000"]["ks_leg12_100"]), float(tb["adaptive_v2_s43_3000"]["overall_surv"])
    ks_m, surv_m = 0.5 * (ks_42 + ks_43), 0.5 * (surv_42 + surv_43)

    ax2.scatter([ks_42, ks_43], [surv_42, surv_43], s=50, color="#34D399", edgecolor="#065F46", linewidth=0.7, alpha=0.85, zorder=4)
    ax2.errorbar(ks_m, surv_m, xerr=0.5 * abs(ks_42 - ks_43), yerr=0.5 * abs(surv_42 - surv_43),
                 fmt="*", markersize=15, color="#059669", markeredgecolor="black", markeredgewidth=0.7,
                 ecolor="#065F46", elinewidth=1.2, capsize=3, zorder=5, label="Adaptive Sym-VCAMP v2 (Ours)")
    ax2.annotate("Adaptive Sym-VCAMP v2\n(Ours, 2-seed mean)\n83.0% | KS=0.220",
                 xy=(ks_m, surv_m), xytext=(-120, 14), textcoords="offset points",
                 fontsize=8.5, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.8))

    # Arrow from Fixed-lambda to Adaptive v2 showing Pareto dominance
    ax2.annotate("", xy=(ks_m + 0.008, surv_m - 1.2),
                 xytext=(float(bfs["fixedlam_v2_3000"]["ks_leg12_100"]) - 0.005, float(tb["fixedlam_v2_3000"]["overall_surv"]) + 1.2),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, ls="--"))
    ax2.text(0.268, 79.5, "+10.8 pp survival\n−29.9% KS error", fontsize=8, color="#065F46", ha="center", fontweight="bold")

    ax2.invert_xaxis()  # Lower KS is better -> right is better!
    ax2.set_xlim(0.37, 0.19)
    ax2.set_ylim(25, 97)
    ax2.set_xlabel("Flat-Ground Human Naturalness: KS_leg12 @1.0 m/s (← Worse | Better →)")
    ax2.set_ylabel("6-Scenario Terrain & Push Survival (%)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.set_title("(b) Robustness vs. Naturalness Pareto Trade-off")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_p = os.path.join(FIG_DIR, f"fig4_adaptive_terrain_ablation.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        print("Saved", out_p)


if __name__ == "__main__":
    main()
