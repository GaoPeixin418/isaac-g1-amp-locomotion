# -*- coding: utf-8 -*-
"""Generate Figure 8 (IEEE RA-L): Zero-Shot MuJoCo Sim2Real Gap Stress Curves (2x3).
  Top row    : 15 s Push-Recovery Survival (%)
  Bottom row : Steady Velocity Tracking MAE (m/s)
  Columns    : (a) Actuator Latency (0-40 ms), (b) IMU+Encoder Noise (0x-3x), (c) Torque Derating (100%-70%)
Reads docs/data/mujoco_sim2real_gap_stress.csv (all 4 terrain groups x 3 seeds = 12 models).
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(REPO, "docs", "data", "mujoco_sim2real_gap_stress.csv")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    rows = list(csv.DictReader(open(DATA_CSV, encoding="utf-8")))
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.1,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    groups = [
        ("Fixed-lam-0.50", "Fixed-λ=0.50 (3-seed)", "#F59E0B", "s", "--"),
        ("Fixed-lam-0.65", "Fixed-λ=0.65 (3-seed)", "#EA580C", "^", "--"),
        ("Fixed-lam-0.78", "Fixed-λ=0.78 (3-seed)", "#64748B", "o", "-."),
        ("Adaptive-v2",    "Adaptive v2 (Ours, 3-seed)", "#059669", "*", "-"),
    ]
    panels = [
        ("delay_ms",     [0, 10, 20, 30, 40],   "Actuator Latency (ms)",           "(a) Control / Action Delay"),
        ("noise_scale",  [0, 1, 2, 3],          "Sensor Noise Scale (× typical)",  "(b) IMU + Encoder Noise"),
        ("torque_scale", [1.0, 0.9, 0.8, 0.7],  "Motor Torque Scale",              "(c) Torque Derating"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.8, 5.5), sharex="col")
    for c, (axis_key, vals, xlabel, title) in enumerate(panels):
        ax_s, ax_m = axes[0, c], axes[1, c]
        for g_key, g_lbl, col, mk, ls in groups:
            s_m, s_e, e_m, e_e = [], [], [], []
            for v in vals:
                s_arr = np.array([float(r["surv_pct"]) for r in rows if r["group"] == g_key and r["axis"] == axis_key and abs(float(r["value"]) - v) < 1e-6])
                e_arr = np.array([float(r["vel_mae"]) for r in rows if r["group"] == g_key and r["axis"] == axis_key and abs(float(r["value"]) - v) < 1e-6])
                s_m.append(s_arr.mean()); s_e.append(s_arr.std(ddof=0))
                e_m.append(e_arr.mean()); e_e.append(e_arr.std(ddof=0))
            s_m, s_e = np.array(s_m), np.array(s_e)
            e_m, e_e = np.array(e_m), np.array(e_e)
            ms = 8.5 if mk == "*" else 5.2
            lw = 2.0 if g_key == "Adaptive-v2" else 1.35
            z = 4 if g_key == "Adaptive-v2" else 3
            al = 0.16 if g_key == "Adaptive-v2" else 0.08

            ax_s.plot(vals, s_m, ls, marker=mk, markersize=ms, color=col, lw=lw, label=g_lbl, zorder=z)
            ax_s.fill_between(vals, np.clip(s_m - s_e, 0, 105), np.clip(s_m + s_e, 0, 105), color=col, alpha=al, zorder=1)
            ax_m.plot(vals, e_m, ls, marker=mk, markersize=ms, color=col, lw=lw, zorder=z)
            ax_m.fill_between(vals, np.clip(e_m - e_e, 0, None), e_m + e_e, color=col, alpha=al, zorder=1)

        ax_s.set_title(title)
        ax_s.set_ylim(55, 106)
        ax_s.grid(True, linestyle=":", alpha=0.55)
        ax_m.set_xlabel(xlabel)
        ax_m.set_xticks(vals)
        if axis_key == "torque_scale":
            ax_m.invert_xaxis()
            ax_m.set_xticklabels(["100%", "90%", "80%", "70%"])
            ax_m.set_ylim(0.0, 0.43)
        elif axis_key == "noise_scale":
            ax_m.set_xticklabels(["0×", "1×", "2×", "3×"])
            ax_m.set_ylim(0.0, 0.36)
        else:
            ax_m.set_ylim(0.0, 0.80)
        ax_m.grid(True, linestyle=":", alpha=0.55)

    axes[0, 0].set_ylabel("15 s Survival Rate (%) ↑")
    axes[1, 0].set_ylabel("Velocity MAE (m/s) ↓")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02),
               frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.955], pad=0.95)
    out_pdf = os.path.join(FIG_DIR, "fig8_mujoco_sim2real_gap.pdf")
    out_png = os.path.join(FIG_DIR, "fig8_mujoco_sim2real_gap.png")
    plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved 2x3 ->", out_pdf, "and", out_png)


if __name__ == "__main__":
    main()
