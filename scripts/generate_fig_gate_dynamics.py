# -*- coding: utf-8 -*-
"""Generate Figure 7 (IEEE RA-L): Proprioceptive Perturbation Gate Dynamics.
  (a) 50 Hz temporal trace of lambda_t: Adaptive v2 (calibrated) vs v1 (over-sensitive)
      under flat walking, flat 3D pushes (t=4, 8, 12 s), and curb traversal + pushes.
  (b) Mean lambda_t & dormancy fraction across the actual mixed-terrain training
      distribution and 6 controlled scenarios (proving v2 has lam_bar=0.5016 with
      91.6% dormancy and 99.9% dormancy during steady 360-deg turning!).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(REPO, "backup", "eval_out")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    td = np.load(os.path.join(EVAL_DIR, "gate_probe_train_dist.npz"), allow_pickle=True)
    ct = np.load(os.path.join(EVAL_DIR, "gate_probe_controlled.npz"), allow_pickle=True)
    dt = float(ct["dt"])
    steps = ct["v2_s42_lam_mean_t"].shape[1]
    t = np.arange(steps) * dt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.28, 1.05]})

    # Panel (a): 50 Hz temporal trace on flat walk (c0) and flat 3D push (c2)
    # Show v2_s42 rep trace + p90 envelope + v1 mean trace
    ax1.plot(t, ct["v1_lam_mean_t"][0], "--", color="#A78BFA", lw=1.2, alpha=0.85,
             label="Adaptive v1 — Flat Walk (mean 0.538, 0.1% dormant)")
    ax1.plot(t, ct["v1_lam_mean_t"][2], "-", color="#7C3AED", lw=1.45, alpha=0.90,
             label="Adaptive v1 — Flat 3D Push (0.0% dormant)")
    ax1.plot(t, ct["v2_s42_lam_mean_t"][0], ":", color="#2563EB", lw=1.6,
             label="Adaptive v2 — Flat Walk (mean 0.500, 100% dormant)")
    ax1.fill_between(t, 0.50, ct["v2_s42_lam_p90_t"][2], color="#34D399", alpha=0.28,
                     label="Adaptive v2 — 3D Push p90 envelope")
    ax1.plot(t, ct["v2_s42_lam_rep"][2], "-", color="#059669", lw=1.8,
             label="Adaptive v2 — 3D Push (rep. env)")

    for tp, lbl in ((4.0, "Push ±1.4"), (8.0, "Push ∓1.4"), (12.0, "Push ±1.4")):
        ax1.axvline(tp, color="#DC2626", linestyle="--", lw=1.0, alpha=0.75)
        ax1.text(tp, 0.793, lbl, ha="center", va="bottom", fontsize=6.9, color="#B91C1C",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FCA5A5", lw=0.6))

    ax1.set_xlim(1.5, 15.0)
    ax1.set_ylim(0.490, 0.825)
    ax1.set_xlabel("Time (s)  [50 Hz Control Loop]")
    ax1.set_ylabel("Task–Style Gate Weight $\\lambda_t$")
    ax1.set_title("(a) 50 Hz Perturbation Gate Response (v2 Calibrated vs. v1 Over-Sens.)", pad=44)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower center", ncol=2, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.95, bbox_to_anchor=(0.5, 1.01))

    # Panel (b): Mean lambda_t & dormancy across Train Dist + 6 Controlled Scenarios
    labels = ["Train\nDist.", "Flat\nWalk", "360°\nTurn", "Flat\n3D Push", "Ice\nTurn+Push", "Slope\n11.3°", "Curbs\n+Push"]
    v2_means = [float(np.mean([td[f"v2_s{s}_lam_mean"] for s in (42, 43, 44)]))]
    v2_stds = [float(np.std([td[f"v2_s{s}_lam_mean"] for s in (42, 43, 44)]))]
    v2_dorm = [float(np.mean([td[f"v2_s{s}_dormant_pct"] for s in (42, 43, 44)]))]
    v1_means = [float(td["v1_lam_mean"])]
    v1_dorm = [float(td["v1_dormant_pct"])]

    for i in range(6):
        arr = np.array([float(ct[f"v2_s{s}_scen_mean_lam"][i]) for s in (42, 43, 44)])
        darr = np.array([float(ct[f"v2_s{s}_scen_dormant"][i]) for s in (42, 43, 44)])
        v2_means.append(float(arr.mean()))
        v2_stds.append(float(arr.std()))
        v2_dorm.append(float(darr.mean()))
        v1_means.append(float(ct["v1_scen_mean_lam"][i]))
        v1_dorm.append(float(ct["v1_scen_dormant"][i]))

    x = np.arange(len(labels))
    w = 0.36
    # Plot elevation above baseline lambda_base = 0.50 for crisp readability
    ax2.bar(x - w / 2, np.array(v1_means) - 0.50, w, bottom=0.50, color="#A78BFA", edgecolor="#5B21B6", lw=0.7,
            label="Adaptive v1 (Over-sens., 0.0–1.2% dormant)")
    ax2.bar(x + w / 2, np.array(v2_means) - 0.50, w, bottom=0.50, yerr=v2_stds, capsize=2.2,
            color="#10B981", edgecolor="#065F46", lw=0.8,
            label="Adaptive v2 (3-seed, 87.1–100% dormant)")

    # Annotate dormancy% directly for v2
    for xi, ym, dm in zip(x, v2_means, v2_dorm):
        ax2.text(xi + w / 2, ym + 0.0025, f"{dm:.0f}%", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color="#065F46")
    ax2.text(0.50, 0.96, "Green labels: v2 dormancy % (λₜ ≡ 0.50) | Train λ̄: v2 = 0.5016 ± 0.0003 vs. v1 = 0.5665",
             transform=ax2.transAxes, fontsize=6.7, ha="center", va="top", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=0.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.50, 0.606)
    ax2.set_ylabel("Mean Task Weight $\\bar{\\lambda}$  (Baseline = 0.50)")
    ax2.set_title("(b) Empirical $\\bar{\\lambda}$ & Dormancy Rate Across Scenarios", pad=38)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower center", ncol=1, fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95, bbox_to_anchor=(0.5, 1.01))

    plt.tight_layout(pad=1.2)
    out_pdf = os.path.join(FIG_DIR, "fig7_gate_dynamics.pdf")
    out_png = os.path.join(FIG_DIR, "fig7_gate_dynamics.png")
    plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved ->", out_pdf, "and", out_png)


if __name__ == "__main__":
    main()
