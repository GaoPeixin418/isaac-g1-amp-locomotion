"""Generate publication-grade 3-panel Figure 6 from local MuJoCo push-robustness & extended naturalness CSVs.

Output:
  docs/figures/fig6_mujoco_push_curves.png (and .pdf)
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(r"D:\Projects\isaac-g1-amp-locomotion")
DATA = REPO / "docs" / "data"
OUT = REPO / "docs" / "figures"


def read_csv(name):
    with open(DATA / name, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    str_rows = read_csv("mujoco_push_strength_sweep.csv")
    dir_rows = read_csv("mujoco_push_direction_sweep.csv")
    nat_rows = read_csv("mujoco_extended_naturalness.csv")

    fig = plt.figure(figsize=(14.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Colors
    C_FLAT = "#64748B"
    C_FIX = "#D97706"
    C_ADP = "#9E1B22"

    # ------------------------------------------------------------------
    # Panel A: Push-Strength Decay Curve (0.6 - 2.1 m/s)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(1, 3, 1)
    mags = [0.6, 0.9, 1.2, 1.5, 1.8, 2.1]

    def get_curve(model_names):
        vals = []
        for m in mags:
            sub = [float(r["survival_pct"]) for r in str_rows
                   if r["model"] in model_names and abs(float(r["push_mps"]) - m) < 1e-6]
            vals.append((np.mean(sub), np.std(sub)))
        return np.array([v[0] for v in vals]), np.array([v[1] for v in vals])

    y_flat, _ = get_curve(["Flat Sym-VCAMP"])
    y_fix, _ = get_curve(["Fixed-lam v2 (s42)"])
    y_adp, e_adp = get_curve(["Adaptive v2 (s42)", "Adaptive v2 (s43)"])

    ax1.plot(mags, y_flat, "o--", color=C_FLAT, lw=2.0, ms=6, label="Flat Sym-VCAMP")
    ax1.plot(mags, y_fix, "s-.", color=C_FIX, lw=2.2, ms=6, label="Fixed-λ Terrain v2")
    ax1.errorbar(mags, y_adp, yerr=e_adp, fmt="D-", color=C_ADP, lw=2.6, ms=6.5,
                 capsize=3.5, label="Adaptive Sym-VCAMP v2 (2-seed)")
    ax1.fill_between(mags, y_adp - e_adp, np.minimum(100, y_adp + e_adp), color=C_ADP, alpha=0.14)

    ax1.annotate("+31.3 pp at 2.1 m/s", xy=(2.1, y_adp[-1]), xytext=(1.32, 62),
                 arrowprops=dict(arrowstyle="->", color=C_ADP, lw=1.3),
                 fontsize=8.5, fontweight="bold", color=C_ADP,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_ADP, alpha=0.92))

    ax1.set_title("(a) Lateral Push-Strength Sweep (MuJoCo)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Lateral Impulse Magnitude Δv (m/s)", fontsize=9.5)
    ax1.set_ylabel("16s Survival Rate (%)", fontsize=9.5)
    ax1.set_xticks(mags)
    ax1.set_ylim(-5, 108)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: 8-Direction Polar Push Radar (1.5 m/s)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(1, 3, 2, projection="polar")
    angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    theta = np.radians(angles_deg + [angles_deg[0]])

    def get_polar(model_names):
        vals = []
        for a in angles_deg:
            sub = [float(r["survival_pct"]) for r in dir_rows
                   if r["model"] in model_names and int(r["angle_deg"]) == a]
            vals.append(np.mean(sub))
        vals.append(vals[0])
        return np.array(vals)

    p_flat = get_polar(["Flat Sym-VCAMP"])
    p_fix = get_polar(["Fixed-lam v2 (s42)"])
    p_adp = get_polar(["Adaptive v2 (s42)", "Adaptive v2 (s43)"])

    ax2.plot(theta, p_flat, "o--", color=C_FLAT, lw=1.8, ms=4.5, label="Flat Sym-VCAMP")
    ax2.plot(theta, p_fix, "s-.", color=C_FIX, lw=2.0, ms=4.5, label="Fixed-λ Terrain v2")
    ax2.plot(theta, p_adp, "D-", color=C_ADP, lw=2.4, ms=5.0, label="Adaptive v2 (2-seed)")
    ax2.fill(theta, p_adp, color=C_ADP, alpha=0.15)
    ax2.set_theta_zero_location("E")
    ax2.set_xticks(np.radians(angles_deg))
    ax2.set_xticklabels(["0°\n(Fwd)", "45°", "90°\n(Left)", "135°", "180°\n(Bwd)", "225°", "270°\n(Right)", "315°"], fontsize=8.0)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([25, 50, 75, 100])
    ax2.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7.5)
    ax2.set_title("(b) 8-Direction Push Polar Map (1.5 m/s)", fontsize=10.5, fontweight="bold", pad=14)

    # ------------------------------------------------------------------
    # Panel C: Whole-Body Naturalness (KS_leg12, KS_upper17, KS_all29)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(1, 3, 3)
    metrics = ["ks_leg12", "ks_upper17", "ks_all29"]
    labels = ["Lower-Body\n(12-DOF Leg)", "Upper-Body\n(17-DOF Torso/Arm)", "Whole-Body\n(29-DOF All)"]

    def get_nat(model_names):
        means, stds = [], []
        for k in metrics:
            sub = [float(r[k]) for r in nat_rows if r["model"] in model_names]
            means.append(np.mean(sub))
            stds.append(np.std(sub))
        return np.array(means), np.array(stds)

    n_flat, _ = get_nat(["Flat Sym-VCAMP"])
    n_fix, _ = get_nat(["Fixed-lam v2 (s42)"])
    n_adp, ne_adp = get_nat(["Adaptive v2 (s42)", "Adaptive v2 (s43)"])

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax3.bar(x - w, n_flat, w, color=C_FLAT, alpha=0.85, label="Flat Sym-VCAMP")
    b2 = ax3.bar(x, n_fix, w, color=C_FIX, alpha=0.88, label="Fixed-λ Terrain v2")
    b3 = ax3.bar(x + w, n_adp, w, yerr=ne_adp, capsize=3, color=C_ADP, alpha=0.92, label="Adaptive v2 (2-seed)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax3.set_title("(c) Whole-Body Naturalness vs AMASS/ACCAD (KS↓)", fontsize=10.5, fontweight="bold", pad=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_ylabel("Mean KS Distance to Human Mocap (↓ Better)", fontsize=9.2)
    ax3.set_ylim(0, 0.70)
    ax3.grid(True, axis="y", ls="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(pad=1.2)
    png_path = OUT / "fig6_mujoco_push_curves.png"
    pdf_path = OUT / "fig6_mujoco_push_curves.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png_path, "and", pdf_path)


if __name__ == "__main__":
    main()
