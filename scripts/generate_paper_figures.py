# -*- coding: utf-8 -*-
"""Generate publication-quality figures (PDF + 300-DPI PNG) for the G1 AMP paper.

All numbers are loaded directly from docs/data/*.csv (zero hardcoded estimates,
except the verified offline discriminator mirror-test summary from Table 1).

Outputs in docs/figures/:
  1. fig1_symmetry_breakthrough.{pdf,png}
     (a) Offline discriminator mirror bias (v2.3-2999 vs A2-2999)
     (b) Gait asymmetry (legAI & hipAI at 1.0 m/s) across models, highlighting
         Sym-CAMP breaking the 67.5% hipAI wall down to 50.4%.
  2. fig2_sweep_and_naturalness.{pdf,png}
     (a) hipAI vs command speed (0.5-3.0 m/s, excluding cmd_dev > 0.1 points)
     (b) Speed-matched objective naturalness (KS_leg mean across clean speeds)
  3. fig3_omni_coverage_heatmap.{pdf,png}
     Omnidirectional command coverage comparison heatmap across 5 models.
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "docs", "data")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic styling (IEEE / RSS / ICRA friendly)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_csv(name):
    path = os.path.join(DATA_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_sweep_row(name, v_target=1.0):
    for r in load_csv(name):
        if abs(float(r["v_cmd"]) - v_target) < 1e-6:
            return r
    return None


def make_fig1():
    """Fig 1: Discriminator Mirror Bias + Gait Asymmetry @1.0 m/s."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.0, 1.55]})

    # --- Panel (a): Discriminator Mirror Bias ---
    models_a = ["v2.3-2999\n(Baseline)", "A2-2999\n(Sym-Disc)"]
    orig_rew = [0.9273, 0.9035]   # LSGAN reward: clip(1 - 0.25*(logit-1)^2, 0, 1)
    # Wait: compute exact LSGAN reward from Table 1 logits? Use exact reported values for v2.3,
    # and plot Logits directly since Table 1 has exact logits for both!
    orig_logit = [0.5027, 0.4552]
    mirr_logit = [0.1256, 0.4481]

    x = np.arange(len(models_a))
    w = 0.32
    b1 = ax1.bar(x - w / 2, orig_logit, w, label="Original Demo Windows",
                 color="#2B6CB0", edgecolor="white", linewidth=0.8)
    b2 = ax1.bar(x + w / 2, mirr_logit, w, label="Mirrored Demo Windows",
                 color="#ED8936", edgecolor="white", linewidth=0.8)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"+{h:.3f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Annotate bias drop cleanly in open space
    ax1.annotate("Bias: -14.5%\n(Δlogit = 0.377)", xy=(0.16, 0.165), xytext=(0.30, 0.34),
                 ha="center", fontsize=8, color="#C53030", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.2))
    ax1.annotate("Bias: -0.2%\n(Δlogit = 0.007)", xy=(1.16, 0.49), xytext=(1.02, 0.57),
                 ha="center", fontsize=8, color="#2F855A", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#2F855A", lw=1.2))

    ax1.set_xticks(x)
    ax1.set_xticklabels(models_a)
    ax1.set_ylim(0, 0.74)
    ax1.set_ylabel("Discriminator Mean Logit (4,613 windows)")
    ax1.set_title("(a) Discriminator Mirror Bias Diagnosis")
    ax1.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.92, fontsize=7.8)

    # --- Panel (b): Gait Asymmetry @1.0 m/s ---
    # Load directly from sweep11 CSVs
    specs = [
        ("v2.3-1599\n(Start)", "sweep11_1599.csv"),
        ("v2.3-2999\n(Base)", "sweep11_2999.csv"),
        ("A2-2999\n(Sym-Disc)", "sweep11_a2_2999.csv"),
        ("A3-2200\n(No-Pen)", "sweep11_a3_2200.csv"),
        ("B-Omni V1\n(82D)", "sweep11_b_omni_1800.csv"),
        ("B-Omni V3\n(No-Hop)", "sweep11_b_omni_v3_1999.csv"),
        ("Sym-CAMP\n(1800, Ours)", "sweep11_symcamp_1800.csv"),
    ]
    labels, leg_ai, hip_ai = [], [], []
    for lbl, fname in specs:
        r = get_sweep_row(fname, 1.0)
        labels.append(lbl)
        leg_ai.append(float(r["legAI"]))
        hip_ai.append(float(r["hipAI"]))

    x2 = np.arange(len(labels))
    w2 = 0.36
    c_leg = ["#718096"] * 6 + ["#2B6CB0"]
    c_hip = ["#CBD5E0"] * 6 + ["#E53E3E"]
    # Give cleaner uniform palette with highlight on Sym-CAMP
    b_leg = ax2.bar(x2 - w2 / 2, leg_ai, w2, label="legAI @ 1.0 m/s (%)",
                    color=["#4A90D9"] * 6 + ["#1A365D"], edgecolor="white", linewidth=0.8)
    b_hip = ax2.bar(x2 + w2 / 2, hip_ai, w2, label="hipAI @ 1.0 m/s (%)",
                    color=["#F6AD55"] * 6 + ["#C53030"], edgecolor="white", linewidth=0.8)

    # Horizontal dashed wall at 67.5%
    ax2.axhline(67.5, color="#9B2C2C", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.annotate("Prior hipAI plateau (~67.5%)", xy=(5.7, 67.5), xytext=(4.35, 76.5),
                 ha="center", fontsize=7.8, color="#9B2C2C", style="italic",
                 arrowprops=dict(arrowstyle="->", color="#9B2C2C", lw=0.9))

    for i, (bl, bh) in enumerate(zip(b_leg, b_hip)):
        hl, hh = bl.get_height(), bh.get_height()
        fw = "bold" if i == len(labels) - 1 else "normal"
        ax2.text(bl.get_x() + bl.get_width() / 2, hl + 1.0, f"{hl:.1f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight=fw)
        ax2.text(bh.get_x() + bh.get_width() / 2, hh + 1.0, f"{hh:.1f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight=fw,
                 color="#C53030" if i == len(labels) - 1 else "black")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Asymmetry Index AI (%)  [Lower is Better]")
    ax2.set_title("(b) Gait Asymmetry @ 1.0 m/s: Sym-CAMP Breaks the hipAI Wall")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_symmetry_breakthrough.{ext}"))
    plt.close(fig)
    print("Saved fig1_symmetry_breakthrough.{pdf,png}")


def make_fig2():
    """Fig 2: Speed Sweep hipAI Curves + Objective Naturalness (KS_leg)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})

    # --- Panel (a): hipAI vs Command Speed (clean points with cmd_dev < 0.1) ---
    curves = [
        ("v2.3-2999 (Base)", "sweep11_2999.csv", "#718096", "--", "o"),
        ("A2-2999 (Sym-Disc)", "sweep11_a2_2999.csv", "#3182CE", "-.", "s"),
        ("A3-2200 (No-Pen)", "sweep11_a3_2200.csv", "#38A169", ":", "^"),
        ("B-Omni V1 (1800)", "sweep11_b_omni_1800.csv", "#D69E2E", "--", "D"),
        ("B-Omni V3 (1999)", "sweep11_b_omni_v3_1999.csv", "#805AD5", ":", "v"),
        ("Sym-CAMP (1800, Ours)", "sweep11_symcamp_1800.csv", "#C53030", "-", "o"),
    ]
    for label, fname, color, ls, mk in curves:
        rows = load_csv(fname)
        vs, hs = [], []
        for r in rows:
            if float(r["cmd_dev"]) < 0.1:
                vs.append(float(r["v_cmd"]))
                hs.append(float(r["hipAI"]))
        lw = 2.4 if "Sym-CAMP" in label else 1.4
        ms = 5.5 if "Sym-CAMP" in label else 4.0
        ax1.plot(vs, hs, label=label, color=color, linestyle=ls,
                 marker=mk, linewidth=lw, markersize=ms, alpha=0.95)

    ax1.set_xlabel("Commanded Forward Velocity $v_x$ (m/s)")
    ax1.set_ylabel("Hip Asymmetry Index hipAI (%)  [Lower is Better]")
    ax1.set_title("(a) Hip Asymmetry Across 11-Speed Sweep (Clean Points)")
    ax1.set_xlim(0.4, 3.1)
    ax1.set_ylim(36, 102)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.3)

    # --- Panel (b): Objective Naturalness (Speed-Matched Leg KS) ---
    # Compute mean KS_leg over clean points (cmd_dev < 0.1) AND @1.0 m/s
    nat_specs = [
        ("v2.3\n2999", "naturalness_2999.csv", "sweep11_2999.csv"),
        ("A2\n2999", "naturalness_a2_2999.csv", "sweep11_a2_2999.csv"),
        ("A3\n2200", "naturalness_a3_2200.csv", "sweep11_a3_2200.csv"),
        ("Omni V1\n1800", "naturalness_b_omni_1800.csv", "sweep11_b_omni_1800.csv"),
        ("Omni V2\n2999", "naturalness_b_omni_v2_2999.csv", "sweep11_b_omni_v2_2999.csv"),
        ("Omni V3\n1999", "naturalness_b_omni_v3_1999.csv", "sweep11_b_omni_v3_1999.csv"),
        ("Sym-CAMP\n1800", "naturalness_symcamp_1800.csv", "sweep11_symcamp_1800.csv"),
    ]
    n_labels, ks_clean_mean, ks_at1 = [], [], []
    for lbl, nfile, sfile in nat_specs:
        nrows = {round(float(r["v"]), 2): float(r["ks_leg_mean"]) for r in load_csv(nfile)}
        srows = load_csv(sfile)
        clean_vals = [nrows[round(float(r["v_cmd"]), 2)]
                      for r in srows if float(r["cmd_dev"]) < 0.1]
        n_labels.append(lbl)
        ks_clean_mean.append(np.mean(clean_vals))
        # @1.0 m/s (if clean, else NaN)
        r1 = get_sweep_row(sfile, 1.0)
        ks_at1.append(nrows[1.0] if float(r1["cmd_dev"]) < 0.1 else np.nan)

    x = np.arange(len(n_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, ks_clean_mean, w, label="Clean-Speed Mean KS_leg",
                 color="#2B6CB0", edgecolor="white", linewidth=0.8)
    b2 = ax2.bar(x + w / 2, [0 if np.isnan(v) else v for v in ks_at1], w,
                 label="@ 1.0 m/s KS_leg", color="#ED8936", edgecolor="white", linewidth=0.8)

    for i, (bar1, bar2) in enumerate(zip(b1, b2)):
        ax2.text(bar1.get_x() + bar1.get_width() / 2, bar1.get_height() + 0.006,
                 f"{bar1.get_height():.3f}", ha="center", va="bottom", fontsize=6.8, rotation=0)
        if not np.isnan(ks_at1[i]):
            ax2.text(bar2.get_x() + bar2.get_width() / 2, bar2.get_height() + 0.006,
                     f"{ks_at1[i]:.3f}", ha="center", va="bottom", fontsize=6.8)
        else:
            ax2.text(bar2.get_x() + bar2.get_width() / 2, 0.015, "N/A*",
                     ha="center", va="bottom", fontsize=6.8, color="#718096")

    ax2.set_xticks(x)
    ax2.set_xticklabels(n_labels, fontsize=7.6)
    ax2.set_ylim(0, 0.36)
    ax2.set_ylabel("Leg Joint-Angle KS Distance  [Lower is Better]")
    ax2.set_title("(b) Objective Naturalness vs. LAFAN1 (Speed-Matched)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_sweep_and_naturalness.{ext}"))
    plt.close(fig)
    print("Saved fig2_sweep_and_naturalness.{pdf,png}")


def make_fig3():
    """Fig 3: Omnidirectional Command Coverage Heatmap across 5 models."""
    model_cols = [
        ("v2.3-2999\n(Base)", "coverage_model_2999.csv", "coverage_switch_2999.csv"),
        ("B-Omni V1\n(1800)", "coverage_b_omni_1800.csv", "coverage_switch_b_omni_1800.csv"),
        ("B-Omni V2\n(2999)", "coverage_b_omni_v2_2999.csv", "coverage_switch_b_omni_v2_2999.csv"),
        ("B-Omni V3\n(1999)", "coverage_b_omni_v3_1999.csv", "coverage_switch_b_omni_v3_1999.csv"),
        ("Sym-CAMP\n(1800, Ours)", "coverage_symcamp_1800.csv", "coverage_switch_symcamp_1800.csv"),
    ]

    # Row specs: (display_name, source: 'cov'|'sw', filter_fn)
    row_specs = [
        ("Forward (1.0 m/s)", "cov", lambda r: r["label"] == "fwd" and abs(float(r["cmd_vx"]) - 1.0) < 1e-3),
        ("Diag Lateral (1.0, ±0.5)", "cov", lambda r: r["label"] == "lateral" and abs(abs(float(r["cmd_vy"])) - 0.5) < 1e-3),
        ("Fwd + Yaw (1.0, ±1.0)", "cov", lambda r: r["label"] == "yaw_fwd" and abs(abs(float(r["cmd_wz"])) - 1.0) < 1e-3),
        ("Mixed (4 pts avg)", "cov", lambda r: r["label"] == "mix"),
        ("Pure Back (-0.50)", "cov", lambda r: r["label"] == "back" and abs(float(r["cmd_vx"]) + 0.5) < 1e-3),
        ("Pure Back (-1.00)", "cov", lambda r: r["label"] == "back" and abs(float(r["cmd_vx"]) + 1.0) < 1e-3),
        ("Switch Back (-0.40)", "sw", lambda r: r["label"] == "back_m04" and r["mode"] == "switch"),
        ("Pure Left (+0.40, const)", "sw", lambda r: r["label"] == "lat_p04" and r["mode"] == "constant"),
        ("Switch Left (+0.40)", "sw", lambda r: r["label"] == "lat_p04" and r["mode"] == "switch"),
        ("Pure Right (-0.40, const)", "sw", lambda r: r["label"] == "lat_m04" and r["mode"] == "constant"),
        ("Switch Right (-0.40)", "sw", lambda r: r["label"] == "lat_m04" and r["mode"] == "switch"),
        ("In-Place Yaw (4 pts avg)", "cov", lambda r: r["label"] == "yaw_stand"),
    ]

    mat = np.zeros((len(row_specs), len(model_cols)))
    for c_idx, (_, cov_f, sw_f) in enumerate(model_cols):
        cov_rows = load_csv(cov_f)
        sw_rows = load_csv(sw_f)
        for r_idx, (_, src, fn) in enumerate(row_specs):
            rows = cov_rows if src == "cov" else sw_rows
            key = "track_ratio" if src == "cov" else "ratio"
            vals = [float(r[key]) for r in rows if fn(r)]
            mat[r_idx, c_idx] = float(np.mean(vals)) if vals else np.nan

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    cmap = LinearSegmentedColormap.from_list(
        "cov_map", ["#FFF5F5", "#FED7D7", "#FEFCBF", "#C6F6D5", "#2F855A"]
    )
    im = ax.imshow(np.clip(mat, 0.0, 1.15), cmap=cmap, aspect="auto", vmin=0.0, vmax=1.15)

    # Mark V2 bunny-hop reward hacking cells with dagger
    hop_cells = {(4, 2), (5, 2), (6, 2)}

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f"{v:.2f}‡" if (i, j) in hop_cells else f"{v:.2f}"
            color = "white" if v >= 0.92 else "#1A202C"
            fw = "bold" if (v >= 0.70 and (i, j) not in hop_cells) else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color=color, fontweight=fw)

    ax.set_xticks(np.arange(len(model_cols)))
    ax.set_xticklabels([m[0] for m in model_cols], fontsize=8.5)
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=8.5)

    # Separator line between vx > 0 (top 4) and vx <= 0 (bottom 8)
    ax.axhline(3.5, color="#1A202C", linewidth=1.6)
    ax.text(4.58, 1.5, "$v_x > 0$\n(In-Dist)", va="center", ha="left", fontsize=8, color="#2D3748")
    ax.text(4.58, 7.5, "$v_x \\leq 0$\n(Hard)", va="center", ha="left", fontsize=8, color="#9B2C2C")

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.14)
    cbar.set_label("Command Tracking Ratio (Feasible $\\geq 0.70$)", fontsize=8.5)
    ax.set_title("Omnidirectional Command Coverage Across Models (‡ = Bunny-Hop Hacking)")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_omni_coverage_heatmap.{ext}"))
    plt.close(fig)
    print("Saved fig3_omni_coverage_heatmap.{pdf,png}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All figures generated in", FIG_DIR)
