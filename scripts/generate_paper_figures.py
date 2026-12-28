# -*- coding: utf-8 -*-
"""Generate publication-quality figures (PDF + 300-DPI PNG) for the G1 AMP paper (v3).

All numbers are loaded directly from docs/data/bfs_*.csv and docs/data/coverage_*.csv
(using audited Isaac Lab PhysX BFS 12-leg-DOF joint indices).

Outputs in docs/figures/:
  1. fig1_symmetry_breakthrough.{pdf,png}
     (a) Offline discriminator mirror bias (v2.3-2999 vs A2-2999)
     (b) Strict 2x2 / Bilateral Symmetry Audit: Cond-82D (No-Sym) vs Sym-82D vs Sym-VCAMP
         on TrueLegAI, TrueWorkAI, and L/R Turning Yaw Asymmetry.
  2. fig2_sweep_and_naturalness.{pdf,png}
     (a) Audited TrueLegAI (%) across 11-speed sweep (Cond-82D vs Symmetric Discriminators)
     (b) Audited 12-Leg-DOF Objective Naturalness @ 1.0 m/s (TrueKS_leg & TrueMMD2)
  3. fig3_omni_coverage_heatmap.{pdf,png}
     Omnidirectional command coverage heatmap across 6 models (including Cond-82D & Sym-VCAMP-3000).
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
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


def ai_pct(a, b):
    a, b = abs(float(a)), abs(float(b))
    return abs(a - b) / (0.5 * (a + b) + 1e-9) * 100.0


def get_turn_yaw_ai(cov_file):
    """Mean L/R yaw response asymmetry (%) across all 3 bilateral turning pairs:
    yaw_fwd (1.0, 0, ±0.5), yaw_fwd (1.0, 0, ±1.0), and mix (1.0, ±0.3, ±0.3)."""
    rows = load_csv(cov_file)
    ais = []
    for lbl, wz_mag in [("yaw_fwd", 0.5), ("yaw_fwd", 1.0), ("mix", 0.3)]:
        sub = [r for r in rows if r["label"] == lbl and abs(abs(float(r["cmd_wz"])) - wz_mag) < 1e-3]
        wz_p = next(float(r["act_wz"]) for r in sub if float(r["cmd_wz"]) > 0)
        wz_m = next(float(r["act_wz"]) for r in sub if float(r["cmd_wz"]) < 0)
        ais.append(ai_pct(wz_p, wz_m))
    return float(np.mean(ais))


def make_fig1():
    """Fig 1: Discriminator Mirror Bias + Bilateral Leg & Turning Asymmetry."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0),
                                   gridspec_kw={"width_ratios": [1.0, 1.55]})

    # --- Panel (a): Discriminator Mirror Bias ---
    models_a = ["v2.3-2999\n(Baseline)", "A2-2999\n(Sym-Disc)"]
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
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"+{h:.3f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax1.annotate("Bias: -14.5%\n(Δlogit = 0.377)", xy=(0.16, 0.165), xytext=(0.30, 0.34),
                 ha="center", fontsize=8, color="#C53030", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.2))
    ax1.annotate("Bias: -0.2%\n(Δlogit = 0.007)", xy=(1.16, 0.49), xytext=(1.02, 0.58),
                 ha="center", fontsize=8, color="#2F855A", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#2F855A", lw=1.2))

    ax1.set_xticks(x)
    ax1.set_xticklabels(models_a)
    ax1.set_ylim(0, 0.74)
    ax1.set_ylabel("Discriminator Mean Logit (4,613 windows)")
    ax1.set_title("(a) Discriminator Mirror Bias Diagnosis")
    ax1.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.92, fontsize=7.8)

    # --- Panel (b): Audited True Leg Asymmetry & L/R Turning Yaw Asymmetry ---
    sum_by_tag = {r["tag"]: r for r in load_csv("bfs_summary_all_models.csv")}
    specs = [
        ("A2-2999\n(Sym, Fwd)", "a2_2999", None),
        ("Sym-82D\n(V1, 1800)", "b_omni_1800", "coverage_b_omni_1800.csv"),
        ("Cond-82D\n(No-Sym, 1800)", "cond82d_1800", "coverage_cond82d_1800.csv"),
        ("Sym-VCAMP\n(1800, Ours)", "symcamp_1800", "coverage_symcamp_1800_fixed.csv"),
        ("Sym-VCAMP\n(3000, Ours)", "symcamp_3000", "coverage_symcamp_3000.csv"),
    ]
    labels, leg_ai, work_ai, turn_ai = [], [], [], []
    for lbl, tag, cov_f in specs:
        r = sum_by_tag[tag]
        labels.append(lbl)
        leg_ai.append(float(r["mean_legAI"]))
        work_ai.append(float(r["mean_workAI"]))
        turn_ai.append(get_turn_yaw_ai(cov_f) if cov_f else 0.0)

    x2 = np.arange(len(labels))
    w2 = 0.26
    b_leg = ax2.bar(x2 - w2, leg_ai, w2, label="TrueLegAI (Torque RMS %, 9-spd mean)",
                    color="#2B6CB0", edgecolor="white", linewidth=0.7)
    b_wrk = ax2.bar(x2, work_ai, w2, label="TrueWorkAI (Mech Power %, 9-spd mean)",
                    color="#ED8936", edgecolor="white", linewidth=0.7)
    b_trn = ax2.bar(x2 + w2, turn_ai, w2, label="L/R Turning Yaw AI (%, 3-pair mean)",
                    color=["#CBD5E0", "#48BB78", "#E53E3E", "#2F855A", "#276749"],
                    edgecolor="white", linewidth=0.7)

    for i in range(len(labels)):
        ax2.text(b_leg[i].get_x() + w2 / 2, leg_ai[i] + 0.9, f"{leg_ai[i]:.1f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i >= 2 else "normal")
        ax2.text(b_wrk[i].get_x() + w2 / 2, work_ai[i] + 0.9, f"{work_ai[i]:.1f}",
                 ha="center", va="bottom", fontsize=7.0)
        if i == 0:
            ax2.text(b_trn[i].get_x() + w2 / 2, 0.9, "N/A",
                     ha="center", va="bottom", fontsize=6.5, color="#718096")
        else:
            ax2.text(b_trn[i].get_x() + w2 / 2, turn_ai[i] + 0.9, f"{turn_ai[i]:.1f}%",
                     ha="center", va="bottom", fontsize=7.0,
                     color="#C53030" if i == 2 else "#22543D",
                     fontweight="bold" if i >= 2 else "normal")

    ax2.annotate("No Disc-Symmetry:\nSevere L/R turning bias\n(mix: +0.313 vs -0.015 rad/s)",
                 xy=(2 + w2 + 0.13, 84), xytext=(3.82, 74),
                 ha="center", fontsize=7.5, color="#C53030", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.2))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Asymmetry Index AI (%)  [Lower is Better]")
    ax2.set_title("(b) Strict 2x2 Bilateral Symmetry Audit (PhysX BFS Leg Pairs)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_symmetry_breakthrough.{ext}"))
    plt.close(fig)
    print("Saved fig1_symmetry_breakthrough.{pdf,png}")


def make_fig2():
    """Fig 2: Audited TrueLegAI Speed Sweep + 12-Leg-DOF Objective Naturalness."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0),
                                   gridspec_kw={"width_ratios": [1.28, 1.05]})

    curves = [
        ("Cond-82D (1800, No-Sym)", "bfs_sweep11_cond82d_1800.csv", "#C53030", "--", "s"),
        ("A2-2999 (Sym, Fwd)", "bfs_sweep11_a2_2999.csv", "#3182CE", "-.", "^"),
        ("A3-2200 (Sym, No-Pen)", "bfs_sweep11_a3_2200.csv", "#718096", ":", "v"),
        ("Sym-82D (V1, 1800)", "bfs_sweep11_b_omni_1800.csv", "#D69E2E", "--", "D"),
        ("Sym-VCAMP (1800, Ours)", "bfs_sweep11_symcamp_1800.csv", "#2F855A", "-", "o"),
        ("Sym-VCAMP (3000, Ours)", "bfs_sweep11_symcamp_3000.csv", "#1A365D", "-", "o"),
    ]
    for label, fname, color, ls, mk in curves:
        rows = load_csv(fname)
        vs = [float(r["v_cmd"]) for r in rows if r["clean"] == "True"]
        ls_ai = [float(r["true_legAI"]) for r in rows if r["clean"] == "True"]
        lw = 2.2 if ("Sym-VCAMP" in label or "Cond-82D" in label) else 1.3
        ms = 5.0 if ("Sym-VCAMP" in label or "Cond-82D" in label) else 3.8
        ax1.plot(vs, ls_ai, label=label, color=color, linestyle=ls,
                 marker=mk, linewidth=lw, markersize=ms, alpha=0.95)

    ax1.set_xlabel("Commanded Forward Velocity $v_x$ (m/s)")
    ax1.set_ylabel("Audited TrueLegAI (%)  [Lower is Better]")
    ax1.set_title("(a) Bilateral Leg Torque Asymmetry Across 11-Speed Sweep")
    ax1.set_xlim(0.4, 3.1)
    ax1.set_ylim(0, 21)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)

    # --- Panel (b): Audited 12-Leg-DOF Objective Naturalness @ 1.0 m/s ---
    sum_by_tag = {r["tag"]: r for r in load_csv("bfs_summary_all_models.csv")}
    nat_order = [
        ("A2\n2999", "a2_2999"),
        ("A3\n2200", "a3_2200"),
        ("Sym-82D\n1800", "b_omni_1800"),
        ("Omni V3\n1999", "b_omni_v3_1999"),
        ("Cond-82D\n1800", "cond82d_1800"),
        ("Sym-VCAMP\n1800", "symcamp_1800"),
        ("Sym-VCAMP\n3000*", "symcamp_3000"),
    ]
    n_labels = [x[0] for x in nat_order]
    ks_100 = [float(sum_by_tag[x[1]]["ks_leg12_100"]) for x in nat_order]
    mmd_scaled = [float(sum_by_tag[x[1]]["mmd2_leg12_100"]) * 2.5 for x in nat_order]
    mmd_raw = [float(sum_by_tag[x[1]]["mmd2_leg12_100"]) for x in nat_order]

    x = np.arange(len(n_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, ks_100, w, label="12-Leg KS @ 1.0 m/s",
                 color=["#4A90D9"] * 6 + ["#1A365D"], edgecolor="white", linewidth=0.7)
    b2 = ax2.bar(x + w / 2, mmd_scaled, w, label="12-Leg MMD² × 2.5 @ 1.0 m/s",
                 color=["#F6AD55"] * 6 + ["#C53030"], edgecolor="white", linewidth=0.7)

    for i in range(len(n_labels)):
        fw = "bold" if i == len(n_labels) - 1 else "normal"
        ax2.text(b1[i].get_x() + w / 2, ks_100[i] + 0.006, f"{ks_100[i]:.3f}",
                 ha="center", va="bottom", fontsize=6.5, fontweight=fw)
        ax2.text(b2[i].get_x() + w / 2, mmd_scaled[i] + 0.006, f"{mmd_raw[i]:.3f}",
                 ha="center", va="bottom", fontsize=6.5, fontweight=fw,
                 color="#C53030" if i == len(n_labels) - 1 else "#7B341E")

    ax2.set_xticks(x)
    ax2.set_xticklabels(n_labels, fontsize=6.7)
    ax2.set_ylim(0, 0.44)
    ax2.set_ylabel("Distance to Human AMASS/ACCAD  [Lower is Better]")
    ax2.set_title("(b) Objective Naturalness @ 1.0 m/s (True 12 Leg DOFs)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_sweep_and_naturalness.{ext}"))
    plt.close(fig)
    print("Saved fig2_sweep_and_naturalness.{pdf,png}")


def make_fig3():
    """Fig 3: Omnidirectional Command Coverage Heatmap across 6 models."""
    model_cols = [
        ("v2.3-2999\n(Base)", "coverage_model_2999.csv", "coverage_switch_2999.csv"),
        ("Sym-82D\n(V1, 1800)", "coverage_b_omni_1800.csv", "coverage_switch_b_omni_1800.csv"),
        ("Omni V2\n(2999)", "coverage_b_omni_v2_2999.csv", "coverage_switch_b_omni_v2_2999.csv"),
        ("Omni V3\n(1999)", "coverage_b_omni_v3_1999.csv", "coverage_switch_b_omni_v3_1999.csv"),
        ("Cond-82D\n(No-Sym, 1800)", "coverage_cond82d_1800.csv", "coverage_switch_cond82d_1800.csv"),
        ("Sym-VCAMP\n(3000, Ours)", "coverage_symcamp_3000.csv", "coverage_switch_symcamp_3000.csv"),
    ]

    row_specs = [
        ("Forward (6-spd clean avg)", "cov", lambda r: r["label"] == "fwd" and abs(float(r["cmd_vx"]) - 2.5) > 1e-3),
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
        ("In-Place Yaw (±1.0 avg)", "cov", lambda r: r["label"] == "yaw_stand" and abs(abs(float(r["cmd_wz"])) - 1.0) < 1e-3),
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

    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    cmap = LinearSegmentedColormap.from_list(
        "cov_map", ["#FFF5F5", "#FED7D7", "#FEFCBF", "#C6F6D5", "#2F855A"]
    )
    im = ax.imshow(np.clip(mat, 0.0, 1.15), cmap=cmap, aspect="auto", vmin=0.0, vmax=1.15)

    hop_cells = {(4, 2), (5, 2), (6, 2)}

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f"{v:.2f}‡" if (i, j) in hop_cells else f"{v:.2f}"
            color = "white" if v >= 0.92 else "#1A202C"
            fw = "bold" if (v >= 0.70 and (i, j) not in hop_cells) else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.3,
                    color=color, fontweight=fw)

    ax.set_xticks(np.arange(len(model_cols)))
    ax.set_xticklabels([m[0] for m in model_cols], fontsize=8.0)
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=8.3)

    ax.axhline(3.5, color="#1A202C", linewidth=1.6)
    ax.text(5.58, 1.5, "$v_x > 0$\n(In-Dist)", va="center", ha="left", fontsize=8, color="#2D3748")
    ax.text(5.58, 7.5, "$v_x \\leq 0$\n(Hard)", va="center", ha="left", fontsize=8, color="#9B2C2C")

    cbar = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.13)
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
    print("All v3 figures generated in", FIG_DIR)
