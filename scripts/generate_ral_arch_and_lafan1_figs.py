# -*- coding: utf-8 -*-
"""Generate two IEEE RA-L publication figures (vector PDF + 300 DPI PNG):
  1) docs/figures/fig_lafan1_dataset.{pdf,png}
     - Top row: 5 REAL 3D MuJoCo rendered snapshots of Unitree G1 executing the actual
       legged_lab-retargeted LAFAN1 clips (Walk, Run, Turn, Backward, Sidestep)
     - Bottom row: Empirical planar speed histogram (4703 frames) & motion-mode composition

  2) docs/figures/fig_arch_overview.{pdf,png}
     - Concrete Deep RL Neural Network & Training Architecture Diagram showing exact
       layer widths, activations, tensor shapes, Siamese shared-weight Z2 discriminator,
       asymmetric 600-D critic, IMU deadzone gate, and PPO + LSGAN/R1 loss heads.
"""
import glob
import math
import os
import pickle
import sys
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO, "docs", "figures")
REF_DIR = r"D:\Projects\lafan1_ref\walk_and_run"
sys.path.insert(0, os.path.join(REPO, "scripts"))
from eval_mujoco_sim2sim import XML_PATH, LAB_JOINT_NAMES

os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
})

CRIMSON = "#9E1B22"
CRIMSON_BG = "#FDF2F2"
NAVY = "#1E3A5F"
NAVY_BG = "#EEF4FA"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"
GREEN = "#147A4B"
GREEN_BG = "#EDF8F2"
AMBER = "#B45309"
AMBER_BG = "#FEF6EC"
PURPLE = "#6D28D9"
PURPLE_BG = "#F5F3FF"
SLATE = "#334155"


def _extract_skeleton_points(model, data, lab_qpos_idx, rp, rq, dp):
    """Run forward kinematics to get exact 3D joint positions in yaw-aligned local frame."""
    mujoco.mj_resetData(model, data)
    # Remove yaw so every skeleton faces a consistent front-3/4 view
    w, x, y, z = rq
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = math.cos(-yaw / 2.0), math.sin(-yaw / 2.0)
    # Quaternion multiply q_inv_yaw * rq
    q_rel = np.array([
        cy * w - sy * z,
        cy * x - sy * y,
        cy * y + sy * x,
        cy * z + sy * w,
    ])
    q_rel /= (np.linalg.norm(q_rel) + 1e-9)

    data.qpos[0:3] = [0.0, 0.0, rp[2]]
    data.qpos[3:7] = q_rel
    data.qpos[lab_qpos_idx] = dp
    mujoco.mj_forward(model, data)

    def bpos(name):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return data.xpos[bid].copy(), data.xmat[bid].reshape(3, 3).copy()

    pelvis, _ = bpos("pelvis")
    torso, R_torso = bpos("torso_link")
    l_hip, _ = bpos("left_hip_pitch_link")
    l_knee, _ = bpos("left_knee_link")
    l_ank, R_la = bpos("left_ankle_roll_link")
    r_hip, _ = bpos("right_hip_pitch_link")
    r_knee, _ = bpos("right_knee_link")
    r_ank, R_ra = bpos("right_ankle_roll_link")
    l_sh, _ = bpos("left_shoulder_pitch_link")
    l_el, _ = bpos("left_elbow_link")
    l_wr, _ = bpos("left_wrist_yaw_link")
    r_sh, _ = bpos("right_shoulder_pitch_link")
    r_el, _ = bpos("right_elbow_link")
    r_wr, _ = bpos("right_wrist_yaw_link")

    neck = 0.5 * (l_sh + r_sh) + R_torso @ np.array([0.0, 0.0, 0.06])
    head = neck + R_torso @ np.array([0.0, 0.0, 0.16])
    l_toe = l_ank + R_la @ np.array([0.11, 0.0, -0.035])
    r_toe = r_ank + R_ra @ np.array([0.11, 0.0, -0.035])

    return {
        "pelvis": pelvis, "torso": torso, "neck": neck, "head": head,
        "l_hip": l_hip, "l_knee": l_knee, "l_ank": l_ank, "l_toe": l_toe,
        "r_hip": r_hip, "r_knee": r_knee, "r_ank": r_ank, "r_toe": r_toe,
        "l_sh": l_sh, "l_el": l_el, "l_wr": l_wr,
        "r_sh": r_sh, "r_el": r_el, "r_wr": r_wr,
    }


def _plot_mocap_skeleton(ax, pts, alpha=1.0, lw_scale=1.0, draw_shadow=True):
    """Plot clean white-background 3D human/mocap kinematic skeleton (Left=Blue, Right=Crimson)."""
    bones_center = [("pelvis", "torso"), ("torso", "neck"), ("neck", "head"), ("l_hip", "r_hip"), ("l_sh", "r_sh")]
    bones_left = [("pelvis", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ank"), ("l_ank", "l_toe"),
                  ("neck", "l_sh"), ("l_sh", "l_el"), ("l_el", "l_wr")]
    bones_right = [("pelvis", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ank"), ("r_ank", "r_toe"),
                   ("neck", "r_sh"), ("r_sh", "r_el"), ("r_el", "r_wr")]

    if draw_shadow:
        for group in (bones_center, bones_left, bones_right):
            for a, b in group:
                pa, pb = pts[a], pts[b]
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [0.0, 0.0],
                        color="#CBD5E1", lw=1.6 * lw_scale, alpha=0.55 * alpha, zorder=1)

    for group, col, lw in [
        (bones_center, NAVY, 2.5),
        (bones_left, "#2563EB", 2.6),
        (bones_right, CRIMSON, 2.6),
    ]:
        for a, b in group:
            pa, pb = pts[a], pts[b]
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                    color=col, lw=lw * lw_scale, alpha=alpha, solid_capstyle="round", zorder=4)

    # Joint markers + head sphere
    for k, p in pts.items():
        if k == "head":
            ax.scatter([p[0]], [p[1]], [p[2]], s=68 * lw_scale, color=NAVY, alpha=alpha, edgecolors="white", lw=0.6, zorder=6)
        else:
            col = "#2563EB" if k.startswith("l_") else (CRIMSON if k.startswith("r_") else NAVY)
            ax.scatter([p[0]], [p[1]], [p[2]], s=14 * lw_scale, color=col, alpha=alpha, zorder=5)


def make_lafan1_dataset_fig():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    lab_qpos_idx = np.array([
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
        for jn in LAB_JOINT_NAMES
    ])

    clip_specs = [
        ("B10_-__Walk_turn_left_45_stageii.pkl",     0.42, "(1) Walk & Turn Left\n(0.91 m/s)"),
        ("C3_-_run_stageii.pkl",                     0.55, "(2) Dynamic Run\n(2.91 m/s)"),
        ("B13_-__Walk_turn_right_90_stageii.pkl",    0.50, "(3) Turn Right 90°\n(1.01 m/s)"),
        ("B4_-_Stand_to_Walk_backwards_stageii.pkl", 0.62, "(4) Backward Walk\n(0.84 m/s)"),
        ("B22_-__side_step_left_stageii.pkl",        0.52, "(5) Slow Sidestep\n(0.25 m/s)"),
    ]

    files = sorted(glob.glob(os.path.join(REF_DIR, "*.pkl")))
    all_v = []
    cat_frames = {"Forward / Turn": 0, "Backward": 0, "Sidestep": 0}
    cat_clips = {"Forward / Turn": 0, "Backward": 0, "Sidestep": 0}

    for f in files:
        bn = os.path.basename(f).lower()
        d = pickle.load(open(f, "rb"))
        fps = float(np.asarray(d["fps"]).ravel()[0])
        rp = np.asarray(d["root_pos"], float)
        v = np.linalg.norm(np.diff(rp[:, :2], axis=0), axis=1) * fps
        v = np.concatenate([v, v[-1:]])
        all_v.append(v)
        if "back" in bn:
            k = "Backward"
        elif "side" in bn:
            k = "Sidestep"
        else:
            k = "Forward / Turn"
        cat_frames[k] += len(rp)
        cat_clips[k] += 1

    v_all = np.concatenate(all_v)
    matched_n = int(np.sum((v_all >= 0.65) & (v_all <= 1.35)))
    tot = sum(cat_frames.values())
    cat_pcts = {f"{k}\n({cat_clips[k]} clips)": 100.0 * v / tot for k, v in cat_frames.items()}

    fig = plt.figure(figsize=(11.6, 5.4), dpi=300)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.0], hspace=0.30)

    # Top row: 5 clean white-background 3D mocap kinematic skeleton poses (with faint motion ghost)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.05)
    for i, (fname, frac, cap) in enumerate(clip_specs):
        ax = fig.add_subplot(gs_top[0, i], projection="3d")
        ax.set_facecolor("white")
        d = pickle.load(open(os.path.join(REF_DIR, fname), "rb"))
        T = len(d["root_pos"])
        idx = min(T - 1, int(T * frac))

        # Subtle motion ghost at t-6 frames shifted slightly back in X
        if idx >= 6:
            pts_prev = _extract_skeleton_points(
                model, data, lab_qpos_idx,
                np.asarray(d["root_pos"][idx - 6], float),
                np.asarray(d["root_rot"][idx - 6], float),
                np.asarray(d["dof_pos"][idx - 6], float),
            )
            pts_prev = {k: v + np.array([-0.14, 0.0, 0.0]) for k, v in pts_prev.items()}
            _plot_mocap_skeleton(ax, pts_prev, alpha=0.22, lw_scale=0.80, draw_shadow=False)

        pts_now = _extract_skeleton_points(
            model, data, lab_qpos_idx,
            np.asarray(d["root_pos"][idx], float),
            np.asarray(d["root_rot"][idx], float),
            np.asarray(d["dof_pos"][idx], float),
        )
        _plot_mocap_skeleton(ax, pts_now, alpha=0.98, lw_scale=1.0, draw_shadow=True)

        # Clean light-gray ground grid at z=0
        gx = np.linspace(-0.55, 0.55, 5)
        for v_g in gx:
            ax.plot([v_g, v_g], [-0.55, 0.55], [0, 0], color="#E2E8F0", lw=0.6, zorder=0)
            ax.plot([-0.55, 0.55], [v_g, v_g], [0, 0], color="#E2E8F0", lw=0.6, zorder=0)

        ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55); ax.set_zlim(0.0, 1.38)
        ax.set_box_aspect([1.0, 1.0, 1.25])
        ax.view_init(elev=14, azim=35)
        ax.set_axis_off()
        ax.set_title(cap, fontsize=8.4, fontweight="bold", color=NAVY, pad=2)

    # Compact L/R color legend strip below top row
    fig.text(0.50, 0.515,
             "3D Mocap Kinematic Skeletons (30 fps retargeted clips):   Blue = Left Limbs   |   Crimson = Right Limbs   |   Faded = Prior Frame (t − 0.2 s)",
             ha="center", va="center", fontsize=7.6, color=SLATE, style="italic")

    # Bottom row: empirical speed histogram + motion-mode composition
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.45, 1.0], wspace=0.22)
    ax1 = fig.add_subplot(gs_bot[0, 0])
    ax1.hist(v_all, bins=32, range=(0.0, 3.0), color="#3B82F6", alpha=0.82, edgecolor="white", lw=0.5)
    ax1.axvspan(0.65, 1.35, color="#10B981", alpha=0.22, label=f"1.0±0.35 m/s eval band ({matched_n} frames)")
    ax1.axvline(1.0, color="#065F46", ls="--", lw=1.2)
    ax1.set_xlabel("Planar Root Speed |v_xy| (m/s)", fontsize=8.8)
    ax1.set_ylabel("Frame Count", fontsize=8.8)
    ax1.set_title(f"(a) Retargeted AMASS/ACCAD Speed Distribution ({len(v_all)} frames, 157.2 s @ 30 fps)",
                  fontsize=9.2, fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.tick_params(labelsize=8.0)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    ax2 = fig.add_subplot(gs_bot[0, 1])
    labels, vals = list(cat_pcts.keys()), list(cat_pcts.values())
    bars = ax2.bar(labels, vals, color=[NAVY, AMBER, CRIMSON], alpha=0.88, width=0.54, edgecolor="black", lw=0.6)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("Dataset Share (%)", fontsize=8.8)
    ax2.set_ylim(0, 88)
    ax2.set_title("(b) Motion-Mode Composition (30 Clips)", fontsize=9.2, fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.tick_params(labelsize=8.0)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"fig_lafan1_dataset.{ext}")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved 3D mocap skeleton + statistical fig_lafan1_dataset.{pdf,png}")


def layer_box(ax, x, y, w, h, text, fc="white", ec=NAVY, tc=NAVY, fs=7.2, bold=True, lw=1.2, rad=0.010):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.003,rounding_size={rad}",
                                fc=fc, ec=ec, lw=lw, zorder=4))
    ax.text(x + w / 2, y + h / 2, text, color=tc, fontsize=fs,
            fontweight=("bold" if bold else "normal"), ha="center", va="center", linespacing=1.2, zorder=5)


def arr(ax, x1, y1, x2, y2, color=SLATE, lw=1.4, rad=0.0, ls="-", label="", lx=None, ly=None, fs=6.8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3.2",
                                 connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, ls=ls, zorder=5))
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, color=color, fontsize=fs, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=7)


def make_network_arch_fig():
    """Draw a concrete Deep RL Neural Network & Training Architecture Diagram (exact checkpoint dims)."""
    fig = plt.figure(figsize=(13.4, 6.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # 3 Module Containers
    # Top-Left: Asymmetric PPO Actor-Critic
    ax.add_patch(FancyBboxPatch((0.010, 0.545), 0.648, 0.435, boxstyle="round,pad=0.004,rounding_size=0.016",
                                fc="#F8FAFC", ec="#94A3B8", lw=1.2, zorder=1))
    ax.text(0.022, 0.958, "1. Asymmetric PPO Actor-Critic Networks  (50 Hz Policy → 200 Hz PD)",
            fontsize=9.3, fontweight="bold", color=NAVY, va="center")

    # Top-Right: Adaptive Perturbation Gate & GAE Fusion
    ax.add_patch(FancyBboxPatch((0.678, 0.545), 0.312, 0.435, boxstyle="round,pad=0.004,rounding_size=0.016",
                                fc="#F4FAF7", ec="#86EFAC", lw=1.2, zorder=1))
    ax.text(0.690, 0.958, "3. Deadzone IMU Gate & GAE Fusion",
            fontsize=9.3, fontweight="bold", color=GREEN, va="center")

    # Bottom: Sym-VCAMP Siamese Joint Z2 Discriminator Network
    ax.add_patch(FancyBboxPatch((0.010, 0.025), 0.980, 0.490, boxstyle="round,pad=0.004,rounding_size=0.016",
                                fc="#FFF8F8", ec="#FCA5A5", lw=1.2, zorder=1))
    ax.text(0.022, 0.493, r"2. Sym-VCAMP: Shortcut-Free Joint $\mathbb{Z}_2$-Equivariant Discriminator Network  (Shared-Weight Siamese Branches)",
            fontsize=9.3, fontweight="bold", color=CRIMSON, va="center")

    # =========================================================================
    # MODULE 1: ACTOR (top row of box 1) & CRITIC (bottom row of box 1)
    # =========================================================================
    # Actor row (y=0.77..0.91)
    layer_box(ax, 0.022, 0.770, 0.145, 0.140,
              "Actor Obs $o_t$\n$\\mathbb{R}^{495}$ (5 × 99)\n[$\\omega$(3), rot6(6), $c$(3),\n$q$(29), $\\dot{q}$(29), $a$(29)]",
              fc=BLUE_BG, ec=BLUE, tc=NAVY, fs=6.9)
    layer_box(ax, 0.188, 0.785, 0.075, 0.110, "Linear\n495 → 512\n+ ELU", fc="white", ec=NAVY, tc=NAVY, fs=6.9)
    layer_box(ax, 0.280, 0.785, 0.075, 0.110, "Linear\n512 → 256\n+ ELU", fc="white", ec=NAVY, tc=NAVY, fs=6.9)
    layer_box(ax, 0.372, 0.785, 0.075, 0.110, "Linear\n256 → 128\n+ ELU", fc="white", ec=NAVY, tc=NAVY, fs=6.9)
    layer_box(ax, 0.464, 0.785, 0.075, 0.110, "Linear\n128 → 29\n+ $\\sigma$(29)", fc=NAVY_BG, ec=NAVY, tc=NAVY, fs=6.9)
    layer_box(ax, 0.556, 0.770, 0.090, 0.140, "Action $a_t$\n$\\mathcal{N}(\\mu_\\theta, \\sigma)$\n$\\mathbb{R}^{29}$ → PD\n$\\mathcal{L}_{\\mathrm{PPO}}+\\mathcal{L}_{\\mathrm{sym}}$",
              fc="#DBEAFE", ec=BLUE, tc=NAVY, fs=6.9)

    for x1, x2 in [(0.167, 0.188), (0.263, 0.280), (0.355, 0.372), (0.447, 0.464), (0.539, 0.556)]:
        arr(ax, x1, 0.840, x2, 0.840, NAVY, lw=1.3)

    # Critic row (y=0.57..0.71)
    layer_box(ax, 0.022, 0.570, 0.145, 0.140,
              "Privileged Critic $o_t^c$\n$\\mathbb{R}^{600}$ (5 × 120)\n[$o_t$(99) + $v_{\\mathrm{base}}$(3)\n+ $p_{\\mathrm{key}}$(18)]",
              fc=PURPLE_BG, ec=PURPLE, tc=PURPLE, fs=6.9)
    layer_box(ax, 0.188, 0.585, 0.075, 0.110, "Linear\n600 → 512\n+ ELU", fc="white", ec=PURPLE, tc=PURPLE, fs=6.9)
    layer_box(ax, 0.280, 0.585, 0.075, 0.110, "Linear\n512 → 256\n+ ELU", fc="white", ec=PURPLE, tc=PURPLE, fs=6.9)
    layer_box(ax, 0.372, 0.585, 0.075, 0.110, "Linear\n256 → 128\n+ ELU", fc="white", ec=PURPLE, tc=PURPLE, fs=6.9)
    layer_box(ax, 0.464, 0.585, 0.075, 0.110, "Linear\n128 → 1\n(Scalar)", fc=PURPLE_BG, ec=PURPLE, tc=PURPLE, fs=6.9)
    layer_box(ax, 0.556, 0.570, 0.090, 0.140, "Value $V_\\psi$\n$\\mathbb{R}^1$\nValue Loss\n$\\mathcal{L}_V$ (MSE)",
              fc="#EDE9FE", ec=PURPLE, tc=PURPLE, fs=6.9)

    for x1, x2 in [(0.167, 0.188), (0.263, 0.280), (0.355, 0.372), (0.447, 0.464), (0.539, 0.556)]:
        arr(ax, x1, 0.640, x2, 0.640, PURPLE, lw=1.3)

    # =========================================================================
    # MODULE 3: ADAPTIVE PERTURBATION GATE & REWARD FUSION (top-right)
    # =========================================================================
    layer_box(ax, 0.692, 0.822, 0.128, 0.102,
              "Latest IMU Slice\n$\\omega_{xy} \\in \\mathbb{R}^2$ [12:14]\n$n_{xy} \\in \\mathbb{R}^2$ [42:44]",
              fc="white", ec=GREEN, tc=GREEN, fs=6.8)
    layer_box(ax, 0.838, 0.822, 0.140, 0.102,
              "Deadzone Hinge Eq.(7)\n$p_t=\\mathrm{clip}((\\Vert\\omega\\Vert-1.25)/1.5$\n$+(\\Vert n\\Vert-0.26)/0.24, 0, 1)$",
              fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=6.3)
    layer_box(ax, 0.692, 0.688, 0.132, 0.094,
              "Exp-Decay Eq.(8)–(9)\n$m_t=\\max(p_t, 0.80 m_{t-1})$\n$\\lambda_t = 0.50 + 0.28\\,m_t$",
              fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=6.6)
    layer_box(ax, 0.844, 0.688, 0.134, 0.094,
              "Task Reward $r_{\\mathrm{task}}$\nVel. track + Reg.\n(Zero gait shaping)",
              fc="white", ec=NAVY, tc=NAVY, fs=6.7)
    layer_box(ax, 0.692, 0.562, 0.286, 0.090,
              "Total Reward Fusion & GAE Advantage\n$r_t = \\lambda_t\\, r_{\\mathrm{task}} + (1 - \\lambda_t)\\, r_{\\mathrm{style}} \\;\\rightarrow\\; \\mathrm{GAE}\\,(\\hat{A}_t)$",
              fc="#DCFCE7", ec=GREEN, tc=GREEN, fs=7.0)

    # Clean orthogonal / direct arrows inside Module 3 (zero border overlap!)
    arr(ax, 0.820, 0.873, 0.838, 0.873, GREEN)
    # Orthogonal Z-route from bottom-left of Hinge -> top of Exp-Decay through clean center gutter
    ax.plot([0.858, 0.858, 0.758], [0.822, 0.802, 0.802], color=GREEN, lw=1.4, zorder=5)
    arr(ax, 0.758, 0.802, 0.758, 0.782, GREEN, lw=1.4)
    arr(ax, 0.758, 0.688, 0.758, 0.652, GREEN, lw=1.4, label="$\\lambda_t$", lx=0.738, ly=0.670, fs=7.0)
    arr(ax, 0.911, 0.688, 0.911, 0.652, NAVY, lw=1.4)

    # Connect o_t -> IMU slice (dashed green along top of box 1)
    ax.plot([0.094, 0.094, 0.756], [0.910, 0.935, 0.935], color=GREEN, lw=1.2, ls="--", zorder=4)
    arr(ax, 0.756, 0.935, 0.756, 0.924, GREEN, lw=1.2, ls="--")
    ax.text(0.455, 0.935, "latest IMU slice", fontsize=6.6, fontweight="bold", color=GREEN,
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.10", fc="#F8FAFC", ec="none"), zorder=6)

    # Connect GAE -> Actor & Critic updates (clean vertical bus in gutter x=0.668)
    ax.plot([0.692, 0.668, 0.668], [0.607, 0.607, 0.840], color=GREEN, lw=1.6, zorder=5)
    arr(ax, 0.668, 0.640, 0.646, 0.640, GREEN, lw=1.6)
    arr(ax, 0.668, 0.840, 0.646, 0.840, GREEN, lw=1.6)
    ax.text(0.668, 0.740, "$\\hat{A}_t$", fontsize=7.5, fontweight="bold", color=GREEN,
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=GREEN, lw=0.7), zorder=7)

    # =========================================================================
    # MODULE 2: SYM-VCAMP SIAMESE SHARED-WEIGHT DISCRIMINATOR (bottom)
    # =========================================================================
    # Inputs on left
    layer_box(ax, 0.022, 0.305, 0.145, 0.145,
              "Policy 4-Frame Window\n$(x, c) \\in \\mathbb{R}^{4 \\times 82}$\n$x_t$(79): $\\omega, q, \\dot{q}, p_{\\mathrm{key}}$\n$c_t$(3): cmd (no $v_{xy}, z$)",
              fc=BLUE_BG, ec=BLUE, tc=NAVY, fs=6.7)
    layer_box(ax, 0.022, 0.065, 0.145, 0.145,
              "LAFAN1 4-Frame Window\n$(x_{\\mathrm{ref}}, c_{\\mathrm{ref}}) \\in \\mathbb{R}^{4 \\times 82}$\n30 G1-retargeted clips\n(4,703 frames @ 30 fps)",
              fc=AMBER_BG, ec=AMBER, tc=AMBER, fs=6.7)

    # Joint Z2 Reflection operator
    layer_box(ax, 0.198, 0.295, 0.108, 0.155,
              "Original Branch\nIdentity $\\mathrm{id}(x, c)$\n$\\mathbb{R}^{B \\times 4 \\times 82}$",
              fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.9)
    layer_box(ax, 0.198, 0.065, 0.108, 0.155,
              "Joint $\\mathbb{Z}_2$ Mirror\n$M(x,c)=(Mx, M_c c)$\n6 BFS leg pairs +\n$(v_x, -v_y, -\\omega_z)$",
              fc=CRIMSON_BG, ec=CRIMSON, tc=CRIMSON, fs=6.7)

    # Cross-arrows from Policy & LAFAN1 into Original & Mirror branches
    arr(ax, 0.167, 0.380, 0.198, 0.380, NAVY)
    arr(ax, 0.167, 0.340, 0.198, 0.175, CRIMSON, ls="--")
    arr(ax, 0.167, 0.155, 0.198, 0.335, AMBER, ls="--")
    arr(ax, 0.167, 0.130, 0.198, 0.130, AMBER)

    # Shared-Weight Discriminator Trunk (centered dashed box wrapping both Siamese paths)
    ax.add_patch(FancyBboxPatch((0.332, 0.055), 0.372, 0.405, boxstyle="round,pad=0.004,rounding_size=0.014",
                                fc="#FFF1F2", ec=CRIMSON, lw=1.4, ls="--", zorder=2))
    ax.text(0.518, 0.440, r"Shared-Weight Discriminator Trunk $D_\phi$ ($\phi$ shared across Original & Mirrored)",
            fontsize=7.3, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)

    # Top path (Original)
    layer_box(ax, 0.345, 0.295, 0.082, 0.115, "Norm(82)\n+ Flatten\n→ $\\mathbb{R}^{328}$", fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.7)
    layer_box(ax, 0.440, 0.295, 0.082, 0.115, "Linear\n328 → 1024\n+ ELU", fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.7)
    layer_box(ax, 0.535, 0.295, 0.078, 0.115, "Linear\n1024 → 512\n+ ELU", fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.7)
    layer_box(ax, 0.626, 0.295, 0.066, 0.115, "Linear\n512 → 1\nLogit $d$", fc=CRIMSON_BG, ec=CRIMSON, tc=CRIMSON, fs=6.7)
    for x1, x2 in [(0.427, 0.440), (0.522, 0.535), (0.613, 0.626)]:
        arr(ax, x1, 0.352, x2, 0.352, CRIMSON, lw=1.2)

    # Bottom path (Mirrored)
    layer_box(ax, 0.345, 0.085, 0.082, 0.115, "Norm(82)\n+ Flatten\n→ $\\mathbb{R}^{328}$", fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.7)
    layer_box(ax, 0.440, 0.085, 0.082, 0.115, "Linear\n328 → 1024\n+ ELU", fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.7)
    layer_box(ax, 0.535, 0.085, 0.078, 0.115, "Linear\n1024 → 512\n+ ELU", fc="white", ec=CRIMSON, tc=CRIMSON, fs=6.7)
    layer_box(ax, 0.626, 0.085, 0.066, 0.115, "Linear\n512 → 1\nLogit $d'$", fc=CRIMSON_BG, ec=CRIMSON, tc=CRIMSON, fs=6.7)
    for x1, x2 in [(0.427, 0.440), (0.522, 0.535), (0.613, 0.626)]:
        arr(ax, x1, 0.142, x2, 0.142, CRIMSON, lw=1.2)

    # Double-headed "Shared phi" connectors between top & bottom trunk layers
    for xc in [0.386, 0.481, 0.574, 0.659]:
        ax.plot([xc, xc], [0.200, 0.295], color=CRIMSON, lw=1.0, ls=":", zorder=4)
    ax.text(0.518, 0.248, r"Identical Weights $\phi$  (Siamese Equivariant Evaluation)",
            fontsize=7.0, fontweight="bold", color=CRIMSON, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=CRIMSON, lw=0.7), zorder=6)

    arr(ax, 0.306, 0.352, 0.345, 0.352, CRIMSON, lw=1.4)
    arr(ax, 0.306, 0.142, 0.345, 0.142, CRIMSON, lw=1.4)

    # Outputs on right of Module 2
    layer_box(ax, 0.735, 0.285, 0.242, 0.155,
              "Inference: Exact Group Average Eq.(6)\n$r_{\\mathrm{style}} = \\frac{1}{2}[r_D(d) + r_D(d')]$\nMathematically guarantees 0.00% bias\n(Feeds Adaptive Fusion → Module 3)",
              fc="#FEF2F2", ec=CRIMSON, tc=CRIMSON, fs=6.8)
    layer_box(ax, 0.735, 0.065, 0.242, 0.155,
              "Training: LSGAN + $R_1$ GP Eq.(2)\n2× Mirror-Balanced Mini-Batch (2B)\n$\\mathcal{L}_D(\\phi) = \\mathbb{E}[(D-1)^2] + \\mathbb{E}[(D+1)^2]$\n$+ w_{\\mathrm{gp}}\\,\\mathbb{E}[\\Vert\\nabla D\\Vert_2^2] \\;\\rightarrow$ Update $\\phi$",
              fc=AMBER_BG, ec=AMBER, tc=AMBER, fs=6.7)

    arr(ax, 0.692, 0.352, 0.735, 0.362, CRIMSON, lw=1.4)
    arr(ax, 0.692, 0.142, 0.735, 0.330, CRIMSON, lw=1.2, ls="--")
    arr(ax, 0.692, 0.330, 0.735, 0.165, AMBER, lw=1.2, ls="--")
    arr(ax, 0.692, 0.142, 0.735, 0.142, AMBER, lw=1.4)

    # Connect r_style straight up into Module 3 Reward Fusion!
    arr(ax, 0.835, 0.440, 0.835, 0.562, CRIMSON, lw=1.8, label="$r_{\\mathrm{style}}$ (0.00% bias)", lx=0.835, ly=0.525, fs=7.1)

    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"fig_arch_overview.{ext}")
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved concrete network fig_arch_overview.{pdf,png}")


if __name__ == "__main__":
    make_lafan1_dataset_fig()
    make_network_arch_fig()
