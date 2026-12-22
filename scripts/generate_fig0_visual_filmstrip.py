# -*- coding: utf-8 -*-
"""Extract high-resolution Isaac Sim keyframe filmstrips from our real rendered MP4 demos
and assemble a publication-grade 2-row visual showcase figure:
  docs/figures/fig0_visual_showcase.{png,pdf}
"""
import os
import numpy as np
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID_DIR = os.path.join(REPO, "backup", "videos")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_frames_at_seconds(mp4_path, times_sec):
    reader = imageio.get_reader(mp4_path)
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 30.0))
    n_frames = reader.count_frames()
    frames = []
    for t in times_sec:
        idx = min(max(int(round(t * fps)), 0), max(n_frames - 1, 0))
        img = reader.get_data(idx)
        # Center-crop slightly to zoom in nicely on the Unitree G1 robot
        h, w, _ = img.shape
        y0, y1 = int(h * 0.14), int(h * 0.90)
        x0, x1 = int(w * 0.20), int(w * 0.80)
        frames.append(img[y0:y1, x0:x1])
    reader.close()
    return frames


def main():
    times = [2.5, 9.0, 16.5, 25.0, 33.5]
    labels_top = [
        "t = 2.5 s\nStraight Walk",
        "t = 9.0 s\nCCW Left Turn",
        "t = 16.5 s\n180° Reversed",
        "t = 25.0 s\nCW Right Turn",
        "t = 33.5 s\nClosed Fig-8",
    ]
    labels_bot = [
        "t = 2.5 s\nStraight Walk",
        "t = 9.0 s\nLeft Steering",
        "t = 16.5 s\nMid-Turn Gait",
        "t = 25.0 s\nRight Steering",
        "t = 33.5 s\nStable Recovery",
    ]

    f_sym = load_frames_at_seconds(os.path.join(VID_DIR, "symcamp_3000_turn360_fig8.mp4"), times)
    f_adp = load_frames_at_seconds(os.path.join(VID_DIR, "adaptive_v2_3000_turn360_fig8.mp4"), times)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.6))
    plt.subplots_adjust(wspace=0.04, hspace=0.22, left=0.05, right=0.99, top=0.91, bottom=0.03)

    for col in range(5):
        ax0 = axes[0, col]
        ax0.imshow(f_sym[col])
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor("#2563EB")
            sp.set_linewidth(1.1)
        ax0.set_title(labels_top[col], fontsize=9.0, pad=4, color="#1E3A8A", fontweight="bold")

        ax1 = axes[1, col]
        ax1.imshow(f_adp[col])
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#059669")
            sp.set_linewidth(1.1)
        ax1.set_title(labels_bot[col], fontsize=9.0, pad=4, color="#065F46", fontweight="bold")

    axes[0, 0].set_ylabel("(a) Sym-VCAMP\n(Flat Baseline, KS=0.220)", fontsize=9.5, fontweight="bold", color="#1E3A8A", labelpad=8)
    axes[1, 0].set_ylabel("(b) Adaptive Sym-VCAMP\n(83.0% Terrain, KS=0.220)", fontsize=9.5, fontweight="bold", color="#065F46", labelpad=8)

    fig.suptitle("Unitree G1 (29-DOF) Qualitative Locomotion & Steering Snapshots in Isaac Sim 5.1",
                 fontsize=11.5, fontweight="bold", y=0.98)

    for ext in ("png", "pdf"):
        out_p = os.path.join(FIG_DIR, f"fig0_visual_showcase.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        print("Saved", out_p)


if __name__ == "__main__":
    main()
