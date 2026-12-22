# -*- coding: utf-8 -*-
"""Extract high-resolution Isaac Sim keyframe filmstrips from our real rendered MP4 demos
and assemble a publication-grade 3-row visual showcase figure:
  (a) Sym-VCAMP: Flat natural gait + 360-deg / Figure-8 steering
  (b) Adaptive Sym-VCAMP: Post-terrain flat gait & steering preservation
  (c) Adaptive Sym-VCAMP: 4cm discrete random curbs + repeated ±1.30 m/s lateral push recovery
Writes docs/figures/fig0_visual_showcase.{png,pdf}.
"""
import os
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID_DIR = os.path.join(REPO, "backup", "videos")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_frames_at_seconds(mp4_path, times_sec, crop=(0.14, 0.90, 0.20, 0.80)):
    reader = imageio.get_reader(mp4_path)
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 30.0))
    n_frames = reader.count_frames()
    frames = []
    y0r, y1r, x0r, x1r = crop
    for t in times_sec:
        idx = min(max(int(round(t * fps)), 0), max(n_frames - 1, 0))
        img = reader.get_data(idx)
        h, w, _ = img.shape
        frames.append(img[int(h * y0r):int(h * y1r), int(w * x0r):int(w * x1r)])
    reader.close()
    return frames


def main():
    times_flat = [2.5, 9.0, 16.5, 25.0, 33.5]
    times_terr = [1.0, 4.0, 6.0, 8.0, 16.0]

    labels_a = [
        "t = 2.5 s\nStraight Walk",
        "t = 9.0 s\nCCW Left Turn",
        "t = 16.5 s\n180° Reversed",
        "t = 25.0 s\nCW Right Turn",
        "t = 33.5 s\nClosed Fig-8",
    ]
    labels_b = [
        "t = 2.5 s\nStraight Walk",
        "t = 9.0 s\nLeft Steering",
        "t = 16.5 s\nMid-Turn Gait",
        "t = 25.0 s\nRight Steering",
        "t = 33.5 s\nStable Recovery",
    ]
    labels_c = [
        "t = 1.0 s\n4 cm Curbs Walk",
        "t = 4.0 s\nPush #1 (+1.3 m/s)",
        "t = 6.0 s\nUpright Restored",
        "t = 8.0 s\nPush #2 (−1.3 m/s)",
        "t = 16.0 s\nPush #4 Recovery",
    ]

    f_sym = load_frames_at_seconds(os.path.join(VID_DIR, "symcamp_3000_turn360_fig8.mp4"), times_flat)
    f_adp = load_frames_at_seconds(os.path.join(VID_DIR, "adaptive_v2_3000_turn360_fig8.mp4"), times_flat)
    f_ter = load_frames_at_seconds(
        os.path.join(VID_DIR, "adaptive_v2_3000_terrain_push.mp4"),
        times_terr,
        crop=(0.12, 0.94, 0.14, 0.86),
    )

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2})
    fig, axes = plt.subplots(3, 5, figsize=(13.6, 8.3))
    plt.subplots_adjust(wspace=0.04, hspace=0.26, left=0.06, right=0.99, top=0.93, bottom=0.02)

    rows = [
        (f_sym, labels_a, "#2563EB", "#1E3A8A", "(a) Sym-VCAMP\nFlat 360° & Fig-8\n(KS = 0.220)"),
        (f_adp, labels_b, "#059669", "#065F46", "(b) Adaptive Sym-VCAMP\nFlat Preservation\n(KS = 0.220)"),
        (f_ter, labels_c, "#DC2626", "#991B1B", "(c) Adaptive Sym-VCAMP\n4 cm Curbs + ±1.3 m/s\nPush Recovery (100%)"),
    ]

    for r_idx, (frames, labels, edge_c, txt_c, ylabel) in enumerate(rows):
        for c_idx in range(5):
            ax = axes[r_idx, c_idx]
            ax.imshow(frames[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(edge_c)
                sp.set_linewidth(1.1)
            ax.set_title(labels[c_idx], fontsize=8.8, pad=4, color=txt_c, fontweight="bold")
        axes[r_idx, 0].set_ylabel(ylabel, fontsize=9.0, fontweight="bold", color=txt_c, labelpad=8)

    fig.suptitle("Unitree G1 (29-DOF) Qualitative Locomotion, 360° Steering & Blind Terrain Push-Recovery in Isaac Sim 5.1",
                 fontsize=11.3, fontweight="bold", y=0.985)

    for ext in ("png", "pdf"):
        out_p = os.path.join(FIG_DIR, f"fig0_visual_showcase.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        print("Saved", out_p)


if __name__ == "__main__":
    main()
