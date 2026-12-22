# -*- coding: utf-8 -*-
"""Generate Figure 6: Zero-Shot Isaac Lab (PhysX) -> MuJoCo Sim2Sim Push-Recovery Strip.
Reads backup/videos/mujoco_sim2sim_adaptive_v2_push.mp4 and writes
docs/figures/fig5_mujoco_sim2sim_showcase.{png,pdf}.
"""
import os
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MP4_PATH = os.path.join(REPO, "backup", "videos", "mujoco_sim2sim_adaptive_v2_push.mp4")
FIG_DIR = os.path.join(REPO, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    reader = imageio.get_reader(MP4_PATH)
    fps = float(reader.get_meta_data().get("fps", 50.0))
    n_frames = reader.count_frames()

    times = [1.5, 3.2, 5.5, 10.2, 17.2]
    titles = [
        "t = 1.5 s\nZero-Shot Walk",
        "t = 3.2 s\nPush #1 (+1.4 m/s)",
        "t = 5.5 s\nUpright Restored",
        "t = 10.2 s\nPush #3 (+1.4 m/s)",
        "t = 17.2 s\nPush #5 Recovery",
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2})
    fig, axes = plt.subplots(1, 5, figsize=(13.6, 3.1))
    plt.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.80, bottom=0.04)

    for col, (t, ttl) in enumerate(zip(times, titles)):
        idx = min(max(int(round(t * fps)), 0), max(n_frames - 1, 0))
        img = reader.get_data(idx)
        h, w, _ = img.shape
        # Crop out top overlay text banner cleanly for publication figure
        crop = img[int(h * 0.14):int(h * 0.94), int(w * 0.14):int(w * 0.86)]
        ax = axes[col]
        ax.imshow(crop)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#0284C7")
            sp.set_linewidth(1.2)
        ax.set_title(ttl, fontsize=9.0, pad=5, color="#0369A1", fontweight="bold")

    reader.close()
    fig.suptitle("Zero-Shot Cross-Engine Sim2Sim Transfer (Isaac Lab PhysX → MuJoCo): Adaptive Sym-VCAMP under ±1.4 m/s Lateral Pushes",
                 fontsize=10.8, fontweight="bold", y=0.96)

    for ext in ("png", "pdf"):
        out_p = os.path.join(FIG_DIR, f"fig5_mujoco_sim2sim_showcase.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        print("Saved", out_p)


if __name__ == "__main__":
    main()
