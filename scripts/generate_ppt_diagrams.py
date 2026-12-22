"""Generate two high-DPI technical diagrams for the SJTU-style G1 Adaptive Sym-VCAMP PPT.

Outputs:
  1. docs/figures/ppt_fig_system_arch.png    -- End-to-end Adaptive Sym-VCAMP system architecture
  2. docs/figures/ppt_fig_algorithm_logic.png -- (A) Joint Z2 Equivariance vs baselines, (B) Deadzone Gate lambda_t dynamics
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Configure Chinese-compatible font on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(r"D:\Projects\isaac-g1-amp-locomotion\docs\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# SJTU Academic Palette
CRIMSON = "#9E1B22"
CRIMSON_LIGHT = "#FDF2F2"
CRIMSON_BORDER = "#C84B52"
NAVY = "#1E3A5F"
NAVY_LIGHT = "#EEF4FA"
GREEN = "#1B7A4E"
GREEN_LIGHT = "#EDF8F2"
AMBER = "#C86D1F"
AMBER_LIGHT = "#FEF6EC"
SLATE = "#334155"
GRAY_BG = "#F8FAFC"
GRAY_BORDER = "#CBD5E1"


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=NAVY, title_color=NAVY,
             lw=1.8, title_fs=11, body_fs=9.0, radius=0.018, badge=None, badge_fc=CRIMSON):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if badge:
        bw = min(w * 0.45, 0.16)
        bh = 0.042
        bb = FancyBboxPatch(
            (x + 0.012, y + h - bh * 0.55), bw, bh,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=badge_fc, edgecolor="none", zorder=5
        )
        ax.add_patch(bb)
        ax.text(x + 0.012 + bw / 2, y + h - bh * 0.55 + bh / 2, badge,
                color="white", fontsize=8.0, fontweight="bold",
                ha="center", va="center", zorder=6)
    if body:
        ax.text(x + w / 2, y + h * 0.72, title,
                color=title_color, fontsize=title_fs, fontweight="bold",
                ha="center", va="center", zorder=4)
        ax.text(x + w / 2, y + h * 0.34, body,
                color="#1E293B", fontsize=body_fs,
                ha="center", va="center", linespacing=1.32, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title,
                color=title_color, fontsize=title_fs, fontweight="bold",
                ha="center", va="center", zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=2.0, rad=0.0, label="", lx=None, ly=None,
               label_color=None, fs=8.5, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, color=label_color or color, fontsize=fs,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                zorder=6)


def make_system_arch():
    fig, ax = plt.subplots(figsize=(13.6, 6.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Subtle background lane panels
    lane1 = FancyBboxPatch((0.015, 0.56), 0.97, 0.40, boxstyle="round,pad=0.005,rounding_size=0.02",
                           fc="#F8FAFC", ec="#E2E8F0", lw=1.2, zorder=1)
    lane2 = FancyBboxPatch((0.015, 0.04), 0.585, 0.48, boxstyle="round,pad=0.005,rounding_size=0.02",
                           fc="#FFF8F8", ec="#F2D0D2", lw=1.2, zorder=1)
    lane3 = FancyBboxPatch((0.62, 0.04), 0.365, 0.48, boxstyle="round,pad=0.005,rounding_size=0.02",
                           fc="#F4FAF7", ec="#C5E6D5", lw=1.2, zorder=1)
    for p in (lane1, lane2, lane3):
        ax.add_patch(p)

    # Lane headers
    ax.text(0.03, 0.945, "① 盲态本体感知—高频策略执行闭环 (Blind Proprioceptive RL Loop)",
            fontsize=10.5, fontweight="bold", color=NAVY, va="center")
    ax.text(0.03, 0.492, "② 创新一：防捷径联合镜像等变对抗判别器 (Sym-VCAMP)",
            fontsize=10.5, fontweight="bold", color=CRIMSON, va="center")
    ax.text(0.635, 0.492, "③ 创新二：扰动感知死区门控 (Adaptive Gate)",
            fontsize=10.5, fontweight="bold", color=GREEN, va="center")

    # --- Top Lane Boxes ---
    draw_box(
        ax, 0.03, 0.61, 0.21, 0.28,
        "物理仿真环境 (多地形+DR)",
        "Unitree G1 (29-DOF)\n• 训练：Isaac Lab (4096并行)\n• 零样本迁移：MuJoCo CPU\n• 盲态：无视觉 / 无高程图",
        fc=NAVY_LIGHT, ec=NAVY, title_color=NAVY, title_fs=10.5, body_fs=8.8
    )
    draw_box(
        ax, 0.285, 0.61, 0.21, 0.28,
        "本体观测编码 (495维)",
        "5帧历史堆叠 (5 × 99D)\n• IMU 角速度 ω, 重力投影 g\n• 速度指令 c = (vx, vy, ωz)\n• 关节位置 q, 速度 dq, 动作 a",
        fc="white", ec=NAVY, title_color=NAVY, title_fs=10.5, body_fs=8.8
    )
    draw_box(
        ax, 0.54, 0.61, 0.20, 0.28,
        "PPO 策略网络 (50 Hz)",
        "Actor MLP: [512-256-128-29]\nCritic MLP: [512-256-128-1]\n• 零手工步态整形惩罚\n• 端到端输出目标关节偏移",
        fc=NAVY_LIGHT, ec=NAVY, title_color=NAVY, title_fs=10.5, body_fs=8.8
    )
    draw_box(
        ax, 0.785, 0.61, 0.18, 0.28,
        "底层 PD 控制 (200 Hz)",
        "29 关节独立刚度/阻尼 PD\nτ = Kp(q* − q) − Kd·dq\n• 跨引擎参数一致\n• 直接驱动物理关节",
        fc="white", ec=NAVY, title_color=NAVY, title_fs=10.5, body_fs=8.8
    )

    # Top lane arrows
    draw_arrow(ax, 0.24, 0.75, 0.285, 0.75, color=NAVY)
    draw_arrow(ax, 0.495, 0.75, 0.54, 0.75, color=NAVY, label="o_t", ly=0.79)
    draw_arrow(ax, 0.74, 0.75, 0.785, 0.75, color=NAVY, label="a_t", ly=0.79)
    # Feedback loop arrow along top of boxes (cleanly below lane header)
    draw_arrow(ax, 0.875, 0.89, 0.135, 0.89, color=NAVY, rad=0.035, lw=1.6, ls="--",
               label="200 Hz 关节力矩 τ 驱动物理步进", lx=0.505, ly=0.916, fs=8.2)

    # --- Bottom-Left Lane (Sym-VCAMP) ---
    draw_box(
        ax, 0.03, 0.26, 0.21, 0.19,
        "防捷径局部特征 (82维)",
        "x_t (79D 局部姿态/速度)\n+ c_t (3D 速度指令)\n× 剔除绝对高度 z 与全局朝向",
        fc="white", ec=CRIMSON_BORDER, title_color=CRIMSON, title_fs=10.0, body_fs=8.4
    )
    draw_box(
        ax, 0.03, 0.065, 0.21, 0.155,
        "LAFAN1 人类动捕库",
        "29-DOF 重定向专家步态\n正走 / 转向 / 变速多样片段",
        fc=AMBER_LIGHT, ec=AMBER, title_color=AMBER, title_fs=10.0, body_fs=8.4
    )
    draw_box(
        ax, 0.275, 0.16, 0.145, 0.25,
        "联合 Z2 镜像\n算子 M(x,c)",
        "左右6对腿部镜像\n+ 指令 (vx,-vy,-ωz)\n训练样本双向增广\n消除样本单侧偏斜",
        fc=CRIMSON_LIGHT, ec=CRIMSON, title_color=CRIMSON, title_fs=9.8, body_fs=8.2
    )
    draw_box(
        ax, 0.448, 0.16, 0.138, 0.25,
        "条件判别器\nD(x_t, c_t)",
        "LSGAN + 梯度惩罚\n推理群平均打分:\nr_style =\n½[r_D + r_D(M)]",
        fc=CRIMSON_LIGHT, ec=CRIMSON, title_color=CRIMSON, title_fs=9.8, body_fs=8.2,
        badge="偏见 0.00%", badge_fc=CRIMSON
    )

    draw_arrow(ax, 0.135, 0.61, 0.135, 0.45, color=CRIMSON, label="策略轨迹", lx=0.085, ly=0.535)
    draw_arrow(ax, 0.24, 0.35, 0.275, 0.31, color=CRIMSON)
    draw_arrow(ax, 0.24, 0.14, 0.275, 0.23, color=AMBER)
    draw_arrow(ax, 0.42, 0.285, 0.448, 0.285, color=CRIMSON)

    # --- Bottom-Right Lane (Adaptive Perturbation Gate) ---
    draw_box(
        ax, 0.638, 0.26, 0.155, 0.19,
        "IMU 扰动监测",
        "实时检测非平地异常:\n• 角速度 ||ω_xy||\n• 重力倾角 ||g_xy||",
        fc="white", ec=GREEN, title_color=GREEN, title_fs=10.0, body_fs=8.4
    )
    draw_box(
        ax, 0.818, 0.26, 0.15, 0.19,
        "死区门控 λ_t",
        "ω_th=1.25, θ_th=15°\n指数衰减 γ_m=0.80\nλ_t ∈ [0.50, 0.78]",
        fc=GREEN_LIGHT, ec=GREEN, title_color=GREEN, title_fs=10.0, body_fs=8.4,
        badge="v2 校准", badge_fc=GREEN
    )
    draw_box(
        ax, 0.638, 0.065, 0.33, 0.155,
        "动态奖励融合：r_t = (1 − λ_t) r_style + λ_t r_task",
        "• 平地正常步态：λ_t = 0.50 (休眠) → 零误触发，保自然度 KS=0.220\n• 路缘/冰面/强推：λ_t → 0.78 (激活) → 瞬时释放任务权重，生存率 83.0%",
        fc=GREEN_LIGHT, ec=GREEN, title_color=GREEN, title_fs=9.6, body_fs=8.4
    )

    draw_arrow(ax, 0.39, 0.61, 0.71, 0.45, color=GREEN, rad=-0.05, ls="--",
               label="本体 IMU (ω_xy, g_xy)", lx=0.54, ly=0.542, fs=8.1)
    draw_arrow(ax, 0.793, 0.355, 0.818, 0.355, color=GREEN)
    draw_arrow(ax, 0.893, 0.26, 0.85, 0.22, color=GREEN)
    draw_arrow(ax, 0.586, 0.20, 0.638, 0.155, color=CRIMSON, label="r_style", lx=0.610, ly=0.145, fs=8.2)
    # Clean vertical feedback arrow in the gap between Lane 2 and Lane 3 (no box overlap!)
    ax.plot([0.638, 0.610, 0.610], [0.185, 0.185, 0.575], color=CRIMSON, lw=2.2, zorder=4)
    draw_arrow(ax, 0.610, 0.570, 0.640, 0.610, color=CRIMSON, lw=2.2)
    ax.text(0.610, 0.405, "PPO 总奖励 r_t\n更新策略", color=CRIMSON, fontsize=8.2,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CRIMSON, lw=0.9, alpha=0.95), zorder=6)

    out_path = OUT_DIR / "ppt_fig_system_arch.png"
    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


def make_algorithm_logic():
    fig = plt.figure(figsize=(13.4, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: Mechanism comparison diagram
    ax1 = fig.add_axes([0.02, 0.06, 0.46, 0.88])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")

    ax1.text(0.5, 0.96, "(A) 关键技术一：防捷径联合镜像等变判别机制",
             fontsize=11.5, fontweight="bold", color=CRIMSON, ha="center", va="center")

    draw_box(
        ax1, 0.03, 0.66, 0.94, 0.23,
        "1. 传统 AMP-Base：无镜像约束 → 判别器内生偏见",
        "• 策略单步等变误差仅 5.97%，但判别器对左右镜像打分存在 −14.5% 偏见\n• 结论：真正把机器人“教瘸”的是判别器（而非策略网络本身）",
        fc="#FEF2F2", ec="#DC2626", title_color="#991B1B", title_fs=10.0, body_fs=8.8
    )
    draw_box(
        ax1, 0.03, 0.36, 0.94, 0.23,
        "2. 仅指令条件化 VC-AMP：小样本方向稀疏 → 单侧坍缩",
        "• 引入指令条件 c_t 后按方向分桶打分，但动捕库中左右转向片段极不均衡\n• 导致 1800 iter 时左右 360° 转向能力出现 88.7% 严重单侧偏斜",
        fc=AMBER_LIGHT, ec=AMBER, title_color="#9A3412", title_fs=10.0, body_fs=8.8
    )
    draw_box(
        ax1, 0.03, 0.04, 0.94, 0.25,
        "3. 本文 Sym-VCAMP：防捷径 + 联合 Z2 镜像 + 群平均打分",
        "• 剔除绝对高度 z 与全局朝向，保留 82D 局部特征 (x_t, c_t)\n• 联合镜像 M(x,c) 双向增广数据 + 推理群平均 ½[r_D + r_D(M)]\n• 效果：判别器偏见归零 (0.00%)，360° 左右转向差 0.94%，MMD² 降 43%",
        fc=GREEN_LIGHT, ec=GREEN, title_color=GREEN, title_fs=10.0, body_fs=8.8
    )
    draw_arrow(ax1, 0.5, 0.66, 0.5, 0.59, color="#64748B", lw=1.8)
    draw_arrow(ax1, 0.5, 0.36, 0.5, 0.29, color=GREEN, lw=2.0)

    # Right panel: Adaptive Perturbation Gate Dynamics (exact mathematical curve)
    ax2 = fig.add_axes([0.54, 0.14, 0.43, 0.74])
    t = np.linspace(0, 4.0, 400)
    dt = t[1] - t[0]

    # Simulated IMU disturbance: normal walking ripple (0-1.2s), lateral push/curb shock (1.2-1.5s), recovery (1.5-4.0s)
    w_xy = 0.35 + 0.22 * np.abs(np.sin(2 * np.pi * 1.4 * t))
    shock = 2.1 * np.exp(-((t - 1.35) / 0.14) ** 2)
    w_xy = w_xy + shock

    def sim_gate(w, w_th, w_span, lam_base=0.50, lam_max=0.78, decay=0.80):
        # Step at 50 Hz equivalent
        lam = np.zeros_like(w)
        mem = 0.0
        for i, val in enumerate(w):
            raw = np.clip((val - w_th) / w_span, 0.0, 1.0)
            # Scale decay per dt (reference 0.02s step -> decay=0.80)
            eff_decay = decay ** (dt / 0.02)
            mem = max(raw, mem * eff_decay)
            lam[i] = lam_base + (lam_max - lam_base) * mem
        return lam

    lam_v2 = sim_gate(w_xy, w_th=1.25, w_span=1.10, lam_base=0.50, lam_max=0.78, decay=0.80)
    lam_v1 = sim_gate(w_xy, w_th=0.45, w_span=0.85, lam_base=0.50, lam_max=0.82, decay=0.85)
    lam_fix = np.full_like(t, 0.50)

    # Shaded regions
    ax2.axvspan(0.0, 1.12, color="#ECFDF5", alpha=0.85, label="平地正常步态死区 (λ_t ≡ 0.50)")
    ax2.axvspan(1.12, 1.75, color="#FEF2F2", alpha=0.85, label="强推 / 路缘冲击触发区")

    ax2.plot(t, lam_fix, color="#64748B", ls=":", lw=2.0, label="Fixed-λ 基线 (恒定 0.50)")
    ax2.plot(t, lam_v1, color=AMBER, ls="--", lw=2.2, label="未校准门控 v1 (ω_th=0.45，平地误触发)")
    ax2.plot(t, lam_v2, color=CRIMSON, ls="-", lw=2.8, label="死区校准门控 v2 (Ours: ω_th=1.25, γ_m=0.80)")

    # Secondary axis for IMU angular velocity
    ax2_r = ax2.twinx()
    ax2_r.plot(t, w_xy, color=NAVY, alpha=0.35, lw=1.4, label="IMU 扰动 ||ω_xy|| (rad/s)")
    ax2_r.axhline(1.25, color=NAVY, ls="-.", lw=1.0, alpha=0.55)
    ax2_r.text(3.92, 1.32, "死区阈值 ω_th=1.25", color=NAVY, fontsize=8.0, ha="right", alpha=0.85)
    ax2_r.set_ylabel("IMU 角速度 ||ω_xy|| (rad/s)", color=NAVY, fontsize=9.5)
    ax2_r.set_ylim(0, 3.2)
    ax2_r.tick_params(axis="y", labelcolor=NAVY, labelsize=8.5)

    # Annotations
    ax2.annotate("v1 在平地摆动时即误触发\n→ 步态僵硬 (KS=0.349)",
                 xy=(0.55, 0.565), xytext=(0.15, 0.69),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3),
                 fontsize=8.2, color="#9A3412", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=AMBER, alpha=0.92))
    ax2.annotate("瞬时升至 λ_max=0.78\n释放任务权重保平衡",
                 xy=(1.38, 0.78), xytext=(1.95, 0.77),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.4),
                 fontsize=8.2, color=CRIMSON, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CRIMSON, alpha=0.92))
    ax2.annotate("指数衰减回落至 0.50\n恢复人类自然步态",
                 xy=(1.95, 0.506), xytext=(2.48, 0.675),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4),
                 fontsize=8.2, color=GREEN, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GREEN, alpha=0.95))

    ax2.set_title("(B) 关键技术二：扰动感知死区门控 λ_t 时序响应机理",
                  fontsize=11.5, fontweight="bold", color=CRIMSON, pad=10)
    ax2.set_xlabel("仿真时间 t (s)", fontsize=9.5, color=SLATE)
    ax2.set_ylabel("任务奖励动态权重 λ_t", fontsize=9.5, color=CRIMSON)
    ax2.set_xlim(0, 4.0)
    ax2.set_ylim(0.45, 0.87)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.tick_params(labelsize=8.5)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    out_path = OUT_DIR / "ppt_fig_algorithm_logic.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    make_system_arch()
    make_algorithm_logic()
