# Adaptive Sym-VCAMP: Natural & Perturbation-Resilient Blind Humanoid Locomotion on Unitree G1 (29-DOF)

> **自适应对称等变速度条件对抗运动先验：面向自然步态与复杂盲地形抗扰的人形机器人运动控制**  
> *Built on NVIDIA Isaac Sim 5.1 / Isaac Lab 2.3 (`legged_lab` + `rsl_rl`) with Zero-Shot Cross-Engine Sim2Sim Verification in MuJoCo*

[![Platform](https://img.shields.io/badge/Isaac%20Lab-2.3.2%20%2F%20Isaac%20Sim%205.1-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![Sim2Sim](https://img.shields.io/badge/Zero--Shot%20Sim2Sim-MuJoCo-0052CC)](#33-zero-shot-cross-engine-sim2sim-isaac-lab-physx--mujoco)
[![Robot](https://img.shields.io/badge/Robot-Unitree%20G1%20(29--DOF)-9E1B22)](https://www.unitree.com/g1)
[![Status](https://img.shields.io/badge/Verification-Simulation%20%2B%20Cross--Engine%20Sim2Sim-informational)](#6-scope--limitations)

<p align="center">
  <img src="docs/figures/fig0_visual_showcase.png" width="96%" alt="Unitree G1 Isaac Sim Showcase" />
</p>

---

## 1. Overview & Motivation

Training a 29-DOF humanoid robot (**Unitree G1**) with **Adversarial Motion Priors (AMP)** from a compact human mocap dataset (**157.2 s AMASS/ACCAD**, 30 retargeted clips) without handcrafted gait-shaping penalties exposes **three coupled failure modes** when moving from flat ground to blind uneven terrains and strong 3D external pushes:

1. **Discriminator Mirror Bias (`−14.5%`)**: Even when the actor policy is regularized with mirror loss (single-step equivariance error only `5.97%`), an unconstrained AMP discriminator exhibits a **`−14.5%` reward bias** on exact left-right mirrors (`0.9273 → 0.7930`), continuously teaching the robot to limp.
2. **Small-Sample Directional Starvation (`88.7%` turning asymmetry)**: Conditioning the discriminator directly on 3D velocity commands `c = (vx, vy, ωz)` without joint symmetry splits sparse turning clips unevenly, causing severe unilateral turning collapse; keeping actual base linear velocity in the discriminator state further causes a velocity-shortcut leak.
3. **Style–Survival Trade-off on Blind Terrains**: Under mixed uneven terrains (4 cm curbs, 11.3° slopes, 5 cm rough gravel, μ=0.18 ice) and 3D pushes, a static task–style fusion weight `Fixed-λ` either suppresses emergency recovery strides (`λ = 0.50`: `70.8%±1.5%` survival, `ice = 15.3%`) or degrades flat-ground human naturalness (`λ = 0.65`: `KS_leg12 = 0.275±0.013`, `MMD² = 0.0911±0.007`; `λ = 0.78`: `KS_leg12 = 0.296±0.023`, `MMD² = 0.1028±0.012`; `λ = 0.50`: `KS_leg12 = 0.319±0.011`, `MMD² = 0.1106±0.007`).

---

## 2. Method: Adaptive Sym-VCAMP

<p align="center">
  <img src="docs/figures/ppt_fig_system_arch.png" width="96%" alt="Adaptive Sym-VCAMP System Architecture" />
</p>

### Core Technical Innovations

1. **Shortcut-Free Joint $\mathbb{Z}_2$ Mirror-Equivariant Discriminator (`Sym-VCAMP`)**
   - **Shortcut-Free 82D Features**: Removes base world height `z` and actual base horizontal velocity `v_xy` from discriminator inputs, keeping 79D local kinematics (`ω_base`, `q`, `dq`, 6 key-body local positions) + 3D velocity command `c = (vx, vy, ωz)`.
   - **Joint Mirror Operator $\widetilde{\mathcal{M}}(x, c) = (\mathcal{M}_x x, \mathcal{M}_c c)$**: Audited against Isaac Lab **PhysX BFS joint ordering** (6 bilateral leg pairs `(0,1), (3,4), (6,7), (9,10), (13,14), (17,18)`), simultaneously mirroring state and command `(vx, -vy, -ωz)` during training batch augmentation.
   - **Exact Group-Averaged Inference Reward**: $r^{\text{Sym-VCAMP}}_{\text{style}}(x, c) = \frac{1}{2}[r_D(x,c) + r_D(\mathcal{M}_x x, \mathcal{M}_c c)]$, mathematically reducing discriminator mirror bias to **`0.00%`**.

2. **Local-Ground Height Invariance + Deadzone-Calibrated Perturbation Gate (`Adaptive Gate λ_t`)**
   - **Local-Ground Relative Z**: Replaces world-frame height references with instantaneous lowest stance-foot height `min(z_left_foot, z_right_foot) - 0.03 m` so slopes and curbs never trigger false height penalties or terminations.
   - **Proprioceptive Deadzone Gate (Pure Blind IMU)**: Uses only latest-frame angular velocity `||ω_xy||` and yaw-removed torso tilt `||n_xy||` from the 495D proprioceptive history (`5 × [3 ω + 6 rot_tan_norm + 3 cmd + 29 q + 29 dq + 29 a]`):
     - Calibrated deadzone (`ω_th = 1.25 rad/s`, `Δ_ω = 1.50`, `g_th = 0.26 ≈ 15°`, `Δ_g = 0.24`, exponential memory `γ_m = 0.80`, `λ_t ∈ [0.50, 0.78]`): stays strictly dormant (`λ_t ≡ 0.50`) during normal flat walking to preserve human naturalness, and rapidly ramps to `0.78` upon curb trips, ice slips, or 3D pushes.

<p align="center">
  <img src="docs/figures/ppt_fig_algorithm_logic.png" width="96%" alt="Algorithm Mechanism and Deadzone Gate Dynamics" />
</p>

---

## 3. Experimental Results

All core ablations run for **3000 iterations** (4096 parallel envs) with **zero handcrafted gait-shaping penalties** (no symmetry/anti-hop penalty patches) and are evaluated under audited PhysX BFS leg indices.

### 3.1 Flat-Ground 3000-Iter Ablation & 360° Turning Symmetry (Full 3-Seed × 4-Group)

| Method (3000 iter, Flat, 3-Seed) | Vel Cond | Joint $\mathbb{Z}_2$ Sym | Vel Corr $\rho$ ↑ | `LegAI` ↓ | `@1.0 KS_leg12` ↓ | `@1.0 MMD²` ↓ | 34s CCW/CW 360° Yaw (Gap ↓) | `|Fig-8|` Yaw ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base` (Baseline) | ✗ | ✗ | 0.5661 ± 0.3068 | 11.22 ± 0.65% | 0.261 ± 0.046 | 0.0495 ± 0.0242 | $+490.4^\circ / -578.7^\circ$ (23.1 ± 23.6%) | $25.9^\circ \pm 31.6^\circ$ |
| `Sym-AMP` | ✗ | ✓ | 0.8931 ± 0.0010 | **4.91 ± 0.46%** | **0.221 ± 0.008** | 0.0414 ± 0.0046 | $+691.3^\circ / -716.9^\circ$ (3.8 ± 2.5%) | $7.0^\circ \pm 1.4^\circ$ |
| `VC-AMP` | ✓ | ✗ | 0.8863 ± 0.0133 | 8.87 ± 0.53% | 0.245 ± 0.008 | 0.0458 ± 0.0039 | $+755.8^\circ / -673.8^\circ$ (11.5 ± 4.6%) | $5.3^\circ \pm 6.9^\circ$ |
| **`Sym-VCAMP` (Ours)** | **✓** | **✓** | **0.9198 ± 0.0299** | 5.49 ± 0.52% | 0.227 ± 0.018 | **0.0289 ± 0.0041** (`p≤0.046` vs singles) | **`+767.9° / −757.2°` (1.8 ± 1.3%)** | **`2.8° ± 2.1°`** |

### 3.2 6-Scenario Blind Terrain & 3D Push Benchmark (144 Envs, Full 3-Seed × 8-Group Audit — 25 Isaac Models)

| Method (3000 iter) | 6-Scen Survival ↑ | Flat-Push | Run-Push | Ice ($\mu=0.18$) | Rough ($\pm 4.5$ cm) | Slope ($11.3^\circ$) | Curbs ($\pm 3.8$ cm) | Flat `KS_leg12` ↓ | Flat `KS_all29` ↓ | Flat `MMD²` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base` (Flat, 3-Seed) | 55.8% ± 3.6% | 69.4% | 25.0% | 1.4% | 86.1% | 77.8% | 75.0% | 0.261 ± 0.046 | 0.273 ± 0.035 | 0.0495 ± 0.024 |
| `Sym-AMP` (Flat, 3-Seed) | 43.0% ± 7.6% | 52.8% | 30.6% | 1.4% | 58.3% | 62.5% | 52.8% | **0.221 ± 0.008** | 0.287 ± 0.017 | 0.0414 ± 0.005 |
| `VC-AMP` (Flat, 3-Seed) | 59.0% ± 2.8% | 57.0% | 27.8% | 0.0% | 91.6% | 86.1% | 91.7% | 0.245 ± 0.008 | **0.260 ± 0.014** | 0.0458 ± 0.004 |
| `Sym-VCAMP` (Flat, 3-Seed) | 58.1% ± 0.3% | 70.8% | 29.2% | 0.0% | 83.3% | 80.5% | 84.7% | 0.227 ± 0.018 | 0.264 ± 0.003 | **0.0289 ± 0.004** |
| `Fixed-λ = 0.50` (3-Seed) | 70.8% ± 1.5% | **98.6%** | 50.0% | 15.3% | 94.4% | **98.6%** | 68.1% | 0.319 ± 0.011 | 0.362 ± 0.020 | 0.1106 ± 0.007 |
| `Fixed-λ = 0.65` (3-Seed) | 81.9% ± 5.6% | 95.8% | 66.7% | 47.2% | 97.2% | 97.2% | 87.5% | 0.275 ± 0.013 | 0.337 ± 0.018 | 0.0911 ± 0.007 |
| `Fixed-λ = 0.78` (3-Seed) | 82.4% ± 1.8% | 91.7% | 63.9% | 52.8% | 95.8% | 97.2% | 93.0% | 0.296 ± 0.023 | 0.366 ± 0.016 | 0.1028 ± 0.012 |
| `Adaptive v1` (Over-Sensitive) | **88.9%** | 91.7% | **79.2%** | **70.8%** | **100.0%** | 95.8% | 95.8% | 0.349 | 0.380 | 0.1247 |
| **`Adaptive Sym-VCAMP v2` (Ours, 3-Seed)** | **`81.9% ± 2.0%`** | 93.1% | **68.1%** | 36.1% (2.4×) | **98.6%** | **98.6%** | **`97.2% ± 3.9%`** | **`0.228 ± 0.012`** | **`0.287 ± 0.015`** | **`0.0689 ± 0.002`** |

> **Statistically Breaking the Static-$\lambda$ Naturalness Wall (Zero Overlap Across 12 Terrain Runs)**: All 9 static-$\lambda$ runs ($\lambda \in \{0.50, 0.65, 0.78\}$, 3 seeds each) remain trapped behind `KS_leg12 ≥ 0.265`, `KS_all29 ≥ 0.318`, and `MMD² ≥ 0.0819`. **Adaptive Sym-VCAMP v2 (3-seed)** breaks cleanly through that floor (`KS_leg12 = 0.228 ± 0.012`, Welch `p = 0.0010`; `KS_all29 = 0.287 ± 0.015`, `p = 0.0053`; `MMD² = 0.0689 ± 0.0016`, `p = 4.0×10⁻⁵`) while matching the high-$\lambda$ survival plateau (`81.9% ± 2.0%`, `+11.1 pp` vs `λ=0.50`, `p = 0.0045`; `2.8×` lower variance than `λ=0.65`).

<p align="center">
  <img src="docs/figures/fig4_adaptive_terrain_ablation.png" width="96%" alt="Blind Terrain Survival and Pareto Frontier" />
</p>

### 3.3 Zero-Shot Cross-Engine Sim2Sim (Isaac Lab PhysX → MuJoCo, All 24 Primary Models)

Weights trained in Isaac Lab (PhysX) are deployed **zero-shot** (no fine-tuning, no PD retuning) into the official Unitree G1 29-DOF MuJoCo model (`scene_29dof.xml`):

| Zero-Shot Policy (Isaac → MuJoCo, 3-Seed) | Flat `VelMAE` ↓ | `LegAI` ↓ | MuJoCo `KS_leg12` ↓ | Push `1.2 m/s` ↑ | Push `1.8 m/s` ↑ | Extreme `2.1 m/s` ↑ | Ice ($\mu=0.15$) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base` (Flat Baseline) | 0.090 ± 0.020 | 16.73 ± 1.13% | **0.261 ± 0.031** | 70.0 ± 35.6% | 56.7 ± 4.7% | — | 76.7 ± 18.9% |
| `Sym-AMP` (Flat) | 0.070 ± 0.013 | **1.53 ± 0.71%** | 0.286 ± 0.012 | 70.0 ± 21.6% | 50.0 ± 16.3% | — | 90.0 ± 14.1% |
| `VC-AMP` (Flat) | **0.046 ± 0.005** | 5.26 ± 1.49% | 0.328 ± 0.006 | **83.3 ± 17.0%** | **70.0 ± 16.3%** | — | 93.3 ± 9.4% |
| `Sym-VCAMP` (Flat Baseline) | 0.052 ± 0.016 | 3.19 ± 1.31% | 0.303 ± 0.033 | 73.3 ± 23.6% | 56.7 ± 20.5% | 12.5% (s42) | **100.0%** |
| `Fixed-λ = 0.50` (3-Seed) | 0.295 ± 0.021 | 2.77% | 0.388 ± 0.020 | 96.7% | 86.7% | 50.0% (s42) | **100.0%** |
| `Fixed-λ = 0.65` (3-Seed) | 0.153 ± 0.098 | **2.28%** | 0.349 ± 0.021 | **100.0%** | **90.0%** | — | **100.0%** |
| `Fixed-λ = 0.78` (3-Seed) | 0.085 ± 0.042 | 5.27% | 0.370 ± 0.020 | **100.0%** | 73.3% | — | **100.0%** |
| **`Adaptive Sym-VCAMP v2` (Ours, 3-Seed)** | **`0.073 ± 0.003`** | 2.74% | **`0.297 ± 0.012`** (`p=0.00093`) | **`100.0%`** | **`83.3% ± 4.7%`** | **`81.3% (+31.3 pp)`** | **`100.0%`** |

<p align="center">
  <img src="docs/figures/fig5_mujoco_sim2sim_showcase.png" width="96%" alt="MuJoCo Zero-Shot Push Recovery" />
</p>

<p align="center">
  <img src="docs/figures/fig6_mujoco_push_curves.png" width="96%" alt="MuJoCo Push-Strength, 8-Direction Polar Map, and Whole-Body Naturalness" />
</p>

### 3.4 50 Hz Gate Dynamics Probing & MuJoCo Sim2Real Gap Stress Suite

- **Empirical Mean Weight $\bar{\lambda}$ & Turning Deadzone Audit** (`docs/data/gate_dynamics_summary.csv`): Probing the exact training-time gate formula across the mixed-terrain training distribution (256 envs × 550 steady steps/model) shows **`Adaptive v2` operates at $\bar{\lambda} = 0.5016 \pm 0.0003$** (`91.6% ± 1.0%` dormant; `>0.55`: `0.9%`, `≥0.70`: `0.2%`)—within `0.0016` of the tested 3-seed `Fixed-λ = 0.50` baseline, yet delivering `+11.1 pp` survival and `−28.5%` `KS_leg12`. During steady flat walking and 360° turning (`ωz = 0.5 rad/s`), `v2` remains `100.0%` and `99.9%` dormant (vs. `0.1%` / `0.0%` for over-sensitive `v1`), ruling out steady-state turning deadzone misfire.
- **Zero-Shot MuJoCo Sim2Real Gap Stress Tests** (`docs/data/mujoco_sim2real_gap_stress.csv`, 12 terrain models): Across 15 s push-recovery sweeps (`±1.0 m/s`), **`Adaptive v2` (3-seed)** sustains `100.0%` survival for **0–30 ms actuator delay**, **0×–3× IMU/encoder Gaussian noise**, and **100%–80% motor torque scaling** (`86.7%` at 40 ms delay with the **lowest tracking MAE: `0.516 ± 0.067 m/s`** vs. `0.703` for `λ=0.65`; `93.3%` at 70% torque).

<p align="center">
  <img src="docs/figures/fig7_gate_dynamics.png" width="96%" alt="50 Hz Gate Dynamics Response and Dormancy Audit" />
</p>

<p align="center">
  <img src="docs/figures/fig8_mujoco_sim2real_gap.png" width="96%" alt="MuJoCo Sim2Real Gap Stress Curves (Latency, Noise, Torque Derating)" />
</p>

---

## 4. Repository Structure & Key Deliverables

```text
isaac-g1-amp-locomotion/
├── docs/
│   ├── 论文正文_Adaptive_SymVCAMP.md                          # Complete Chinese academic paper (audited formulas, 26 refs)
│   ├── 论文正文_Adaptive_SymVCAMP.docx                        # Publication-formatted Word manuscript (7 high-DPI figures)
│   ├── G1人形机器人行走项目汇报_Adaptive_SymVCAMP.pptx          # 18-slide SJTU academic presentation deck
│   ├── data/                                                 # Audited CSV summaries (BFS, terrain bench, MuJoCo Sim2Sim & sweeps)
│   └── figures/                                              # Publication PNG/PDF figures (fig0–fig6 + architecture diagrams)
├── scripts/
│   ├── patch_adaptive_symvcamp.py                            # Patches legged_lab & rsl_rl for local-Z & Adaptive Gate
│   ├── patch_symcamp.py                                      # Patches shortcut-free 82D Sym-VCAMP & joint Z2 mirror
│   ├── 61_reviewer_ablation_pipeline.sh                      # Automated GPU training + 3-suite eval pipeline
│   ├── eval_mujoco_sim2sim.py                                # Local CPU zero-shot Isaac Lab -> MuJoCo benchmark
│   ├── eval_mujoco_push_curves.py                            # Local CPU push-strength, 8-dir polar, freq & whole-body KS sweep
│   ├── plot_mujoco_push_curves.py                            # Generates Fig 6 (300 DPI PNG/PDF)
│   ├── generate_ppt_diagrams.py                              # Generates 300 DPI system architecture & algorithm logic diagrams
│   ├── build_paper_docx.py                                   # Rebuilds publication Word manuscript (.docx)
│   └── build_g1_ppt.py                                       # Rebuilds 18-slide SJTU presentation (.pptx)
└── README.md
```

---

## 5. Quickstart & Reproducibility

### Local Zero-Shot MuJoCo Sim2Sim Benchmark (CPU, ~3 min)
```bash
# 1. Core zero-shot Sim2Sim table (walk, turning, 1.2/1.8 m/s pushes, mu=0.15 ice)
python scripts/eval_mujoco_sim2sim.py

# 2. Push-strength (0.6-2.1 m/s), 8-direction polar map, frequency & whole-body KS sweep
python scripts/eval_mujoco_push_curves.py
python scripts/plot_mujoco_push_curves.py
```

### Rebuild Paper Manuscript & Presentation Deck
```bash
python scripts/build_paper_docx.py
python scripts/generate_ppt_diagrams.py
python scripts/build_g1_ppt.py
```

---

## 6. Scope & Limitations

- **Simulation + Cross-Engine Verification**: All training is performed in **Isaac Sim 5.1 / Isaac Lab 2.3 (PhysX)**, with zero-shot dynamics generalization verified in **MuJoCo**. Physical Unitree G1 hardware (**Sim2Real**) deployment has not yet been conducted.
- **Future Work**: Physical Unitree G1 Sim2Real deployment and adding yaw-command centrifugal feedforward compensation to fully decouple agile high-speed turning from torso tilt gating.

---

## Acknowledgements

Built upon [Isaac Lab](https://isaac-sim.github.io/IsaacLab/), `legged_lab`, `rsl_rl`, Unitree G1 29-DOF models, and the [AMASS](https://amass.is.tue.mpg.de/) (ACCAD subset) human motion capture database.
