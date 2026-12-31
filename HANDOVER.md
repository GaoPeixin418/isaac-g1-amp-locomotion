# HANDOVER — `isaac-g1-amp-locomotion` 里程碑交接文档

> **更新时间**：2026-12-31 18:36（`v16` 门控机制直探 + Sim2Real 鸿沟压力测试收官）

## 1. 当前核心状态
- **全部云端 GPU 工作已完工并可随时关机停费**：
  - Pipeline 64（8/8 平地 2×2 3 种子）+ 50 Hz 门控直探（`gate_probe_train_dist.npz`、`gate_probe_controlled.npz`）均已完整拉回本地 `D:\Projects\isaac-g1-amp-locomotion\backup\`。
- **论文最新版本**：**`v16`**（已保留 `V13.docx`、`v14.docx`、`v15.docx` 原稿不覆盖）：
  - 英文 IEEE RA-L LaTeX：`paper_ral/main.tex`、`paper_ral/cover_letter.txt`、`paper_ral/figures/fig7_gate_dynamics.pdf`、`paper_ral/figures/fig8_mujoco_sim2real_gap.pdf`
  - Overleaf 压缩包：`docs/Adaptive_SymVCAMP_RAL_Overleaf.zip`（桌面副本：`D:\桌面\G1步态小论文\Adaptive_SymVCAMP_RAL_Overleaf_v16.zip`）
  - 中文 Markdown / Word（原生 OMML）：`docs/论文正文_Adaptive_SymVCAMP.md`、`docs/论文正文_Adaptive_SymVCAMP_v16.docx`（桌面副本：`D:\桌面\G1步态小论文\论文正文_Adaptive_SymVCAMP_v16.docx`）
  - **组会汇报 PPT（16 页精简图文版 `v16`）**：`docs/G1人形机器人行走项目汇报_Adaptive_SymVCAMP_v16.pptx`（桌面副本：`D:\桌面\G1步态小论文\G1人形机器人行走项目汇报_Adaptive_SymVCAMP_v16.pptx`；原版 `.pptx` 保留未覆盖）
  - **精选演示 Demo 合集（9 条编号视频 + 清单）**：`demo_showcase/`（清单：`demo_showcase/README_演示清单.md`）

## 2. 本轮 `v16` 关键新增权威数据
- **`docs/data/gate_dynamics_summary.csv`（28 行）**：
  - 真实混合地形训练分布经验均值：`Adaptive v2` **$\bar{\lambda} = 0.5016 \pm 0.0003$**（`91.6%±1.0%` 休眠，与已测 `Fixed-λ=0.50` 仅差 `0.0016`）；过敏感 `v1` 为 `0.5665±0.0780`（仅 `1.2%` 休眠）。
  - 转向死区诊断：`v2` 在平地直行 `100.0%` 休眠、在 360° 持续转向（`wz=0.5 rad/s`）**`99.9%` 休眠**（直接证伪“转向衰减源于死区误触发”旧猜想）。
- **`docs/data/mujoco_sim2real_gap_stress.csv`（156 行，12 盲地形模型）**：
  - `Adaptive v2` 在 `0–30 ms` 动作延迟、`0×–3×` IMU/编码器噪声、`100%–80%` 力矩衰减下均保持 **100.0% 零摔倒**；
  - 极端 `40 ms` 延迟下生存 `86.7%±18.9%` 且速度 MAE 四组最低（`0.516±0.067` m/s vs `0.65` 的 `0.703` m/s）；`3×` 噪声下 `100.0%` 且 MAE `0.151±0.008` m/s。

## 3. 剩余冲刺更高档位（RA-L / ICRA / T-RO）待办
1. 在 Overleaf 实际编译 `Adaptive_SymVCAMP_RAL_Overleaf_v16.zip` 并核查 IEEE RA-L 8 页硬限（当前新增 `fig7`/`fig8` 两张通栏图，可能需微调图高/排版）。
2. 在混合地形训练阶段强化高角速度转向课程采样以提升 `Adaptive v2` 连续转向角速度。
3. 若有 Unitree G1 实体机条件，补录 60 秒真机验证视频与实测曲线（决定能否稳冲 RA-L / ICRA / T-RO）。
