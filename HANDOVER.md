# HANDOVER — `isaac-g1-amp-locomotion` 里程碑交接文档

> **更新时间**：2026-12-31 18:10（`v15` 全量 3 种子里程碑收官）

## 1. 当前核心状态
- **Pipeline 64（平地 2×2 消融 3 种子补全）全部 8/8 完工**：全部 8 组主实验（4 组平地 2×2 + 4 组盲地形/门控，共 **24 次主训练 + 1 组过敏感诊断 = 25 模型**）已 100% 满齐 3 独立随机种子（`s42/s43/s44`）。
- **云端 RTX 4090 已可安全关机/释放**：Step 8（`Sym-AMP / sym82d, s44`）权重、3 个评测 `.npz` 及 `/data/logs` + `/data/setup`（268 个文件）已全部备份至 `D:\Projects\isaac-g1-amp-locomotion\backup\`（快照目录：`backup/server/20261231_175609`）。
- **论文最新版本**：**`v15`**（仓库与桌面编号已重新对齐）：
  - 英文 IEEE RA-L LaTeX：`paper_ral/main.tex`、`paper_ral/cover_letter.txt`、`paper_ral/figures/fig4_adaptive_terrain_ablation.pdf`
  - Overleaf 压缩包：`docs/Adaptive_SymVCAMP_RAL_Overleaf.zip`（同步副本：`D:\桌面\G1步态小论文\Adaptive_SymVCAMP_RAL_Overleaf_v15.zip`）
  - 中文 Markdown 源稿：`docs/论文正文_Adaptive_SymVCAMP.md`
  - 中文原生 OMML Word 稿：`docs/论文正文_Adaptive_SymVCAMP_v15.docx`（同步副本：`D:\桌面\G1步态小论文\论文正文_Adaptive_SymVCAMP_v15.docx`；历史 `V13.docx` 与桌面 `v14.docx` 原稿完整保留未覆盖）

## 2. 唯一权威数据文件（零编造溯源）
- **Isaac Lab 主审计（25/25 模型，零缺失）**：`docs/data/ral_master_metrics.csv`（生成脚本：`scripts/audit_ral_master_metrics.py`）
- **MuJoCo Zero-Shot Sim2Sim（24/24 主模型）**：`docs/data/mujoco_sim2sim_summary.csv`（生成脚本：`scripts/eval_mujoco_sim2sim.py`）
- **统计口径**：总体标准差 `ddof=0`，双侧 Welch $t$ 检验。

## 3. 核心 3 种子结果速览（`v15`）
- **平地 2×2（Isaac Lab）**：`Sym-VCAMP` 取得最低 `MMD²`（`0.0289±0.0041`，vs `Sym-AMP` `p=0.046`、vs `VC-AMP` `p=0.013`、vs `AMP-Base` 均值降 `41.6%` [`p=0.35`]）、显著低于无对称组的 `LegAI`（`5.49±0.52%`，vs `AMP-Base` `p=0.00079`、vs `VC-AMP` `p=0.0030`）、最低 `WorkAI`（`7.52±0.93%`）、最小 34 s 转向偏差（`1.8±1.3%`）与最小 `|Fig-8|`（`2.8±2.1°`）。
- **平地 2×2（MuJoCo Zero-Shot）**：`Sym-VCAMP` 显著降低 `LegAI`（`3.19±1.31%` vs `AMP-Base` `16.73±1.13%`, `p=0.00043`），冰面 3 种子全过（`100.0%`），转向偏差最低（`2.3±3.0%`）。
- **盲地形/门控（Isaac Lab & MuJoCo，与 `v14` 一致）**：`Adaptive Sym-VCAMP v2` 在 6 场景盲地形保持 `81.9±2.0%` 存活率，并在平地自然度上与全部 9 个静态 $\lambda$ 样本零重叠（Isaac `KS_leg12=0.228±0.012`, `p=0.0010`；`MMD²=0.0689±0.0016`, `p=4.0e-5`；MuJoCo `KS_leg12=0.297±0.012`, `p=0.00093`）。

## 4. 下一步高优先级待办（冲刺更高档位）
1. **零 GPU 增强**：补充与 `Adaptive v2` 在线均值 $\bar{\lambda}$ 的机制可视化曲线（若日志含门控时序统计）、更新 `fig1/fig2/fig6` 中剩余单种子标注以全面对齐 3 种子叙事，并在 Overleaf 编译检查双栏排版页数（RA-L 8 页硬限）。
2. **补实验冲刺 RA-L / ICRA / IROS**：
   - 增加等均值静态权重对照（time-averaged $\bar{\lambda}$ static baseline）；
   - 在式 (7) 中加入由 $\omega_z^{\text{cmd}}$ 预测的离心倾角前馈补偿，修复持续高速转向衰减；
   - 若具备硬件条件，补 Unitree G1 真机 Sim2Real 部署视频与实测数据（决定能否冲刺 T-RO / RSS / CoRL）。
