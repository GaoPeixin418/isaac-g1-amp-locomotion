# Repository Rules — `isaac-g1-amp-locomotion` (`D:\Projects\isaac-g1-amp-locomotion`)

> 本文件遵循通用 `AGENTS.md` 约定，Antigravity 与 Codex 均会自动读取。

## 1. 项目定位
- 仓库：`GaoPeixin418/isaac-g1-amp-locomotion`（Unitree G1 29-DOF **Adaptive Sym-VCAMP** 拟人步态与盲地形抗扰运动控制）
- 平台：NVIDIA Isaac Sim 5.1 / Isaac Lab 2.3（`legged_lab` + `rsl_rl`）+ Zero-Shot 跨引擎 MuJoCo Sim2Sim
- 产出目标：学术小论文（RAL 方向）与汇报材料

## 2. 核心算法不变式（严禁无故破坏）
1. **零手工步态塑形惩罚**：核心消融（3000 iter，4096 并行环境）严禁偷偷引入手工对称性或防跳跃惩罚补丁。
2. **无捷径 82D 特征与 PhysX BFS 关节顺序**：
   - `Sym-VCAMP` 判别器输入不含世界高度 `z` 与实际水平速度 `v_xy`（保留 79D 局部运动学 + 3D 速度指令 `c = (vx, vy, ωz)`）。
   - 联合 $\mathbb{Z}_2$ 镜像算子 $\widetilde{\mathcal{M}}(x, c) = (\mathcal{M}_x x, \mathcal{M}_c c)$ 必须严格遵循 Isaac Lab PhysX BFS 关节索引，6 对双侧腿部关节为 `(0,1), (3,4), (6,7), (9,10), (13,14), (17,18)`。
3. **纯盲 IMU 死区自适应门控**：
   - `Adaptive Gate λ_t ∈ [0.50, 0.78]` 仅依赖本体 IMU 状态（角速度与去偏航躯干倾角）与局部最低支撑脚相对高度；正常平地保持 `0.50` 休眠，遇扰动/冰面/路沿时快速升至 `0.78`。

## 3. 关键目录与关联路径
- 仓内目录：
  - `scripts/`：补丁、自动化训练流水线及 MuJoCo Zero-Shot 评测脚本
  - `docs/data/`：审计后的 CSV 汇总（**论文与表格数据的唯一权威来源**）
  - `docs/figures/`、`docs/`：出版级配图、论文与汇报 PPT
  - `paper_ral/`、`sim2sim/`、`backup/`：RAL 稿件、跨引擎验证与备份产物
- 关联路径（按需查阅，未经要求勿擅自移动）：
  - 参考动作库：`D:\Projects\lafan1_ref`
  - 桌面论文目录：`D:\桌面\G1步态小论文`

## 4. 敏感信息红线
- 仓库根目录存在 `.secrets/` 目录。**严禁**将其中的任何 SSH 凭证、私钥、密码或 Token 提交至 Git、打印到终端输出或写入任何文档、日志或代码注释中。

## 5. 常用本地评测与云端协作规范
```bash
# 本地 CPU Zero-Shot Isaac Lab -> MuJoCo 基准评测
python scripts/eval_mujoco_sim2sim.py

# 本地 CPU 推力强度、8 方向极坐标、频率及全身自然度扫描评测
python scripts/eval_mujoco_push_curves.py
```
- **训练与算力规范（云端 GPU / 本地）**：无论使用何种型号的租用云端 GPU 服务器还是本地 GPU/CPU，启动长时训练前先评估显存与耗时，并明确实验组别与行为定义（例如明确区分“360° 转向”与“侧向横移”），避免返工浪费算力；若使用远程租用服务器，关机或释放前务必确保最新 checkpoint、评测 CSV、日志与代码改动已同步回本地 `D:\` 或 GitHub。
- **数据溯源**：论文、表格、图注和 PPT 中所有实验数值与统计显著性 $p$ 值必须溯源 `docs/data/` 审计 CSV，缺失数据标记 `[待作者确认]`，严禁编造。
- **双 Agent 协作**：Antigravity 与 Codex 修改代码前先运行 `git status` 和 `git pull`；大改动优先开独立分支；未经用户明确指令，不得执行 `git push` 或修改远程分支历史。
