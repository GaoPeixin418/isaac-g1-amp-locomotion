# 自适应对称等变速度条件对抗运动先验：面向自然步态与复杂盲地形抗扰的人形机器人运动控制

**Adaptive Sym-VCAMP: Symmetry-Equivariant Velocity-Conditioned Adversarial Motion Priors with Perturbation-Aware Style Relaxation for Robust Humanoid Locomotion**

---

## 摘要

对抗运动先验（Adversarial Motion Priors, AMP）无需显式相位变量且便于响应速度指令，已被广泛用于人形机器人步态控制。然而，在有限规模、左右非均衡真人动捕数据及非平整盲地形强扰动下，现有 AMP 存在三类瓶颈：（1）无对称约束判别器放大数据偏斜，即使策略侧施加镜像损失仍诱发步态不对称；（2）无条件判别器混叠多速度模态，直接引入速度条件又会因转向样本稀疏引发单侧坍缩，且机身线速度易造成指令–速度捷径泄漏；（3）混合地形强推训练中，固定权重在平地自然度与受扰恢复间存在明显权衡。

为此，本文提出自适应对称等变速度条件对抗运动先验（Adaptive Sym-VCAMP）：其一，构建剔除机身水平线速度的 82 维速度条件判别器，在状态–指令联合空间施加对合 $\mathbb{Z}_2$ 镜像增强与标量奖励群平均，在不引入手工步态奖励惩罚项下消除判别器镜像偏置；其二，结合支撑足局部高度不变性，设计训练期纯本体惯性驱动的死区校准扰动门控，在平地维持高风格权重、受扰时临时提高任务权重（部署阶段仅运行纯本体端到端策略）。

在 29 自由度 Unitree G1（157.2 s AMASS/ACCAD 重定向动捕）上，完整 3 种子 2×2 平地消融（12 次独立训练）表明 `Sym-VCAMP` 取得最低 1.0 m/s 下肢分布距离 $\mathrm{MMD}^2 = 0.0289 \pm 0.0041$（较 `Sym-AMP` 降 30.2%，Welch $p=0.046$；较 `VC-AMP` 降 36.9%，$p=0.013$；较 `AMP-Base` 均值降 41.6%，$p=0.35$），显著压低双腿不对称度（`LegAI` $= 5.49\% \pm 0.52\%$，vs. `AMP-Base` $p=0.00079$，vs. `VC-AMP` $p=0.0030$），并将 34 s 双向 360° 转向偏差与 8 字残差压至 $1.8\% \pm 1.3\%$ 和 $2.8^\circ \pm 2.1^\circ$。在覆盖全部 8 组主方法×3 独立种子（24 次主训练 + 1 组诊断）的 6 场景盲地形基准（144 并行环境）中，`Adaptive Sym-VCAMP` 维持 $81.9\% \pm 2.0\%$ 存活率（较 $\lambda=0.50$ 增 $+11.1$ pp，逐组 Welch $p=0.0045$；与 $\lambda=0.65$ 均值持平且标准差由 5.6% 降至 2.0%），同时将平地自然度保持在 `KS_leg12` $= 0.228 \pm 0.012$、$\mathrm{MMD}^2 = 0.0689 \pm 0.0016$，优于所测三档离散静态权重（$\lambda \in \{0.50, 0.65, 0.78\}$，汇总 $p=0.0010$ / $4.0\times 10^{-5}$）。在 Isaac Lab → MuJoCo 全 24 主模型 20 s 零样本迁移中，本文方法保持 100.0%（$\pm 1.2\text{ m/s}$ 侧推与 $\mu=0.15$ 冰面）及 $83.3\% \pm 4.7\%$（$\pm 1.8\text{ m/s}$）存活率，并在盲地形对照组中取得最低平地速度误差（$0.073 \pm 0.003\text{ m/s}$）与最优下肢自然度（`KS_leg12` $= 0.297 \pm 0.012$，汇总 $p=0.00093$）。进一步的 50 Hz 门控直探表明，`Adaptive v2` 在真实混合地形训练分布下的经验时间平均权重仅为 $\bar{\lambda} = 0.5016 \pm 0.0003$（$91.6\%\pm 1.0\%$ 帧保持休眠，360° 稳态转向休眠率 99.9%），与已测 `Fixed-λ=0.50` 几乎等均值却取得 $+11.1$ pp 存活率与 $-28.5\%$ `KS_leg12` 改善；在 MuJoCo 物理鸿沟压力测试中，其在 30 ms 延迟、3× 传感器噪声与 80% 力矩衰减下均保持 100.0% 存活与更优速度跟踪精度。

**关键词**：人形机器人；对抗运动先验；速度条件判别器；镜像等变性；自适应风格门控；盲地形抗扰

---

## 1 引言

兼具人类自然步态与复杂环境抗扰能力的双足运动控制，是人形机器人走向非结构化场景的核心前提 [1, 2]。无模型深度强化学习（RL）已在双足速度跟踪与盲地形通行中取得显著进展 [3, 4]，但仅靠任务奖励与人工惩罚往往收敛至屈膝僵硬或高频抖动的非自然步态。以 DeepMimic [5] 为代表的逐帧参考跟踪方法虽能复现单段动捕，但强依赖显式相位变量，难以灵活响应连续速度与转向指令。

对抗运动先验（AMP）[6] 通过生成对抗判别器将参考动捕分布转化为风格奖励，并与任务奖励线性融合，摆脱了相位约束，已广泛用于人形走跑与技能切换 [7–9]。然而，在有限规模动捕（数分钟级）与复杂盲地形强扰动并存的高自由度人形控制中，现有 AMP 暴露出三类机理矛盾：

1. **判别器镜像偏见与手工对称惩罚的零点陷阱**：主流框架常参照 [10, 11] 仅在策略网络侧施加镜像损失，却保留无对称约束的判别器。若把同一批动作姿态及其精确左右镜像分别输入策略网络与判别器，会发现显著失配：策略自身输出的左右动作已接近对称（相对误差仅 5.97%），但无对称约束的判别器对镜像样本给出的风格奖励平均低 14.5%，即判别器存在系统性方向打分偏置，在闭环训练中持续诱导不对称步态；而事后叠加双腿做功差惩罚 $|W_L - W_R|$ 易导致策略退化为原地静止站立。
2. **分布混叠与小样本条件化方向饥饿**：无条件判别器 $D(x)$ 混叠多速度与转向模态，限制步态保真度；但直接引入速度条件 $D(x,c)$ 时，有限动捕按指令切分后易因左右转向失衡触发单侧转向坍缩，且若状态中保留机身实际水平线速度，判别器可通过比对指令与实际速度走捷径，放弃对关节形态的约束。
3. **盲地形强扰动下的风格–生存冲突**：在混合地形与三维强推域随机化中，固定权重 $\lambda$ 难以兼顾两类工况——中低 $\lambda$ 压制保护性大跨步恢复，而提高静态 $\lambda$ 虽能提升存活率，却迫使策略在平地同样维持僵硬防御姿态，导致平地自然度显著恶化。

针对上述问题，本文提出 Adaptive Sym-VCAMP，主要贡献如下：
1. **定量诊断与评测协议**：建立涵盖判别器镜像偏见检验、PhysX 广度优先（BFS）审计双侧对称度、12 腿/29 全身自然度（KS 与无偏 $\mathrm{MMD}^2$）、360° 转向、6 场景盲地形及 MuJoCo 零样本 Sim2Sim 的评测体系，定量揭示上述三类失效机理。
2. **防捷径联合镜像不变速度条件判别器（Sym-VCAMP）**：剔除机身水平线速度阻断捷径泄漏，并在状态–指令联合空间施加对合 $\mathbb{Z}_2$ 镜像增强与标量奖励群平均，不引入手工步态奖励惩罚项即可消除判别器偏置（$-14.5\%\to 0\%$）并在 3 种子下实现 $1.8\%\pm 1.3\%$ 的 34 s 双向转向对称性。
3. **训练期本体扰动感知风格门控（Adaptive Sym-VCAMP）**：结合支撑足局部高度不变性，设计训练期纯本体惯性驱动的死区校准门控 $\lambda_t$；经三档离散静态 $\lambda$ 扫描与 3 种子验证，在维持相近盲地形存活率下显著改善平地与跨引擎自然度，并分析了门控与持续高速转向的耦合边界。

![Unitree G1 仿真步态与连续转向可视化序列](figures/fig0_visual_showcase.png)

*图 1　29 自由度 Unitree G1 在 Isaac Sim 5.1 中的定性步态、连续转向与盲地形强推恢复序列：(a) 平地基线 `Sym-VCAMP` 的自然直立步态与 360°/8 字平滑闭合转向；(b) 经盲地形与强推训练后的 `Adaptive Sym-VCAMP` 回归平地后完整保留自然步态；(c) `Adaptive Sym-VCAMP` 在 4 cm 离散路缘上连续抵御四次 $\pm 1.30\text{ m/s}$ 侧推冲击并迅速恢复直立行走。*

---

## 2 相关工作

### 2.1 对抗运动先验与人形全身模仿
物理角色与人形模仿已从逐帧相位跟踪（DeepMimic [5]）演进至分布级风格匹配与全身遥操作。近期全尺寸人形全身控制（H2O [17]、OmniH2O [12]、ExBody/ExBody2 [18, 19]、HumanPlus [20]、MaskedMimic [21]、ASAP [22]）通常依赖多小时动捕库、显式轨迹跟踪或离线动力学对齐。AMP [6] 通过判别器将动捕转化为无相位风格奖励，后续扩展至技能隐空间（ASE [7]、CALM [8]）与实体机器人控制 [9, 14]。本文聚焦有限动捕（约 2.6 min）下连续三维速度指令 $(v_x, v_y, \omega_z)$ 条件化引发的方向样本饥饿与速度捷径泄漏。

### 2.2 腿足强化学习中的双侧对称性
利用矢状面 $\mathbb{Z}_2$ 对称性可提升样本效率与步态均衡性 [10, 11, 23]。然而在含可学习判别器的 AMP 中，现有实现大多仅在策略侧施加镜像损失，忽略了判别器从非均衡数据习得的奖励偏置。本文证明必须在判别器状态–指令联合空间施加镜像不变约束以兼顾步态对称与双向转向。

### 2.3 复杂盲地形抗扰与风格–鲁棒性权衡
人形盲地形通行与跨引擎迁移进展显著 [3, 4, 24–26]。融合动捕先验与强扰动时，现有方法多采用固定风格权重或分阶段恢复控制器 [13, 14]。本文通过三档离散静态权重扫描（$\lambda \in \{0.50, 0.65, 0.78\}$）揭示固定权重的权衡局限，提出训练期本体惯性死区门控以改善统一端到端策略的自然度–鲁棒性权衡。

---

## 3 问题建模与方法

### 3.1 速度条件化人形 AMP 强化学习框架
将 29 自由度人形机器人盲地形运动控制建模为部分可观测马尔可夫决策过程 $\mathcal{M} = (\mathcal{S}, \mathcal{O}, \mathcal{A}, P, r, \gamma)$。在 50 Hz 控制步 $t$，策略 $\pi_\theta(a_t \mid o_t, c_t)$ 仅接收纯本体观测历史 $o_t \in \mathbb{R}^{495}$，由连续 5 帧、每帧 99 维向量堆叠构成：机身局部角速度 $\omega_{\text{base}} \in \mathbb{R}^3$、去偏航局部姿态 6 维切向–法向向量（`root_local_rot_tan_norm`，旋转矩阵第 1、3 列拼接）、三维速度指令 $c_t = [v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}]^\top \in \mathbb{R}^3$、29 维关节位置 $q_t$、29 维关节角速度 $\dot{q}_t$ 及 29 维上一帧动作 $a_{t-1}$（$3+6+3+29+29+29 = 99$，$5 \times 99 = 495$，**无地形高度图或视觉输入**）。策略输出目标关节位置增量 $a_t \in \mathbb{R}^{29}$，经 200 Hz 底层 PD 控制器转化为力矩。

策略采用近端策略优化（PPO）结合 AMP 训练，每步复合奖励为任务奖励与风格奖励的线性融合：
$$r_t = \lambda_t\, r_t^{\text{task}} + (1 - \lambda_t)\, r_t^{\text{style}}. \tag{1}$$
其中 $r_t^{\text{task}}$ 仅包含水平线速度与偏航角速度指数跟踪项及基本姿态、力矩平滑正则项，**全程不引入手工双腿对称（如双腿做功差）或防跳步态奖励惩罚项**（PPO 梯度更新中沿用基于形态对称性的标准策略镜像一致损失 $\mathcal{L}_{\text{sym}}$，属于策略网络等变正则化，而非针对步态指标的手工奖励塑形）。沿用标准 AMP [6]，判别器 $D_\phi$ 采用最小二乘 GAN（LSGAN）目标替代原始交叉熵损失，并结合专家侧 R1 梯度惩罚，以缓解梯度消失并稳定对抗风格奖励的训练：
$$\mathcal{L}_D(\phi) = \mathbb{E}_{(x,c)\sim p_{\mathcal{D}}}\!\left[(D_\phi(x,c) - 1)^2\right] + \mathbb{E}_{(x,c)\sim p_{\pi}}\!\left[(D_\phi(x,c) + 1)^2\right] + w_{\text{gp}}\,\mathbb{E}_{(x,c)\sim p_{\mathcal{D}}}\!\left[\|\nabla_{(x,c)} D_\phi(x,c)\|_2^2\right]. \tag{2}$$
对应的单步非负风格奖励为：
$$r^{\text{style}}(x,c) = \max\!\Big(0,\; 1 - 0.25\big(D_\phi(x,c) - 1\big)^2\Big). \tag{3}$$

### 3.2 Sym-VCAMP：防捷径联合镜像等变速度条件判别器

#### 3.2.1 速度条件化与机身速度捷径阻断
为消除无条件判别器的多模态混叠，本文将三维速度条件 $c_t = (v_x, v_y, \omega_z)$ 拼接至判别器输入首部：策略分支取期望指令 $c_t^{\text{cmd}}$，专家分支取参考根轨迹在机身局部系下的瞬时速度 $c_t^{\text{ref}}$。

若状态 $x_t$ 同时保留机身实际水平线速度 $v_{xy}^{\text{act}}$，由于专家样本恒满足 $c_{xy}^{\text{ref}} = v_{xy}^{\text{ref}}$ 而策略早期存在跟踪误差，判别器可仅凭 $\|c_{xy} - v_{xy}^{\text{act}}\|$ 轻松区分真伪并丧失对下肢形态的约束。为此，本文剔除 $v_{xy}^{\text{act}}$，定义 79 维无捷径形态状态：
$$x_t = \big[\omega_{\text{base},t}\,(3),\; q_t\,(29),\; \dot{q}_t\,(29),\; p_{\text{key},t}\,(18)\big] \in \mathbb{R}^{79}, \tag{4}$$
其中 $p_{\text{key},t}$ 为 6 个关键末端体（双足踝、双手腕、双肩）在机身系下的三维相对位置。拼接 $c_t \in \mathbb{R}^3$ 后构成 82 维单帧特征，判别器接收 4 帧连续窗口以捕获步态动力学演化。

#### 3.2.2 状态–指令联合 $\mathbb{Z}_2$ 镜像不变奖励约束
针对 Unitree G1 矢状面对称构型，定义状态反射算子 $\mathcal{M}: \mathbb{R}^{79} \to \mathbb{R}^{79}$，对 13 对左右同名关节与 3 对左右关键体执行通道互换，并对横滚、偏航分量及关键体 $y$ 坐标取反；同步定义速度指令反射算子：
$$\mathcal{M}_c(v_x, v_y, \omega_z) = (v_x, -v_y, -\omega_z). \tag{5}$$
二者构成状态–指令联合空间的对合群作用 $\widetilde{\mathcal{M}}(x, c) = (\mathcal{M}x, \mathcal{M}_c c)$，满足 $\widetilde{\mathcal{M}}^2 = \mathrm{id}$。在数学性质上，策略网络输出 29 维动作向量，其对称目标为镜像**等变性（equivariance）** $\pi_\theta(\mathcal{M}_o o, \mathcal{M}_c c) = \mathcal{M}_a \pi_\theta(o, c)$；而判别器输出标量风格奖励，其对称目标为联合镜像**不变性（invariance）**。

Sym-VCAMP 在判别器更新与风格奖励计算两阶段施加精确约束：
- **判别器更新阶段（联合群增强）**：每小批量更新中，对策略与专家窗口同步拼接 $\widetilde{\mathcal{M}}$ 作用后的镜像副本（批大小翻倍），使归一化统计量、LSGAN 损失与 R1 梯度惩罚均在严格左右均衡的联合分布上估计，缓解小样本方向饥饿。
- **风格奖励计算阶段（精确群平均奖励）**：训练闭环中的标量风格奖励取原始与联合镜像得分的算术平均：
  $$r^{\text{Sym-VCAMP}}_{\text{style}}(x, c) = \frac{1}{2}\Big(r^{\text{style}}(x, c) + r^{\text{style}}\big(\mathcal{M}x,\, \mathcal{M}_c c\big)\Big). \tag{6}$$

**命题 1（严格标量风格奖励不变性）**：由 $\widetilde{\mathcal{M}}^2 = \mathrm{id}$，式 (6) 恒满足 $r^{\text{Sym-VCAMP}}_{\text{style}}(\mathcal{M}x, \mathcal{M}_c c) = r^{\text{Sym-VCAMP}}_{\text{style}}(x,c)$，不依赖判别器参数 $\phi$ 的收敛程度，在训练全程精确消除判别器侧镜像奖励偏置。

### 3.3 Adaptive Sym-VCAMP：盲地形高度不变性与扰动感知自适应风格门控

#### 3.3.1 局部支撑面高度不变性改造
平地 AMP 中的机身高度偏置、足端净空及低高度终止条件通常以世界系 $z=0$ 为零点，在坡道或路缘上会引发虚假惩罚与误终止。本文以实时最低足端高度 $z_{\text{ground},t} = \min(z_{\text{left\_foot},t}, z_{\text{right\_foot},t}) - 0.03\text{ m}$ 作为局部支撑面零点度量机身相对高度与足端净空，移除非平整地形上的绝对高度终止条件，并在参考状态初始化（RSI）时清零水平偏移，确保机器人在地形网格中心平台安全生成。

#### 3.3.2 校准型本体扰动感知自适应风格门控
为解耦平地自然度与受扰应急恢复，在每步 $t$ 仅利用最新帧本体观测中的机身横滚/俯仰角速度 $\omega_{xy,t}$ 与去偏航局部姿态法向量水平投影 $n_{xy,t}$（$\|n_{xy,t}\|_2 = \sin\theta_t$ 表征倾角），定义带死区的加性合页瞬时失稳强度 $p_t \in [0, 1]$：
$$p_t = \mathrm{clip}\!\left(\frac{\|\omega_{xy,t}\|_2 - \omega_{\text{th}}}{\Delta_\omega} + \frac{\|n_{xy,t}\|_2 - g_{\text{th}}}{\Delta_g},\; 0,\; 1\right). \tag{7}$$
为在冲击后维持充足的应急恢复时间窗，对 $p_t$ 施加一阶指数衰减记忆（回合重置时清零）：
$$m_t = \max\big(p_t,\; \gamma_m\, m_{t-1}\big), \tag{8}$$
并在线调制式 (1) 中的任务–风格融合权重：
$$\lambda_t = \lambda_{\text{base}} + (\lambda_{\max} - \lambda_{\text{base}})\, m_t. \tag{9}$$

其中基准权重 $\lambda_{\text{base}} = 0.50$，校准参数设为 $\omega_{\text{th}} = 1.25\text{ rad/s}$、$\Delta_\omega = 1.50\text{ rad/s}$、$g_{\text{th}} = 0.26$（约 $15^\circ$ 倾角）、$\Delta_g = 0.24$、$\gamma_m = 0.80$ 与 $\lambda_{\max} = 0.78$。若死区过窄，平地足地接触冲击会触发误激活并削弱风格约束；经此校准，训练期平地稳态行走保持 $p_t = 0$（$\lambda_t = 0.50$），遇路缘绊脚、冰面滑移或强推时 $\lambda_t$ 升至 0.78 鼓励保护性跨步恢复，稳态后指数回落。需要强调，判别器与门控仅作用于**训练期复合奖励合成**；**部署阶段仅运行纯本体策略网络 $\pi_\theta(a_t \mid o_t, c_t)$**，无需在线判别器或独立调权模块。训练流程见算法 1。

```text
算法 1：Adaptive Sym-VCAMP 训练流程
输入：重定向真人动捕库 D_ref，混合地形生成器 T，基准权重 λ_base=0.50，门控上限 λ_max=0.78
初始化：策略 π_θ，价值网络 V_ψ，速度条件判别器 D_φ，每环境扰动记忆 m_0 ← 0
1: for 迭代 k = 1, ..., K do
2:   在 4096 个并行混合地形环境中采集 rollout 轨迹：
3:     a_t ~ π_θ(· | o_t, c_t)，执行 200 Hz PD 控制并施加随机三维外力冲击
4:     提取 79D 无捷径状态 x_t（式 4），由式 (6) 计算精确镜像不变风格奖励 r_t^{Sym-VCAMP}
5:     由本体 IMU (ω_{xy,t}, n_{xy,t}) 按式 (7)–(9) 计算训练期门控权重 λ_t
6:     合成总奖励 r_t ← λ_t r_t^{task} + (1 - λ_t) r_t^{Sym-VCAMP}
7:   构造联合镜像增强小批量 {(x, c), (M x, M_c c)}，按式 (2) 更新 φ（含 R1 梯度惩罚）
8:   采用 GAE 与 PPO 裁剪目标（含策略镜像一致损失 L_sym）更新 π_θ 与 V_ψ
9: end for
输出：部署期无需判别器与外部调权模块的纯本体端到端策略 π_θ
```

---

## 4 实验设置

### 4.1 仿真平台、构型与 AMASS/ACCAD 重定向动捕数据集
训练与主评测在 Isaac Sim 5.1.0 与 Isaac Lab 2.3.2 [15] 上开展，对象为 29 自由度 Unitree G1，并行规模 4096 环境，完整训练 3000 迭代（约 2.95 亿仿真步）。参考动作源自公开真人光学动捕大库 AMASS 的 ACCAD 走跑子集 [16]，经 `legged_lab`/GMR 官方 G1 29-DOF 运动学重定向管线（按 G1 1.3 m 身高缩放根部平移，并在关节物理限位内以 30 fps 逐帧对齐双足踝、双手腕与双肩共 6 个关键末端体）转换得到。如图 2 所示，所得数据集共 30 段片段（4703 帧，157.16 s），平面速率覆盖 $0.17\text{–}2.91\text{ m/s}$，其中前进/转弯占 71.6%、后退占 19.7%、慢速侧移仅占 8.7%（$0.17\text{–}0.24\text{ m/s}$）；这种方向与速度分布不均衡直接构成了后文 `VC-AMP` 单侧转向坍缩的物理根源。

![AMASS/ACCAD 重定向 G1 动捕数据集 3D 骨架与统计分布](figures/fig_lafan1_dataset.png)

*图 2　`legged_lab`/GMR 重定向 AMASS（ACCAD 子集）Unitree G1 动捕数据集典型 3D 运动学骨架姿态与经验统计（30 段片段，4703 帧，157.2 s）：上方为 5 段典型片段的纯运动学 3D 骨架回放（蓝色为左侧肢体、暗红为右侧肢体、半透明残影为 $t-0.2\text{ s}$ 前序帧）；下方为 (a) 平面根速度分布及 1.0±0.35 m/s 自然度匹配带（2051 帧）与 (b) 运动模态占比。*

复杂地形阶段（自 1800 迭代平地检查点微调至 3000 迭代）采用 40% 平地、22% 随机碎石、23% 金字塔坡道与 15% 离散路缘的混合分布，配合摩擦系数 $\mu \in [0.20, 1.20]$ 随机化及每 4–7 s 最高 $\pm 1.15\text{ m/s}$ 的三维速度冲量推力，同时将偏航角速度跟踪奖励权重提至 1.8 以保护转向响应。

### 4.2 精简三支柱定量评测与统计协议
所有下肢指标均严格依据经审计的 PhysX BFS 真实双腿关节索引 $(l,r) \in \{(0,1)\text{ 髋俯仰},(3,4)\text{ 髋横滚},(6,7)\text{ 髋偏航},(9,10)\text{ 膝},(13,14)\text{ 踝俯仰},(17,18)\text{ 踝横滚}\}$ 计算（速度扫描丢弃前 30% 暂态），按三大核心维度组织：
1. **双侧对称性**：在 4613 个 4 帧参考窗口及其精确镜像上检验离线判别器偏见；在 11 档速度扫描（$0.50\text{–}3.00\text{ m/s}$，1500 步）上统计双腿扭矩均方根不对称度 `LegAI`：
   $$\mathrm{AI} = \frac{1}{6}\sum_{(l,r)} \frac{|M_l - M_r|}{\frac{1}{2}(M_l + M_r) + \epsilon} \times 100\%, \tag{10}$$
   并在 Isaac Lab 中评测总长 36 s（剔除前 2 s 起步暂态后统计 **34 s** 稳态，指令 $v_x=1.0\text{ m/s}, \omega_z=\pm 0.5\text{ rad/s}$）的顺/逆时针 360° 连续转向对称偏差与闭合 8 字（$\omega_z=\pm 0.8\text{ rad/s}$ 对称切换）净偏航残差。
2. **人类自然度与能耗效率**：将 $1.0\text{ m/s}$ 稳态步行与 AMASS/ACCAD 速度匹配帧（$[0.65, 1.35]\text{ m/s}$，2051 帧）比对，主报下肢 12 关节 `KS_leg12`、全身 29 关节 `KS_all29` 及无偏 RBF $\mathrm{MMD}^2$（单口径子采样 $n \le 600$）；并辅以 11 档速度扫描平均无量纲机械运输能耗 $\mathrm{CoT} = \frac{\sum|\tau_i\dot{q}_i|}{mg\bar{v}}$（取 G1 名义整机质量 $m=33.0\text{ kg}$）评估能量效率。
3. **盲地形抗扰、跨引擎泛化与统计口径**：在 6 场景确定性盲地形基准（每场景 24 并行环境、共 144 并行环境，20.0 s）评测存活率，含 `Flat-Push`（每 2.0 s 水平 $\pm 1.4\text{ m/s}$、垂向 $\pm 0.7\text{ m/s}$）、`Run-Push`（2.0 m/s 奔跑叠加 $\pm 1.5\text{ m/s}$）、`Ice-Turn`（$\mu=0.18$ 冰面转向叠加 $\pm 0.8\text{ m/s}$）、`Rough`（$\pm 4.5\text{ cm}$）、`Slope`（$11.3^\circ$）与 `Curbs`（$\pm 3.8\text{ cm}$），并开展零样本 Isaac Lab → MuJoCo Sim2Sim 验证。文中多随机种子离散度统一报告独立训练随机种子间的**总体标准差（`ddof=0`）**，组间差异检验采用独立样本 Welch 双侧 $t$ 检验（区分独立训练随机种子数 $n=3$ 与并行测试环境数 144）。

### 4.3 对照基线设置
所有核心组均在 3000 迭代下训练，均不引入手工步态奖励惩罚项（保留标准策略镜像一致损失）：
- **平地 2×2 消融组**：`AMP-Base`（无对称、无条件）、`Sym-AMP`（仅镜像等变）、`VC-AMP`（仅速度条件）及 `Sym-VCAMP`（两者联合），**4 组均完整训练 3 个独立随机种子**（`s42, s43, s44`，共 12 次平地主训练）。
- **静态权重地形扫描组**：与本文方法采用完全相同的混合地形、高度不变性与域随机化，关闭门控并分别固定 $\lambda \in \{0.50,\; 0.65,\; 0.78\}$，**每档静态权重均完整训练 3 个独立随机种子**（`s42, s43, s44`，共 9 组静态对照）。
- **门控对比组**：过敏感门控 `Adaptive (Sens.)`（$\omega_{\text{th}}=0.45, g_{\text{th}}=0.14, \lambda_{\max}=0.92$）与本文校准门控 `Adaptive Sym-VCAMP (Ours)`（$\omega_{\text{th}}=1.25, g_{\text{th}}=0.26, \lambda_{\max}=0.78$，3 独立随机种子 `s42, s43, s44`）。

---

## 5 实验结果与分析

### 5.1 判别器镜像偏见诊断与平地 2×2 消融

离线检验（表 1）表明，尽管基线策略侧镜像等变误差已低至 5.97%（单关节均差 0.037 rad），无对称判别器对 4613 个参考窗口镜像仍给出低 **14.5%** 的风格奖励；施加判别器镜像约束后，奖励偏见降至 **−0.2%**（结合式 (6) 群平均后精确归零）。

**表 1　离线判别器镜像偏见检验结果（4613 个参考动捕窗口）**

| 判别器类型 | 原始窗口平均 logit | 镜像窗口平均 logit | logit 差值 | LSGAN 风格奖励偏见 |
| :--- | :---: | :---: | :---: | :---: |
| 无对称判别器（AMP-Base） | +0.5027 | +0.1256 | +0.3771 | −14.5% |
| 镜像等变判别器（Ours） | +0.4552 | +0.4481 | +0.0071 | **−0.2%** |

表 2、图 3 与图 4 给出了完整 3 种子 2×2 平地消融结果（12 次独立训练，`ddof=0`），清晰验证了两项设计的协同作用：
1. **标准无对称基线在全部种子上均显著跛行**：`AMP-Base` 全部 3 个种子均存在高双腿偏斜（`LegAI` $= 11.22\% \pm 0.65\%$、`WorkAI` $= 15.74\% \pm 1.63\%$）、速度跟踪不稳定（$\rho = 0.5661 \pm 0.3068$）、较高能耗（全速均值 $\mathrm{CoT} = 0.785 \pm 0.130$）及剧烈转向波动（360° 偏差 $23.1\% \pm 23.6\%$，`|8 字|` $= 25.9^\circ \pm 31.6^\circ$；`s43` 坍缩至 56.4% 单侧偏差）；$\mathrm{MMD}^2$ 均值 $0.0495 \pm 0.0242$（因 `s42` 单点飙至 0.0835 致跨种子方差极大）。
2. **单模块改进各有瓶颈**：仅加速度条件的 `VC-AMP` 在 1800 迭代早期触发单侧转向坍缩（不对称度 88.7%），3000 迭代 3 种子仍保留明显不对称（`LegAI` $= 8.87\% \pm 0.53\%$、`WorkAI` $= 12.22\% \pm 0.79\%$、360° 偏差 $11.5\% \pm 4.6\%$、$\mathrm{MMD}^2 = 0.0458 \pm 0.0039$）；仅加镜像对称的 `Sym-AMP` 虽取得数值最低的 `LegAI`（$4.91\% \pm 0.46\%$）与 `KS_leg12`（$0.221 \pm 0.008$），但缺少速度条件致 $\mathrm{MMD}^2$ 停留于 $0.0414 \pm 0.0046$、上肢 `KS_upper17` 偏高（$0.334 \pm 0.024$），且零样本盲地形存活率仅 $43.0\% \pm 7.6\%$。
3. **联合设计实现最优的自然度–对称性综合权衡**：`Sym-VCAMP` 较 `AMP-Base` 和 `VC-AMP` 显著降低力矩不对称（`LegAI` $= 5.49\% \pm 0.52\%$，Welch $p=0.00079$ / $0.0030$）与做功不对称（`WorkAI` $= 7.52\% \pm 0.93\%$，$p=0.0071$ / $0.0059$）；在 1.0 m/s $\mathrm{MMD}^2$ 上取得全局最低值 $0.0289 \pm 0.0041$，与两个单模块消融均零区间重叠（较 `Sym-AMP` 降 30.2%，$p=0.046$；较 `VC-AMP` 降 36.9%，$p=0.013$；较 `AMP-Base` 均值降 41.6%，$p=0.35$）；同时取得最低能耗均值（$\mathrm{CoT} = 0.649 \pm 0.018$，较 `AMP-Base` 均值降 17.3%）、最高速度相关（$\rho = 0.9198 \pm 0.0299$）、最小 34 s 360° 偏差（**$1.8\% \pm 1.3\%$**）、最小 8 字残差均值（**$2.8^\circ \pm 2.1^\circ$**）以及极稳零样本地形存活率（$58.1\% \pm 0.3\%$）。在 44 点全向指令探测（`s42`）中，`Sym-VCAMP` 可实现单脚交替后退（跟踪比 0.88–0.93）与原地转向（0.71）；纯侧移受限于 AMASS/ACCAD 侧移参考速率（0.17–0.24 m/s），达 0.46–0.59，体现了对抗先验对数据物理支撑的忠实性。

**表 2　平地 3000 迭代完整 3 种子 2×2 消融实验结果（`s42/s43/s44` 均值±总体标准差，零手工步态奖励惩罚，统一单口径 11 档扫描 + BFS 真实双腿）**

| 模型（3000 iter, 3-Seed） | 速度条件 | 联合对称 | 速度相关 $\rho$ ↑ | `LegAI` 均值 ↓ | `@1.0 KS_leg12` ↓ | `@1.0 MMD²` ↓ | 34 s 左/右 360° 转角（偏差 ↓） | `|8 字|` 残差 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base`（基线） | ✗ | ✗ | $0.5661 \pm 0.3068$ | $11.22 \pm 0.65\%$ | $0.261 \pm 0.046$ | $0.0495 \pm 0.0242$ | $+490.4^\circ / -578.7^\circ$ ($23.1 \pm 23.6\%$) | $25.9 \pm 31.6^\circ$ |
| `Sym-AMP` | ✗ | ✓ | $0.8931 \pm 0.0010$ | **$4.91 \pm 0.46\%$** | **$0.221 \pm 0.008$** | $0.0414 \pm 0.0046$ | $+691.3^\circ / -716.9^\circ$ ($3.8 \pm 2.5\%$) | $7.0 \pm 1.4^\circ$ |
| `VC-AMP` | ✓ | ✗ | $0.8863 \pm 0.0133$ | $8.87 \pm 0.53\%$ | $0.245 \pm 0.008$ | $0.0458 \pm 0.0039$ | $+755.8^\circ / -673.8^\circ$ ($11.5 \pm 4.6\%$) | $5.3 \pm 6.9^\circ$ |
| **`Sym-VCAMP`（本文）** | **✓** | **✓** | **$0.9198 \pm 0.0299$** | $5.49 \pm 0.52\%$ | $0.227 \pm 0.018$ | **$0.0289 \pm 0.0041$** | **$+767.9^\circ / -757.2^\circ$ ($1.8 \pm 1.3\%$)** | **$2.8 \pm 2.1^\circ$** |

![判别器镜像偏见与双侧对称性严格消融](figures/fig1_symmetry_breakthrough.png)

*图 3　(a) 离线判别器镜像偏见检验；(b) 涵盖早期 1800 迭代与 3000 迭代检查点的 9 档干净速度诊断对比（展示无判别器对称时的早期单侧转向坍缩，区别于表 2 的 3000 迭代全 11 档统一 2×2 消融）。*

![全速段双腿扭矩不对称度与 1.0 m/s 客观自然度](figures/fig2_sweep_and_naturalness.png)

*图 4　(a) 速度扫描干净档位上的 `LegAI` 曲线；(b) 1.0 m/s 处真实 12 腿关节与 AMASS/ACCAD 分布的距离（注：图 (b) 沿用 `s42` 多检查点诊断脚本的子采样随机种子，故标注 0.026；同一轨迹统一单口径下 `s42` 为 0.0280，表 2 全 3 种子均值为 $0.0289\pm0.0041$）。*

---

### 5.2 盲地形与三维强推基准及自适应风格门控消融

表 3 与图 5 汇总了 6 场景盲地形基准（144 环境）与平地自然度保持的完整对照结果：

**表 3　6 场景盲地形与三维强推 20 s 存活率（%）及平地自然度保持对比（含 3 档静态 $\lambda$ 扫描与 3 种子复现，全组 3000 iter）**

| 模型 | 6 场景均值 ↑ | Flat-Push | Run-Push | Ice-Turn ($\mu=0.18$) | Rough ($\pm 4.5\text{ cm}$) | Slope ($11.3^\circ$) | Curbs ($\pm 3.8\text{ cm}$) | 平地 `@1.0 KS_leg12` ↓ | 平地 `@1.0 KS_all29` ↓ | 平地 `@1.0 MMD²` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base`（平地零样本, 3-Seed） | $55.8 \pm 3.6$ | $69.4 \pm 11.9$ | $25.0 \pm 6.8$ | $1.4 \pm 2.0$ | $86.1 \pm 7.9$ | $77.8 \pm 10.9$ | $75.0 \pm 5.9$ | $0.261 \pm 0.046$ | $0.273 \pm 0.035$ | $0.0495 \pm 0.024$ |
| `Sym-AMP`（平地零样本, 3-Seed） | $43.0 \pm 7.6$ | $52.8 \pm 16.8$ | $30.6 \pm 5.2$ | $1.4 \pm 2.0$ | $58.3 \pm 17.7$ | $62.5 \pm 9.0$ | $52.8 \pm 3.9$ | **$0.221 \pm 0.008$** | $0.287 \pm 0.017$ | $0.0414 \pm 0.005$ |
| `VC-AMP`（平地零样本, 3-Seed） | $59.0 \pm 2.8$ | $57.0 \pm 7.1$ | $27.8 \pm 8.5$ | $0.0 \pm 0.0$ | $91.6 \pm 5.9$ | $86.1 \pm 2.0$ | $91.7 \pm 3.4$ | $0.245 \pm 0.008$ | **$0.260 \pm 0.014$** | $0.0458 \pm 0.004$ |
| `Sym-VCAMP`（平地基线, 3-Seed） | $58.1 \pm 0.3$ | $70.8 \pm 9.0$ | $29.2 \pm 3.4$ | $0.0 \pm 0.0$ | $83.3 \pm 10.2$ | $80.5 \pm 3.9$ | $84.7 \pm 5.2$ | $0.227 \pm 0.018$ | $0.264 \pm 0.003$ | **$0.0289 \pm 0.004$** |
| `Fixed-λ=0.50`（3-Seed 均值） | $70.8 \pm 1.5$ | **$98.6 \pm 2.0$** | $50.0 \pm 14.8$ | $15.3 \pm 9.9$ | $94.4 \pm 1.9$ | **$98.6 \pm 2.0$** | $68.1 \pm 10.4$ | $0.319 \pm 0.011$ | $0.362 \pm 0.020$ | $0.1106 \pm 0.007$ |
| `Fixed-λ=0.65`（3-Seed 均值） | $81.9 \pm 5.6$ | $95.8 \pm 3.4$ | $66.7 \pm 3.4$ | $47.2 \pm 8.5$ | $97.2 \pm 3.9$ | $97.2 \pm 2.0$ | $87.5 \pm 14.8$ | $0.275 \pm 0.013$ | $0.337 \pm 0.018$ | $0.0911 \pm 0.007$ |
| `Fixed-λ=0.78`（3-Seed 均值） | $82.4 \pm 1.8$ | $91.7 \pm 5.9$ | $63.9 \pm 8.5$ | $52.8 \pm 17.1$ | $95.8 \pm 5.9$ | $97.2 \pm 2.0$ | $93.0 \pm 7.1$ | $0.296 \pm 0.023$ | $0.366 \pm 0.016$ | $0.1028 \pm 0.012$ |
| `Adaptive`（过敏感门控 v1） | **88.9** | 91.7 | **79.2** | **70.8** | **100.0** | 95.8 | 95.8 | 0.349 | 0.380 | 0.1247 |
| `Adaptive Sym-VCAMP`（种子 1） | 84.7 | 100.0 | 70.8 | 41.7 | 95.8 | 100.0 | 100.0 | 0.227 | 0.268 | 0.0709 |
| `Adaptive Sym-VCAMP`（种子 2） | 81.2 | 91.7 | 66.7 | 37.5 | 100.0 | 100.0 | 91.7 | 0.213 | 0.289 | 0.0671 |
| `Adaptive Sym-VCAMP`（种子 3） | 79.9 | 87.5 | 66.7 | 29.2 | 100.0 | 95.8 | 100.0 | 0.243 | 0.305 | 0.0688 |
| **`Adaptive Sym-VCAMP`（Ours, 3-Seed 均值±标准差）** | **$81.9 \pm 2.0$** | $93.1 \pm 5.2$ | **$68.1 \pm 1.9$** | $36.1 \pm 5.2$ | **$98.6 \pm 2.0$** | **$98.6 \pm 2.0$** | **$97.2 \pm 3.9$** | **$0.228 \pm 0.012$** | **$0.287 \pm 0.015$** | **$0.0689 \pm 0.002$** |

![盲地形与三维强推存活率及自然度帕累托前沿](figures/fig4_adaptive_terrain_ablation.png)

*图 5　(a) 6 场景盲地形与三维强推 20 s 存活率对比，展示平地基线与 `Fixed-λ=0.50/0.65` 及本文方法 4 组（均为 3 独立种子均值±总体标准差；`Fixed-λ=0.78` 完整分项见表 3 及 (b) 图）；(b) 全部 25 个审计模型（8 组×3 种子 + 诊断版 `Adaptive v1`）在 6 场景存活率与平地 1.0 m/s `KS_leg12` 上的权衡分布（所测全部 9 个静态 $\lambda$ 样本均位于 $\mathrm{KS}_{\mathrm{leg12}}\ge 0.265$ 浅黄区域，本文方法在维持相近存活率下显著改善自然度，汇总 Welch $p=0.0010$）。*

1. **三档离散静态 $\lambda$ 扫描与自然度–鲁棒性权衡**：平地 `Sym-VCAMP` 3 种子零样本盲地形存活率仅 $58.1\%\pm0.3\%$。在相同混合地形与域随机化下，将静态权重由 0.50 扫至 0.65 与 0.78（每档 3 独立种子，共 9 组）使存活率由 $70.8\%\pm1.5\%$ 升至 $81.9\%\pm5.6\%$ 与 $82.4\%\pm1.8\%$（`Fixed-λ=0.78` 与过敏感 `Sens.` 在冰面单场景达 52.8% 与 70.8%），但所测 9 个静态样本平地自然度均受限于 `KS_leg12` $\ge 0.265$、`KS_all29` $\ge 0.318$、$\mathrm{MMD}^2 \ge 0.0819$。相比之下，`Adaptive Sym-VCAMP`（3 种子）维持相近综合存活率（$81.9\% \pm 2.0\%$；较 $\lambda=0.50$ 增 $+11.1$ pp，逐组 Welch $p=0.0045$；与 $\lambda=0.65$ 均值持平但标准差由 5.6% 降至 2.0%，缩小约 2.8 倍；路缘 $97.2\%$、冰面较 $\lambda=0.50$ 约 2.4 倍），且在三项自然度指标上与所测 9 个静态样本零重叠：`KS_leg12` $= 0.228 \pm 0.012$（降 17.1%–28.5%，逐组 $p \le 0.035$，汇总 $p = 0.0010$）、`KS_all29` $= 0.287 \pm 0.015$（逐组 $p \le 0.044$，汇总 $p = 0.0053$）、$\mathrm{MMD}^2 = 0.0689 \pm 0.0016$（降 24.4%–37.7%，汇总 $p = 4.0\times 10^{-5}$），11 档平均 $\mathrm{CoT}=0.809\pm0.028$ 亦低于同等存活的静态组（$0.827\pm0.048$ / $0.899\pm0.034$）。该结果与训练期动态门控机制一致；但需说明，实验仅覆盖三档离散静态权重且未设时间平均权重 $\bar{\lambda}$ 配对对照，每组 $n=3$ 所得 $p$ 值反映当前样本统计差异而非普遍性理论结论。
2. **死区校准与复现性**：过敏感门控（`Sens.`）因平地误触发致 `KS_leg12 = 0.349`、34 s 转向显著衰减（$+55.3^\circ / -42.6^\circ$）；校准后 `KS_leg12` 改善 34.7%、转向恢复 5–10 倍且零摔倒，三独立种子跨指标标准差均较小。

![50 Hz 门控动力学响应与经验均值对比](figures/fig7_gate_dynamics.png)

*图 6　Isaac Lab 50 Hz 门控时序直探（校准 `Adaptive v2` 3 种子 vs. 过敏感 `Adaptive v1`）：(a) 平地直行与 3 次 $\pm 1.4\text{ m/s}$ 侧推（$t=4,8,12\text{ s}$）下的 $\lambda_t$ 响应曲线；(b) 真实混合地形训练分布与 6 个确定性场景下的经验均值 $\bar{\lambda}$ 及 `v2` 休眠率（$\lambda_t\equiv 0.50$）。*

3. **经验均值 $\bar{\lambda}$ 实测与“等均值静态对照”检验及转向死区诊断**：在真实混合地形训练分布（每模型 256 并行环境×550 稳态步）与 6 个确定性场景上直接运行训练期门控公式（图 6），得到两项关键机制证据：（i）`Adaptive v2` 3 种子经验时间平均权重仅为 $\bar{\lambda} = 0.5016 \pm 0.0003$（`s42`: 0.5019、`s43`: 0.5016、`s44`: 0.5012），$91.6\% \pm 1.0\%$ 帧严格休眠（$>0.55$ 仅 0.9%、$\ge 0.70$ 仅 0.2%），而过敏感 `v1` 为 $\bar{\lambda} = 0.5665 \pm 0.0780$（仅 1.2% 休眠）。由于 $\bar{\lambda}=0.5016$ 与已测 3 种子 `Fixed-λ=0.50` 仅差 0.0016，`v2` 相对 `Fixed-λ=0.50` 的 $+11.1$ pp 存活率与 $-28.5\%$ `KS_leg12` 改善直接排除了“仅因踩中更高中间静态权重”的质疑；（ii）在平地直行与 360° 持续转向（$\omega_z=0.5\text{ rad/s}$）中，`v2` 休眠率分别高达 **100.0%** 与 **99.9%**（$\bar{\lambda}=0.5000$，而 `v1` 仅为 0.1% 与 0.0%），直接证伪了“转向衰减源于离心倾角误触死区”的早期猜测，表明盲地形模型的转向偏慢源于混合地形/强推/低摩擦训练对偏航动力学的隐式保守正则化（无门控 `Fixed-λ` 同样存在）。

---

### 5.3 跨物理引擎零样本 Sim2Sim 迁移验证（Isaac Lab → MuJoCo）

为验证策略不依赖于 PhysX 特定接触求解器，将训练权重**零微调、零改 PD 增益**直接部署至 Unitree G1 MuJoCo 模型（`scene_29dof.xml`，精确对齐关节序与 495 维观测），开展 **20 s 主迁移评测**（含 20 s 直行、前 2 s 提速后 18 s 的 $\omega_z=\pm 0.5\text{ rad/s}$ 转向、$\pm 1.2\text{ m/s}$ 与 $\pm 1.8\text{ m/s}$ 侧推及 $\mu=0.15$ 冰面测试，覆盖全部 **24 个主模型**［8 组 × 3 种子］，见表 4 与图 6）以及 **16 s 扩展压力测试**（针对代表性子集 `Flat Sym-VCAMP (s42)`、`Fixed-λ=0.50 (s42)` 与 `Adaptive v2 (s42, s43)` 双种子，见图 7）。

**表 4　Isaac Lab（PhysX）→ MuJoCo 零样本跨物理引擎 Sim2Sim 迁移评测结果（全 24 主模型，8 组均为 3 种子统计）**

| 模型（零样本直迁 MuJoCo, 3-Seed） | 20 s 步行速度 MAE ↓ | `LegAI` ↓ | MuJoCo `KS_leg12` ↓ | 20 s 左/右转角 | $\pm 1.2\text{ m/s}$ 侧推存活率 ↑ | $\pm 1.8\text{ m/s}$ 极限推存活率 ↑ | $\mu=0.15$ 极滑冰面+推 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base`（平地无对称） | $0.090 \pm 0.020$ | $16.73 \pm 1.13\%$ | **$0.261 \pm 0.031$** | $+245.8^\circ / -281.0^\circ$ | $70.0 \pm 35.6\%$ | $56.7 \pm 4.7\%$ (13.9 s) | $76.7 \pm 18.9\%$ (17.6 s) |
| `Sym-AMP`（平地仅对称） | $0.070 \pm 0.013$ | **$1.53 \pm 0.71\%$** | $0.286 \pm 0.012$ | $+375.8^\circ / -362.8^\circ$ | $70.0 \pm 21.6\%$ | $50.0 \pm 16.3\%$ (12.3 s) | $90.0 \pm 14.1\%$ (18.9 s) |
| `VC-AMP`（平地仅条件） | **$0.046 \pm 0.005$** | $5.26 \pm 1.49\%$ | $0.328 \pm 0.006$ | $+393.7^\circ / -404.6^\circ$ | **$83.3 \pm 17.0\%$** | **$70.0 \pm 16.3\%$** (15.2 s) | $93.3 \pm 9.4\%$ (19.5 s) |
| `Sym-VCAMP`（平地基线） | $0.052 \pm 0.016$ | $3.19 \pm 1.31\%$ | $0.303 \pm 0.033$ | **$+389.5^\circ / -380.9^\circ$** | $73.3 \pm 23.6\%$ | $56.7 \pm 20.5\%$ (13.3 s) | **100.0%** (20.0 s) |
| `Fixed-λ=0.50`（3-Seed 均值） | $0.295 \pm 0.021$ | $2.77 \pm 1.04\%$ | $0.388 \pm 0.020$ | $+229.8^\circ / -233.3^\circ$ | $96.7 \pm 4.7\%$ | $86.7 \pm 4.7\%$ | **100.0%** |
| `Fixed-λ=0.65`（3-Seed 均值） | $0.153 \pm 0.098$ | **$2.28 \pm 0.20\%$** | $0.349 \pm 0.021$ | $+161.9^\circ / -117.3^\circ$ | **100.0%** | **$90.0 \pm 8.2\%$** | **100.0%** |
| `Fixed-λ=0.78`（3-Seed 均值） | $0.085 \pm 0.042$ | $5.27 \pm 1.21\%$ | $0.370 \pm 0.020$ | $+93.6^\circ / -124.1^\circ$ | **100.0%** | $73.3 \pm 4.7\%$ | **100.0%** |
| `Adaptive Sym-VCAMP`（种子 1） | 0.076 m/s | 2.38% | 0.303 | $+131.7^\circ / -133.7^\circ$ | **100.0%** | 90.0% (18.3 s) | **100.0%** |
| `Adaptive Sym-VCAMP`（种子 2） | 0.068 m/s | 1.89% | 0.280 | $+120.9^\circ / -234.8^\circ$ | **100.0%** | 80.0% (16.5 s) | **100.0%** |
| `Adaptive Sym-VCAMP`（种子 3） | 0.074 m/s | 3.94% | 0.309 | $+153.6^\circ / -116.9^\circ$ | **100.0%** | 80.0% (16.6 s) | **100.0%** |
| **`Adaptive Sym-VCAMP`（Ours, 3-Seed 均值±标准差）** | **$0.073 \pm 0.003$** | $2.74 \pm 0.87\%$ | **$0.297 \pm 0.012$** | $+135.4^\circ / -161.8^\circ$ | **`100.0%`** | $83.3 \pm 4.7\%$ | **`100.0%`** |

![Isaac Lab 至 MuJoCo 零样本跨引擎迁移侧推恢复序列](figures/fig5_mujoco_sim2sim_showcase.png)

*图 7　`Adaptive Sym-VCAMP` 零样本直迁 MuJoCo 后的 20 s 连续步行与 5 次交替 $\pm 1.40\text{ m/s}$ 侧推恢复序列。*

![MuJoCo 零样本推力强度、8 方向极坐标抗扰与全身 29 自由度自然度对比](figures/fig6_mujoco_push_curves.png)

*图 8　MuJoCo 零样本 16 s 扩展压力测试（区别于表 4 的全 24 主模型 20 s 主评测，此处对比 `Flat Sym-VCAMP (s42)`、`Fixed-λ=0.50 (s42)` 与 `Adaptive v2` 前 2 种子 `s42/s43`）：(a) $0.6\text{–}2.1\text{ m/s}$ 侧推强度衰减曲线；(b) $1.5\text{ m/s}$ 全向 8 方向抗推极坐标雷达图；(c) 下肢 12-DOF、上肢 17-DOF 与全身 29-DOF 客观真人自然度（`KS` 越低越佳）。*

跨引擎结果与 Isaac Lab 一致：（1）平地 3 种子组中 `AMP-Base` 仍高度不对称（`LegAI` $= 16.73\%\pm1.13\%$、冰面 $76.7\%\pm18.9\%$、转向偏差 $16.9\%\pm13.9\%$），`Sym-VCAMP` 显著压低 `LegAI`（$3.19\%\pm1.31\%$，Welch $p=0.00043$ vs. `AMP-Base`）、实现最小转向偏差（$2.3\%\pm3.0\%$）与 3 种子全过冰面（100.0%）；需如实说明，平地单模块中 `Sym-AMP` 力矩对称性数值略低（1.53%），`VC-AMP` 速度误差与推力均值略优（0.046 m/s、83.3%/70.0%），`AMP-Base` 单维 `KS_leg12` 数值最低（0.261）；（2）20 s 主迁移（表 4）的 4 组盲地形模型中，9 个静态样本 `KS_leg12` 均处于 $0.324\text{–}0.410$（三档均值 $0.349\text{–}0.388$），`Fixed-λ=0.65` 虽在 $\pm 1.8\text{ m/s}$ 侧推均值最高（$90.0\%\pm8.2\%$），但速度误差波动大（$0.153\pm0.098\text{ m/s}$）；`Adaptive Sym-VCAMP`（3 种子）保持 100.0%（$\pm 1.2\text{ m/s}$ 推与冰面）及 $83.3\%\pm4.7\%$（$\pm 1.8\text{ m/s}$）存活率，在**全部盲地形对照组中**取得最低且最稳的速度误差（$0.073\pm0.003\text{ m/s}$）及最优跨引擎 `KS_leg12`（$0.297\pm0.012$，降 14.9%–23.5%，与 9 个静态样本零重叠，汇总 Welch $p = 0.00093$）；（3）16 s 扩展子集测试（图 8，双种子 `Adaptive v2` vs.\ `Fixed-λ=0.50 (s42)`）在 $\pm 2.1\text{ m/s}$ 侧推达 81.3%（$+31.3$ pp），8 方向抗推更均衡，全身 `KS_all29` 降 30.0%（0.517 → 0.362，上肢 0.592 → 0.414）。

![MuJoCo Sim2Real 物理鸿沟压力测试（12 个盲地形模型）](figures/fig8_mujoco_sim2real_gap.png)

*图 9　12 个盲地形模型（4 组×3 种子）在 MuJoCo 中的零样本 Sim2Real 物理鸿沟压力测试（每设定 5 次×15 s 步行叠加 $t=3,7,11\text{ s}$ 交替 $\pm 1.0\text{ m/s}$ 侧推）：上行为存活率，下行为稳态速度误差 MAE，横轴依次为 (a) 执行器动作延迟（0–40 ms）、(b) IMU/编码器高斯噪声（0×–3×，1× 取 $\sigma_\omega=0.05\text{ rad/s}, \sigma_{\mathrm{rot}}=0.02, \sigma_q=0.01\text{ rad}, \sigma_{\dot q}=0.10\text{ rad/s}$）与 (c) 电机力矩衰减（100%–70%）。*

4. **MuJoCo Sim2Real 物理鸿沟压力测试**：在未上真机条件下，图 9 系统评估了执行器延迟、传感器噪声与力矩衰减三类典型硬件失配。`Adaptive v2`（3 种子）在 0–30 ms 延迟、0×–3× 噪声及 100%–80% 力矩衰减下全部保持 **100.0% 零摔倒**，在极端 40 ms 延迟与 70% 力矩下仍达 $86.7\%\pm18.9\%$ 与 $93.3\%\pm9.4\%$（注：`Fixed-λ=0.65` 在该单轴 $\pm 1.0\text{ m/s}$ 场景下亦为 100.0%）。更关键的是在稳态速度误差上，`Adaptive v2` 于 40 ms 延迟处取得全局最低 MAE（**$0.516\pm0.067$ m/s**，显著优于 `Fixed-λ=0.65` 的 $0.703\pm0.043$ m/s 与 `0.50` 的 $0.587$ m/s），于 3× 噪声下达 **$0.151\pm0.008$ m/s**（大幅优于 `0.50` 的 0.272 与 `0.65` 的 0.196 m/s），证实了该策略在保持平地自然度的同时对硬件非理想因素具备强容忍度。

---

## 6 讨论与局限性

本研究仍存在三项客观边界：（1）**高速转向衰减的真实根因**：`Adaptive Sym-VCAMP` 34 s 连续转角低于平地基线（表 2 均值约 $\pm 763^\circ$），但 50 Hz 门控直探已证实其在稳态 360° 转向中 **99.9% 保持休眠**（排除了死区误触发），真正成因是混合地形/强推/低摩擦训练对偏航动力学的保守正则化（无门控 `Fixed-λ` 同样衰减）；后续可在混合地形阶段强化高角速度转向课程采样；（2）**纯仿真与 Sim2Real 鸿沟测试定位**：虽已完成 Isaac Lab 至 MuJoCo 跨引擎迁移与延迟/噪声/力矩衰减压力测试，但尚未开展 Unitree G1 实体机验证，真机部署仍属后续工作；（3）**样本量边界**：全部 8 组主实验（24 次主训练 + 1 组诊断）均完成 3 种子复现，且实测 $\bar{\lambda}=0.5016$ 已与测试过的 `Fixed-λ=0.50` 几乎重合，后续若扩大种子数（$n>3$）可进一步提升检验功效。

---

## 7 结论

本文提出 Adaptive Sym-VCAMP 盲态人形运动控制框架。通过剔除机身速度捷径并在状态–指令联合空间施加 $\mathbb{Z}_2$ 镜像增强与标量奖励群平均，`Sym-VCAMP` 在不引入手工步态奖励惩罚项下消除判别器 −14.5% 镜像偏置；完整 3 种子平地 2×2 消融显示，其较 `AMP-Base` 显著降低 `LegAI`（$p=0.00079$），较两单模块消融显著压低 1.0 m/s $\mathrm{MMD}^2$（降 30.2%–36.9%，$p\le 0.046$；较 `AMP-Base` 均值降 41.6%），34 s 转向偏差为 $1.8\%\pm 1.3\%$；进一步结合局部高度不变性与训练期死区校准扰动门控，`Adaptive Sym-VCAMP`（3 种子）在经验均值权重仅 $\bar{\lambda}=0.5016$（91.6% 休眠）下于 6 场景盲地形维持 $81.9\%\pm2.0\%$ 存活率，并在 Isaac Lab（汇总 $p=0.0010$）与零样本 MuJoCo（汇总 $p=0.00093$）中均较三档离散静态权重显著改善平地自然度，同时在延迟、噪声与力矩衰减压力测试中展现优异鲁棒性。

---

## 参考文献

[1] Gu Z, Li J, Shen W, et al. Humanoid locomotion and manipulation: Current progress and challenges in control, planning, and learning[J]. *arXiv preprint arXiv:2501.02116*, 2025.  
[2] Radosavovic I, Xiao T, Zhang B, et al. Real-world humanoid locomotion with reinforcement learning[J]. *Science Robotics*, 2024, 9(89): eadi9579.  
[3] Gu X, Wang Y J, Zhu X, et al. Advancing humanoid locomotion: Mastering challenging terrains with denoising world model learning[C]// *Robotics: Science and Systems (RSS)*, 2024.  
[4] Li Z, Peng X B, Abbeel P, et al. Reinforcement learning for versatile, dynamic, and robust bipedal locomotion control[J]. *The International Journal of Robotics Research*, 2025, 44(5): 840–888.  
[5] Peng X B, Abbeel P, Levine S, et al. DeepMimic: Example-guided deep reinforcement learning of physics-based character skills[J]. *ACM Transactions on Graphics (TOG)*, 2018, 37(4): 1–14.  
[6] Peng X B, Ma Z, Abbeel P, et al. AMP: Adversarial motion priors for stylized physics-based character control[J]. *ACM Transactions on Graphics (TOG)*, 2021, 40(4): 1–20.  
[7] Peng X B, Guo Y, Halper L, et al. ASE: Large-scale reusable adversarial skill embeddings for physically simulated characters[J]. *ACM Transactions on Graphics (TOG)*, 2022, 41(4): 1–17.  
[8] Tessler C, Kasten Y, Guo Y, et al. CALM: Conditional adversarial latent models for directable virtual characters[C]// *ACM SIGGRAPH*, 2023: 1–9.  
[9] Escontrela A, Peng X B, Yu W, et al. Adversarial motion priors make good substitutes for complex reward functions[C]// *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2022: 25–32.  
[10] Abdolhosseini F, Ling H Y, Xie Z, et al. On learning symmetric locomotion[C]// *Motion, Interaction and Games (MIG)*, 2019: 1–10.  
[11] Mittal M, Rudin N, Klemm V, et al. Symmetry considerations for learning task symmetric robot policies[C]// *IEEE International Conference on Robotics and Automation (ICRA)*, 2024: 7433–7439.  
[12] He T, Luo Z, He X, et al. OmniH2O: Universal and dexterous human-to-humanoid whole-body teleoperation and learning[C]// *Conference on Robot Learning (CoRL)*, 2024.  
[13] Wu J, Xin G, Qi C, et al. Learning robust and agile legged locomotion using adversarial motion priors[J]. *IEEE Robotics and Automation Letters*, 2023, 8(11): 7202–7209.  
[14] Tang A, Hiraoka T, Hiraoka N, et al. HumanMimic: Learning natural locomotion and transitions for humanoid robot via Wasserstein adversarial imitation[C]// *IEEE International Conference on Robotics and Automation (ICRA)*, 2024: 13107–13114.  
[15] Mittal M, Yu C, Yu Q, et al. Orbit: A unified simulation framework for interactive robot learning environments[J]. *IEEE Robotics and Automation Letters*, 2023, 8(6): 3740–3747.  
[16] Mahmood N, Ghorbani N, Troje N F, et al. AMASS: Archive of motion capture as surface shapes[C]. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019: 5442–5451.  
[17] He T, Luo Z, Xiao W, et al. Learning human-to-humanoid real-time whole-body teleoperation[C]// *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2024: 8944–8951.  
[18] Cheng X, Ji Y, Chen J, et al. Expressive whole-body control for humanoid robots[C]// *Robotics: Science and Systems (RSS)*, 2024.  
[19] Ji M, Peng X, Liu F, et al. ExBody2: Advanced expressive humanoid whole-body control[J]. *arXiv preprint arXiv:2412.13196*, 2024.  
[20] Fu Z, Zhao Q, Wu Q, et al. HumanPlus: Humanoid shadowing and imitation from humans[C]// *Conference on Robot Learning (CoRL)*, 2024.  
[21] Tessler C, Guo Y, Nabati O, et al. MaskedMimic: Unified physics-based character control through masked motion inpainting[J]. *ACM Transactions on Graphics (TOG)*, 2024, 43(6): 1–21.  
[22] He T, Gao J, Xiao W, et al. ASAP: Aligning simulation and real-world physics for learning agile humanoid whole-body skills[J]. *arXiv preprint arXiv:2502.01143*, 2025.  
[23] Ordoñez-Apraez D, Martin M, Antonio A, et al. On discrete symmetries of robotics systems: A group-theoretic and data-driven analysis[C]// *Robotics: Science and Systems (RSS)*, 2023.  
[24] Gu X, Wang Y J, Chen J. Humanoid-Gym: Reinforcement learning for humanoid robot with zero-shot sim2real transfer[J]. *arXiv preprint arXiv:2404.05695*, 2024.  
[25] Zhuang Z, Yao S, Zhao H. Humanoid parkour learning[C]// *Conference on Robot Learning (CoRL)*, 2024.  
[26] Liao Q, Zhang B, Huang X, et al. Berkeley Humanoid: A research platform for learning-based control[J]. *arXiv preprint arXiv:2407.21781*, 2024.
