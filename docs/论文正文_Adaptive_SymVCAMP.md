# 自适应对称等变速度条件对抗运动先验：面向自然步态与复杂盲地形抗扰的人形机器人运动控制

**Adaptive Sym-VCAMP: Symmetry-Equivariant Velocity-Conditioned Adversarial Motion Priors with Perturbation-Aware Style Relaxation for Robust Humanoid Locomotion**

---

## 摘要

对抗运动先验（Adversarial Motion Priors, AMP）无需显式相位变量且便于响应外部速度指令，已被广泛用于人形机器人拟人步态控制。然而，在有限规模、左右非均衡真人动捕数据及非平整盲地形强扰动条件下，现有 AMP 仍面临三类耦合瓶颈：（1）无对称约束的判别器会放大参考数据的姿态偏斜，即使策略侧施加镜像损失仍诱发步态不对称；（2）无条件判别器混叠多速度模态，而直接引入速度条件又会因小样本左右转向稀疏引发单侧坍缩，且机身线速度特征易造成指令–速度捷径泄漏；（3）混合地形与强推训练中，固定风格–任务权重在平地自然度与受扰应急恢复之间存在根本冲突。

为此，本文提出自适应对称等变速度条件对抗运动先验（Adaptive Sym-VCAMP）。其一，构建剔除机身水平线速度捷径的 82 维速度条件判别器，在状态–指令联合空间施加精确对合 $\mathbb{Z}_2$ 镜像增强与推理群平均，在零手工对称/防跳惩罚下消除判别器镜像偏见与方向偏斜；其二，结合基于支撑足最低高度的局部高度不变性改造，设计仅依赖本体惯性信息的死区校准型扰动感知门控，在平地保持满额拟人风格约束，遇扰动时瞬时松弛风格权重以释放应急恢复能力。

在 29 自由度 Unitree G1 仿真平台上（157.2 s AMASS/ACCAD 动捕），完整 2×2 平地消融表明：`Sym-VCAMP` 将 1.0 m/s 真人下肢分布距离降至 `KS_leg12 = 0.220`、$\mathrm{MMD}^2 = 0.0280$（较 `AMP-Base` 降 66.5%，较单模块降 40.8%–43.2%），34 s 左右 360° 转向偏差仅 1.2%。在 6 场景盲地形与三维强推基准（144 环境）中，对本文方法及 $\lambda \in \{0.50, 0.65, 0.78\}$ 全部三档静态权重均开展完整 3 随机种子复现（共 12 组盲地形模型）：`Adaptive Sym-VCAMP` 平均存活率达 $81.9\% \pm 2.0\%$（较 $\lambda=0.50$ 提升 $+11.1$ pp，Welch $p=0.0045$；与 $\lambda=0.65$ 均值持平但方差低 2.8 倍；路缘 $97.2\% \pm 3.9\%$，冰面较 $\lambda=0.50$ 提升 2.4 倍），同时全面突破全部 9 个静态权重样本共享的平地自然度下限（`KS_leg12` $= 0.228 \pm 0.012$ vs.\ $0.275\text{–}0.319$，Welch $p=0.0010$；全身 `KS_all29` $= 0.287 \pm 0.015$ vs.\ $0.337\text{–}0.366$，$p=0.0053$；$\mathrm{MMD}^2 = 0.0689 \pm 0.0016$ vs.\ $0.0911\text{–}0.1106$，$p=4.0\times 10^{-5}$，零区间重叠）。进一步在 Isaac Lab → MuJoCo 全部 16 个模型的零样本跨引擎迁移中，本文方法（3 种子）在 $\pm 1.2\text{ m/s}$ 侧推与 $\mu=0.15$ 冰面保持 100.0% 存活、$\pm 1.8\text{ m/s}$ 达 $83.3\% \pm 4.7\%$（$\pm 2.1\text{ m/s}$ 达 81.3%）、平地速度误差最低（$0.073 \pm 0.003\text{ m/s}$），跨引擎 `KS_leg12` $= 0.297 \pm 0.012$ 显著优于全部静态权重（$0.349\text{–}0.388$，Welch $p=0.00093$）。

**关键词**：人形机器人；对抗运动先验；速度条件判别器；镜像等变性；自适应风格门控；盲地形抗扰

---

## 1 引言

兼具人类自然步态与复杂环境抗扰能力的双足运动控制，是人形机器人走向非结构化场景的核心前提 [1, 2]。无模型深度强化学习（RL）已在双足速度跟踪与盲地形通行中取得显著进展 [3, 4]，但仅靠任务奖励与人工惩罚往往收敛至屈膝僵硬或高频抖动的非自然步态。以 DeepMimic [5] 为代表的逐帧参考跟踪方法虽能复现单段动捕，但强依赖显式相位变量，难以灵活响应连续速度与转向指令。

对抗运动先验（AMP）[6] 通过生成对抗判别器将参考动捕分布转化为风格奖励，并与任务奖励线性融合，摆脱了相位约束，已广泛用于人形走跑与技能切换 [7–9]。然而，在有限规模动捕（数分钟级）与复杂盲地形强扰动并存的高自由度人形控制中，现有 AMP 暴露出三类机理矛盾：

1. **判别器镜像偏见与手工对称惩罚的零点陷阱**：主流框架常参照 [10, 11] 仅在策略网络侧施加镜像损失，却保留无对称约束的判别器。若把同一批动作姿态及其精确左右镜像分别输入策略网络与判别器，会发现显著失配：策略自身输出的左右动作已接近对称（相对误差仅 5.97%），但无对称约束的判别器却给镜像动作打低了 14.5% 的风格分——即“裁判本身偏心”，在闭环训练中持续将机器人教瘸；而事后叠加双腿做功差惩罚 $|W_L - W_R|$ 易导致策略退化为原地静止站立。
2. **分布混叠与小样本条件化方向饥饿**：无条件判别器 $D(x)$ 混叠多速度与转向模态，限制步态保真度；但直接引入速度条件 $D(x,c)$ 时，有限动捕按指令切分后易因左右转向失衡触发单侧转向坍缩，且若状态中保留机身实际水平线速度，判别器可通过比对指令与实际速度走捷径，放弃对关节形态的约束。
3. **盲地形强扰动下的风格–生存冲突**：在混合地形与三维强推域随机化中，固定权重 $\lambda$ 难以兼顾两类工况——中低 $\lambda$ 压制保护性大跨步恢复，而提高静态 $\lambda$ 虽能提升存活率，却迫使策略在平地同样维持僵硬防御姿态，导致平地自然度显著恶化。

针对上述问题，本文提出 Adaptive Sym-VCAMP，主要贡献如下：
1. **定量诊断与五维评测协议**：建立涵盖离线判别器镜像偏见检验、经 PhysX 广度优先（BFS）关节序审计的双侧对称度、12 腿/29 全身关节客观自然度（KS 与无偏 $\mathrm{MMD}^2$）、360° 连续转向、6 场景盲地形基准及 MuJoCo 零样本 Sim2Sim 的评测体系，定量揭示了上述三类失效机理。
2. **防捷径联合镜像等变速度条件判别器（Sym-VCAMP）**：剔除机身水平线速度以阻断捷径泄漏，并在状态–指令联合空间实施精确对合 $\mathbb{Z}_2$ 镜像训练与推理群平均，在零手工对称/防跳惩罚下实现步态自然度与双向转向对称性的同步提升。
3. **本体扰动感知自适应风格门控（Adaptive Sym-VCAMP）**：结合基于支撑足最低高度的局部高度不变性，设计仅依赖本体惯性信息的死区校准门控 $\lambda_t$；经 3 档静态 $\lambda$ 扫描与 3 随机种子验证，证明其在盲地形存活率与平地自然度上突破静态权重帕累托边界，并分析了门控与持续高速转向耦合的物理边界。

![Unitree G1 仿真步态与连续转向可视化序列](figures/fig0_visual_showcase.png)

*图 1　29 自由度 Unitree G1 在 Isaac Sim 5.1 中的定性步态、连续转向与盲地形强推恢复序列：(a) 平地基线 `Sym-VCAMP` 的自然直立步态与 360°/8 字平滑闭合转向；(b) 经盲地形与强推训练后的 `Adaptive Sym-VCAMP` 回归平地后完整保留自然步态；(c) `Adaptive Sym-VCAMP` 在 4 cm 离散路缘上连续抵御四次 $\pm 1.30\text{ m/s}$ 侧推冲击并迅速恢复直立行走。*

---

## 2 相关工作

### 2.1 对抗运动先验与人形全身模仿
物理角色与人形运动模仿已从逐帧相位跟踪（DeepMimic [5]）演进至分布级风格匹配与全身遥操作。近期面向全尺寸人形机器人的全身控制工作（H2O [17]、OmniH2O [12]、ExBody/ExBody2 [18, 19]、HumanPlus [20]、MaskedMimic [21]、ASAP [22]）在真机上展示了丰富的全身技能，但通常依赖多小时级大规模动捕库、显式轨迹跟踪器或离线动力学残差对齐。Peng 等 [6] 提出的 AMP 将参考动捕集合编码为生成对抗判别器，摆脱了相位变量限制；后续工作进一步引入技能隐空间编码（ASE [7]、CALM [8]）或面向实体机器人的离散技能与 Wasserstein 判别器扩展 [9, 14]。与上述工作不同，本文聚焦于有限规模动捕（约 2.6 min）下连续三维速度指令 $(v_x, v_y, \omega_z)$ 条件化引发的左右方向样本饥饿，以及机身速度特征导致的判别器捷径泄漏消除。

### 2.2 腿足强化学习中的双侧对称性
利用机器人本体形态的双侧矢状面对称性（$\mathbb{Z}_2$ 反射群）可有效提升样本效率并改善步态均衡性。Abdolhosseini 等 [10] 系统比较了镜像数据增广、对称网络结构与策略镜像损失在双足行走中的作用；MorphoSymm [23] 与 Mittal 等 [11] 进一步形式化了腿足群等变强化学习框架。然而，在 AMP 这类包含可学习奖励函数（判别器）的框架中，现有开源实现大多仅在策略网络侧施加镜像损失，忽略了判别器本身从非均衡动捕数据中习得的奖励偏置。本文通过离线检验与消融证明，必须在判别器状态–指令联合空间同步施加镜像等变约束，才能兼顾步态对称性与双向转向均衡。

### 2.3 复杂盲地形抗扰与风格–鲁棒性权衡
面向人形机器人的盲地形通行与跨引擎仿真迁移近年进展显著，代表工作包括 Humanoid-Gym [24]、去噪世界模型学习 [3]、盲态/感知跑酷控制 [25, 26] 与多功能双足强化学习 [4]。在融合动捕风格先验与强扰动训练时，现有方法多采用固定风格权重配合域随机化，或在大推力下设计分阶段手工恢复控制器 [13, 14]。本文通过 3 档静态权重扫描（$\lambda \in \{0.50, 0.65, 0.78\}$）表明，静态融合无法同时兼顾高盲地形存活率与平地自然度无损，据此提出纯本体惯性驱动的死区自适应风格门控，在统一端到端策略内实现平地自然度与受扰应急恢复的在线解耦。

---

## 3 问题建模与方法

### 3.1 速度条件化人形 AMP 强化学习框架
将 29 自由度人形机器人盲地形运动控制建模为部分可观测马尔可夫决策过程 $\mathcal{M} = (\mathcal{S}, \mathcal{O}, \mathcal{A}, P, r, \gamma)$。在 50 Hz 控制步 $t$，策略 $\pi_\theta(a_t \mid o_t, c_t)$ 仅接收纯本体观测历史 $o_t \in \mathbb{R}^{495}$，由连续 5 帧、每帧 99 维向量堆叠构成：机身局部角速度 $\omega_{\text{base}} \in \mathbb{R}^3$、去偏航局部姿态 6 维切向–法向向量（`root_local_rot_tan_norm`，旋转矩阵第 1、3 列拼接）、三维速度指令 $c_t = [v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}]^\top \in \mathbb{R}^3$、29 维关节位置 $q_t$、29 维关节角速度 $\dot{q}_t$ 及 29 维上一帧动作 $a_{t-1}$（$3+6+3+29+29+29 = 99$，$5 \times 99 = 495$，**无地形高度图或视觉输入**）。策略输出目标关节位置增量 $a_t \in \mathbb{R}^{29}$，经 200 Hz 底层 PD 控制器转化为力矩。

策略采用近端策略优化（PPO）结合 AMP 训练，每步复合奖励为任务奖励与风格奖励的线性融合：
$$r_t = \lambda_t\, r_t^{\text{task}} + (1 - \lambda_t)\, r_t^{\text{style}}. \tag{1}$$
其中 $r_t^{\text{task}}$ 仅包含水平线速度与偏航角速度指数跟踪项及基本姿态、力矩平滑正则项，**全程不引入任何手工双腿对称或防跳惩罚**。沿用标准 AMP [6]，判别器 $D_\phi$ 采用最小二乘 GAN（LSGAN）目标替代原始交叉熵损失，并结合专家侧 R1 梯度惩罚，以缓解梯度消失并稳定对抗风格奖励的训练：
$$\mathcal{L}_D(\phi) = \mathbb{E}_{(x,c)\sim p_{\mathcal{D}}}\!\left[(D_\phi(x,c) - 1)^2\right] + \mathbb{E}_{(x,c)\sim p_{\pi}}\!\left[(D_\phi(x,c) + 1)^2\right] + w_{\text{gp}}\,\mathbb{E}_{(x,c)\sim p_{\mathcal{D}}}\!\left[\|\nabla_{(x,c)} D_\phi(x,c)\|_2^2\right]. \tag{2}$$
对应的单步非负风格奖励为：
$$r^{\text{style}}(x,c) = \max\!\Big(0,\; 1 - 0.25\big(D_\phi(x,c) - 1\big)^2\Big). \tag{3}$$

### 3.2 Sym-VCAMP：防捷径联合镜像等变速度条件判别器

#### 3.2.1 速度条件化与机身速度捷径阻断
为消除无条件判别器的多模态混叠，本文将三维速度条件 $c_t = (v_x, v_y, \omega_z)$ 拼接至判别器输入首部：策略分支取期望指令 $c_t^{\text{cmd}}$，专家分支取参考根轨迹在机身局部系下的瞬时速度 $c_t^{\text{ref}}$。

若状态 $x_t$ 同时保留机身实际水平线速度 $v_{xy}^{\text{act}}$，由于专家样本恒满足 $c_{xy}^{\text{ref}} = v_{xy}^{\text{ref}}$ 而策略早期存在跟踪误差，判别器可仅凭 $\|c_{xy} - v_{xy}^{\text{act}}\|$ 轻松区分真伪并丧失对下肢形态的约束。为此，本文剔除 $v_{xy}^{\text{act}}$，定义 79 维无捷径形态状态：
$$x_t = \big[\omega_{\text{base},t}\,(3),\; q_t\,(29),\; \dot{q}_t\,(29),\; p_{\text{key},t}\,(18)\big] \in \mathbb{R}^{79}, \tag{4}$$
其中 $p_{\text{key},t}$ 为 6 个关键末端体（双足踝、双手腕、双肩）在机身系下的三维相对位置。拼接 $c_t \in \mathbb{R}^3$ 后构成 82 维单帧特征，判别器接收 4 帧连续窗口以捕获步态动力学演化。

#### 3.2.2 状态–指令联合 $\mathbb{Z}_2$ 镜像等变约束
针对 Unitree G1 矢状面对称构型，定义状态反射算子 $\mathcal{M}: \mathbb{R}^{79} \to \mathbb{R}^{79}$，对 13 对左右同名关节与 3 对左右关键体执行通道互换，并对横滚、偏航分量及关键体 $y$ 坐标取反；同步定义速度指令反射算子：
$$\mathcal{M}_c(v_x, v_y, \omega_z) = (v_x, -v_y, -\omega_z). \tag{5}$$
二者构成状态–指令联合空间的对合群作用 $\widetilde{\mathcal{M}}(x, c) = (\mathcal{M}x, \mathcal{M}_c c)$，满足 $\widetilde{\mathcal{M}}^2 = \mathrm{id}$。

Sym-VCAMP 在训练与推理两阶段施加精确等变约束：
- **训练阶段（联合群增强）**：每小批量更新中，对策略与专家窗口同步拼接 $\widetilde{\mathcal{M}}$ 作用后的镜像副本（批大小翻倍），使归一化统计量、LSGAN 损失与 R1 梯度惩罚均在严格左右均衡的联合分布上估计，消除小样本方向饥饿。
- **推理阶段（精确群平均奖励）**：闭环风格奖励取原始与联合镜像得分的算术平均：
  $$r^{\text{Sym-VCAMP}}_{\text{style}}(x, c) = \frac{1}{2}\Big(r^{\text{style}}(x, c) + r^{\text{style}}\big(\mathcal{M}x,\, \mathcal{M}_c c\big)\Big). \tag{6}$$

**命题 1（严格奖励等变性）**：由 $\widetilde{\mathcal{M}}^2 = \mathrm{id}$，式 (6) 恒满足 $r^{\text{Sym-VCAMP}}_{\text{style}}(\mathcal{M}x, \mathcal{M}_c c) = r^{\text{Sym-VCAMP}}_{\text{style}}(x,c)$，不依赖判别器参数 $\phi$ 的收敛程度，在训练全程以零误差消除判别器侧镜像偏置。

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

其中基准权重 $\lambda_{\text{base}} = 0.50$。死区阈值 $(\omega_{\text{th}}, g_{\text{th}})$ 的物理校准至关重要：在平地正常步行与慢跑周期中，足跟着地瞬间的正常躯干角速度与倾角处于低幅区间，若死区过窄会导致门控在平地持续误触发，使策略丧失拟人风格约束。本文经校准将参数设为 $\omega_{\text{th}} = 1.25\text{ rad/s}$、$\Delta_\omega = 1.50\text{ rad/s}$、$g_{\text{th}} = 0.26$（对应约 $15^\circ$ 躯干倾斜）、$\Delta_g = 0.24$、$\gamma_m = 0.80$ 与 $\lambda_{\max} = 0.78$。在此设计下，平地稳态行走时两项偏置之和为负并裁剪至 $p_t = 0$，维持满额 Sym-VCAMP 风格约束；遭遇 4 cm 路缘绊脚、$\mu=0.18$ 冰面滑移或三维强推时，机身角速度或倾角迅速越过死区，门控瞬时将任务权重提至最高 0.78，释放大跨步与快速摆臂恢复，稳态后指数回落至 0.50。完整流程如算法 1 所示。

```text
算法 1：Adaptive Sym-VCAMP 训练流程
输入：重定向真人动捕库 D_ref，混合地形生成器 T，基准权重 λ_base=0.50，门控上限 λ_max=0.78
初始化：策略 π_θ，价值网络 V_ψ，速度条件判别器 D_φ，每环境扰动记忆 m_0 ← 0
1: for 迭代 k = 1, ..., K do
2:   在 4096 个并行混合地形环境中采集 rollout 轨迹：
3:     a_t ~ π_θ(· | o_t, c_t)，执行 200 Hz PD 控制并施加随机三维外力冲击
4:     提取 79D 无捷径状态 x_t（式 4），由式 (6) 计算精确等变风格奖励 r_t^{Sym-VCAMP}
5:     由本体 IMU (ω_{xy,t}, n_{xy,t}) 按式 (7)–(9) 计算门控权重 λ_t
6:     合成总奖励 r_t ← λ_t r_t^{task} + (1 - λ_t) r_t^{Sym-VCAMP}
7:   构造联合镜像增强小批量 {(x, c), (M x, M_c c)}，按式 (2) 更新 φ（含 R1 梯度惩罚）
8:   采用 GAE 与 PPO 裁剪目标（含策略镜像损失）更新 π_θ 与 V_ψ
9: end for
输出：兼顾平地自然步态与复杂盲地形抗扰的统一策略 π_θ
```

---

## 4 实验设置

### 4.1 仿真平台、构型与 AMASS/ACCAD 重定向动捕数据集
训练与主评测在 Isaac Sim 5.1.0 与 Isaac Lab 2.3.2 [15] 上开展，对象为 29 自由度 Unitree G1，并行规模 4096 环境，完整训练 3000 迭代（约 2.95 亿仿真步）。参考动作源自公开真人光学动捕大库 AMASS 的 ACCAD 走跑子集 [16]，经 `legged_lab`/GMR 官方 G1 29-DOF 运动学重定向管线（按 G1 1.3 m 身高缩放根部平移，并在关节物理限位内以 30 fps 逐帧对齐双足踝、双手腕与双肩共 6 个关键末端体）转换得到。如图 2 所示，所得数据集共 30 段片段（4703 帧，157.16 s），平面速率覆盖 $0.17\text{–}2.91\text{ m/s}$，其中前进/转弯占 71.6%、后退占 19.7%、慢速侧移仅占 8.7%（$0.17\text{–}0.24\text{ m/s}$）；这种方向与速度分布不均衡直接构成了后文 `VC-AMP` 单侧转向坍缩的物理根源。

![AMASS/ACCAD 重定向 G1 动捕数据集 3D 骨架与统计分布](figures/fig_lafan1_dataset.png)

*图 2　`legged_lab`/GMR 重定向 AMASS（ACCAD 子集）Unitree G1 动捕数据集典型 3D 运动学骨架姿态与经验统计（30 段片段，4703 帧，157.2 s）：上方为 5 段典型片段的纯运动学 3D 骨架回放（蓝色为左侧肢体、暗红为右侧肢体、半透明残影为 $t-0.2\text{ s}$ 前序帧）；下方为 (a) 平面根速度分布及 1.0±0.35 m/s 自然度匹配带（2051 帧）与 (b) 运动模态占比。*

复杂地形阶段（自 1800 迭代平地检查点微调至 3000 迭代）采用 40% 平地、22% 随机碎石、23% 金字塔坡道与 15% 离散路缘的混合分布，配合摩擦系数 $\mu \in [0.20, 1.20]$ 随机化及每 4–7 s 最高 $\pm 1.15\text{ m/s}$ 的三维速度冲量推力，同时将偏航角速度跟踪奖励权重提至 1.8 以保护转向响应。

### 4.2 精简三支柱定量评测协议
所有下肢指标均严格依据经审计的 PhysX BFS 真实双腿关节索引 $(l,r) \in \{(0,1)\text{ 髋俯仰},(3,4)\text{ 髋横滚},(6,7)\text{ 髋偏航},(9,10)\text{ 膝},(13,14)\text{ 踝俯仰},(17,18)\text{ 踝横滚}\}$ 计算（扫描丢弃前 30% 暂态），按三大核心维度组织以保证指标清晰：
1. **双侧对称性**：在 4613 个 4 帧参考窗口及其精确镜像上检验离线判别器偏见；在 11 档速度扫描（$0.50\text{–}3.00\text{ m/s}$，1500 步）上统计双腿扭矩均方根不对称度 `LegAI`：
   $$\mathrm{AI} = \frac{1}{6}\sum_{(l,r)} \frac{|M_l - M_r|}{\frac{1}{2}(M_l + M_r) + \epsilon} \times 100\%, \tag{10}$$
   并评测无 20 s 截断干扰的 34 s 顺/逆时针 360° 连续转向对称偏差与闭合 8 字净偏航残差。
2. **人类自然度与能耗效率**：将 $1.0\text{ m/s}$ 稳态步行与 AMASS/ACCAD 速度匹配帧（$[0.65, 1.35]\text{ m/s}$，2051 帧）比对，主报下肢 12 关节 `KS_leg12`、全身 29 关节 `KS_all29` 及无偏 RBF $\mathrm{MMD}^2$，并辅以无量纲运输能耗 $\mathrm{CoT} = \frac{\sum|\tau_i\dot{q}_i|}{mg\bar{v}}$ 评估能量效率。
3. **盲地形抗扰与跨引擎泛化**：在 6 场景确定性盲地形基准（每场景 24 环境、共 144 环境，20.0 s）评测存活率，含 `Flat-Push`（每 2.0 s 水平 $\pm 1.4\text{ m/s}$、垂向 $\pm 0.7\text{ m/s}$）、`Run-Push`（2.0 m/s 奔跑叠加 $\pm 1.5\text{ m/s}$）、`Ice-Turn`（$\mu=0.18$ 冰面转向叠加 $\pm 0.8\text{ m/s}$）、`Rough`（$\pm 4.5\text{ cm}$）、`Slope`（$11.3^\circ$）与 `Curbs`（$\pm 3.8\text{ cm}$），并开展零样本 Isaac Lab → MuJoCo Sim2Sim 迁移验证。

### 4.3 对照基线设置
所有核心组均在 3000 迭代与零手工对称/防跳惩罚下训练：
- **平地 2×2 消融组**：`AMP-Base`（无对称、无条件）、`Sym-AMP`（仅镜像等变）、`VC-AMP`（仅速度条件）及 `Sym-VCAMP`（两者联合）。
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

表 2、图 3 与图 4 给出了完整 2×2 平地消融结果，清晰验证了两项设计的协同作用：
1. **标准无对称基线全面落后**：`AMP-Base` 在全速段出现显著双腿偏斜（`LegAI = 11.45%`）、高速段速度跟踪失真（$\rho = 0.3714$）、较高能耗（全速均值 $\mathrm{CoT} = 0.786$）与严重单侧漂移（8 字净偏航 $+70.5^\circ$），自然度距离最差（$\mathrm{MMD}^2 = 0.0835$）。
2. **单模块改进各有瓶颈**：仅加速度条件的 `VC-AMP` 在 1800 迭代早期因动捕转向稀疏触发单侧转向坍缩（不对称度 88.7%），至 3000 迭代仍为有条件组中对称最差者（`LegAI = 9.31%`、360° 偏差 11.1%）；仅加镜像对称的 `Sym-AMP` 虽将 `LegAI` 降至 4.26%，但多模态混叠使其 $\mathrm{MMD}^2$ 停留在 0.0473，且后文盲地形零样本存活率仅 32.6%。
3. **联合设计实现协同最优**：`Sym-VCAMP` 取得最优自然度（`KS_leg12 = 0.220`、$\mathrm{MMD}^2 = 0.0280$，较 `AMP-Base` 降 **66.5%**，较单模块降 **40.8%–43.2%**）、最低平地运输能耗（$\mathrm{CoT} = 0.627$，较 `AMP-Base` 降 **20.2%**）、最低 360° 转向偏差（**1.2%**）与 8 字残差（**$-5.6^\circ$**）。在 44 点全向指令探测中，`Sym-VCAMP` 可实现单脚交替后退（跟踪比 0.88–0.93）与原地转向（0.71）；纯侧移受限于 AMASS/ACCAD 侧移参考速率（0.17–0.24 m/s），仅达 0.46–0.59，体现了对抗先验对数据物理支撑的忠实性。

**表 2　平地 3000 迭代完整 2×2 消融实验结果（全组零手工步态惩罚，统一单口径 + BFS 真实双腿）**

| 模型（3000 iter） | 速度条件 | 联合对称 | 速度相关 $\rho$ ↑ | `LegAI` 均值 ↓ | `@1.0 KS_leg12` ↓ | `@1.0 MMD²` ↓ | 34 s 左/右 360° 转角（对称偏差） | 8 字净偏航残差 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base`（基线） | ✗ | ✗ | 0.3714 | 11.45% | 0.326 | 0.0835 | $+484.6^\circ / -443.8^\circ$ (8.8%) | $+70.5^\circ$ |
| `Sym-AMP` | ✗ | ✓ | 0.8941 | **4.26%** | 0.232 | 0.0473 | $+645.4^\circ / -676.5^\circ$ (4.7%) | $+8.2^\circ$ |
| `VC-AMP` | ✓ | ✗ | 0.8679 | 9.31% | 0.256 | 0.0493 | $+719.0^\circ / -643.5^\circ$ (11.1%) | **$+0.4^\circ$** |
| **`Sym-VCAMP`（本文）** | **✓** | **✓** | **0.8952** | 5.91% | **0.220** | **0.0280** | **$+793.3^\circ / -783.7^\circ$ (1.2%)** | $-5.6^\circ$ |

![判别器镜像偏见与双侧对称性严格消融](figures/fig1_symmetry_breakthrough.png)

*图 3　(a) 离线判别器镜像偏见检验；(b) 基于真实 PhysX BFS 关节序的双腿对称性与双侧转向不对称度对比。*

![全速段双腿扭矩不对称度与 1.0 m/s 客观自然度](figures/fig2_sweep_and_naturalness.png)

*图 4　(a) 11 档速度扫描干净档位上的 `LegAI` 曲线；(b) 1.0 m/s 处真实 12 腿关节与真人 AMASS/ACCAD 分布的客观距离。*

---

### 5.2 盲地形与三维强推基准及自适应风格门控消融

表 3 与图 5 汇总了 6 场景盲地形基准（144 环境）与平地自然度保持的完整对照结果：

**表 3　6 场景盲地形与三维强推 20 s 存活率（%）及平地自然度保持对比（含 3 档静态 $\lambda$ 扫描与 3 种子复现，全组 3000 iter）**

| 模型 | 6 场景均值 ↑ | Flat-Push | Run-Push | Ice-Turn ($\mu=0.18$) | Rough ($\pm 4.5\text{ cm}$) | Slope ($11.3^\circ$) | Curbs ($\pm 3.8\text{ cm}$) | 平地 `@1.0 KS_leg12` ↓ | 平地 `@1.0 KS_all29` ↓ | 平地 `@1.0 MMD²` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base`（平地零样本） | 58.3 | 83.3 | 16.7 | 4.2 | 91.7 | 83.3 | 70.8 | 0.326 | 0.322 | 0.0835 |
| `Sym-AMP`（平地零样本） | 32.6 | 29.2 | 25.0 | 0.0 | 33.3 | 58.3 | 50.0 | 0.232 | 0.310 | 0.0473 |
| `VC-AMP`（平地零样本） | 62.5 | 66.7 | 37.5 | 0.0 | 95.8 | 87.5 | 87.5 | 0.256 | **0.243** | 0.0493 |
| `Sym-VCAMP`（平地基线） | 58.3 | 62.5 | 29.2 | 0.0 | 95.8 | 83.3 | 79.2 | **0.220** | 0.260 | **0.0280** |
| `Fixed-λ=0.50`（3-Seed 均值） | $70.8 \pm 1.5$ | **$98.6 \pm 2.0$** | $50.0 \pm 14.8$ | $15.3 \pm 9.9$ | $94.4 \pm 1.9$ | **$98.6 \pm 2.0$** | $68.1 \pm 10.4$ | $0.319 \pm 0.011$ | $0.362 \pm 0.020$ | $0.1106 \pm 0.007$ |
| `Fixed-λ=0.65`（3-Seed 均值） | $81.9 \pm 5.6$ | $95.8 \pm 3.4$ | $66.7 \pm 3.4$ | $47.2 \pm 8.5$ | $97.2 \pm 3.9$ | $97.2 \pm 2.0$ | $87.5 \pm 14.8$ | $0.275 \pm 0.013$ | $0.337 \pm 0.018$ | $0.0911 \pm 0.007$ |
| `Fixed-λ=0.78`（3-Seed 均值） | $82.4 \pm 1.8$ | $91.7 \pm 5.9$ | $63.9 \pm 8.5$ | $52.8 \pm 17.1$ | $95.8 \pm 5.9$ | $97.2 \pm 2.0$ | $93.0 \pm 7.1$ | $0.296 \pm 0.023$ | $0.366 \pm 0.016$ | $0.1028 \pm 0.012$ |
| `Adaptive`（过敏感门控 v1） | **88.9** | 91.7 | **79.2** | **70.8** | **100.0** | 95.8 | 95.8 | 0.349 | 0.380 | 0.1247 |
| `Adaptive Sym-VCAMP`（种子 1） | 84.7 | 100.0 | 70.8 | 41.7 | 95.8 | 100.0 | 100.0 | 0.227 | 0.268 | 0.0709 |
| `Adaptive Sym-VCAMP`（种子 2） | 81.2 | 91.7 | 66.7 | 37.5 | 100.0 | 100.0 | 91.7 | 0.213 | 0.289 | 0.0671 |
| `Adaptive Sym-VCAMP`（种子 3） | 79.9 | 87.5 | 66.7 | 29.2 | 100.0 | 95.8 | 100.0 | 0.243 | 0.305 | 0.0688 |
| **`Adaptive Sym-VCAMP`（Ours, 3-Seed 均值±标准差）** | **$81.9 \pm 2.0$** | $93.1 \pm 5.2$ | **$68.1 \pm 1.9$** | $36.1 \pm 5.2$ | **$98.6 \pm 2.0$** | **$98.6 \pm 2.0$** | **$97.2 \pm 3.9$** | **$0.228 \pm 0.012$** | **$0.287 \pm 0.015$** | **$0.0689 \pm 0.002$** |

![盲地形与三维强推存活率及自然度帕累托前沿](figures/fig4_adaptive_terrain_ablation.png)

*图 5　(a) 6 场景盲地形与三维强推 20 s 存活率对比（全部盲地形组均为 3 随机种子均值±标准差）；(b) 6 场景抗扰存活率与平地 1.0 m/s 客观自然度 `KS_leg12` 的双目标帕累托前沿对比（全部 9 个静态 $\lambda$ 样本均受限于 $\mathrm{KS}_{\mathrm{leg12}}\ge 0.265$ 浅黄区域，本文方法以 $p=0.0010$ 显著突破）。*

1. **全 3 种子静态 $\lambda$ 扫描揭示自然度硬边界与显著性突破**：平地 `Sym-VCAMP` 在盲地形上的零样本存活率仅 58.3%。在相同混合地形与域随机化下，将静态权重由 0.50 扫描至 0.65 与 0.78（每档 3 种子，共 9 组）确可将存活率由 $70.8\%\pm1.5\%$ 提至 $81.9\%\pm5.6\%$ 与 $82.4\%\pm1.8\%$，但**全部 9 个静态权重样本在平地自然度上均受限于硬边界（`KS_leg12` $\ge 0.265$、全身 `KS_all29` $\ge 0.318$、$\mathrm{MMD}^2 \ge 0.0819$）**，因为高静态权重在平地同样压低了风格约束。相比之下，`Adaptive Sym-VCAMP`（3 种子均值）在匹配高存活平台（**$81.9\% \pm 2.0\%$**，较 $\lambda=0.50$ 提升 **+11.1 pp**，Welch $p=0.0045$；与 $\lambda=0.65$ 均值持平但跨种子方差降低 **2.8 倍**；路缘 **$97.2\% \pm 3.9\%$**、碎石与坡道均 **$98.6\%$**、冰面较 $\lambda=0.50$ 提升 **2.4 倍**）的同时，与全部 9 个静态样本在三项自然度指标上实现**零区间重叠**：**`KS_leg12` $= 0.228 \pm 0.012$**（较静态均值降 **17.1%–28.5%**，两两 Welch 检验均 $p \le 0.035$，汇总 $p = 0.0010$）、全身 **`KS_all29` $= 0.287 \pm 0.015$**（两两 $p \le 0.044$，汇总 $p = 0.0053$）与 **$\mathrm{MMD}^2 = 0.0689 \pm 0.0016$**（降幅 **24.4%–37.7%**，汇总 $p = 4.0\times 10^{-5}$），且机械运输能耗（$\mathrm{CoT}=0.809\pm0.028$）低于同等高生存率的静态模型（$\lambda=0.65$: $0.827\pm0.048$；$\lambda=0.78$: $0.899\pm0.034$），证实增益源于“平地休眠、受扰松弛”的在线解耦而非平均任务权重升高。
2. **门控死区校准敏感性与 3 种子复现性**：过敏感门控（`Sens.`）因平地足地接触冲击频繁误触发，导致自然度崩塌（`KS_leg12 = 0.349`）且 34 s 连续转向几乎丧失（$+55.3^\circ / -42.6^\circ$）；校准死区后，不仅将 `KS_leg12` 改善 **34.7%**，且 34 s 转向恢复 5–10 倍（全程零摔倒）。三个独立随机种子在 6 场景存活率（79.9%–84.7%）、平地 `KS_leg12`（0.213–0.243）与 $\mathrm{MMD}^2$（0.0671–0.0709）上方差均较小，具备稳定的统计复现性。

---

### 5.3 跨物理引擎零样本 Sim2Sim 迁移验证（Isaac Lab → MuJoCo）

为验证策略不依赖于 PhysX 特定接触求解器，将训练权重**零微调、零改 PD 增益**直接部署至 Unitree G1 MuJoCo 模型（`scene_29dof.xml`，精确对齐关节序与 495 维观测），在步行、转向、多档侧推及 $\mu=0.15$ 极滑冰面上开展零样本评测（表 4、图 6 与图 7）。

**表 4　Isaac Lab（PhysX）→ MuJoCo 零样本跨物理引擎 Sim2Sim 迁移评测结果（全 16 模型，盲地形组均为 3 种子统计）**

| 模型（零样本直迁 MuJoCo） | 20 s 步行速度 MAE ↓ | `LegAI` ↓ | MuJoCo `KS_leg12` ↓ | 20 s 左/右转角 | $\pm 1.2\text{ m/s}$ 侧推存活率 ↑ | $\pm 1.8\text{ m/s}$ 极限推存活率 ↑ | $\mu=0.15$ 极滑冰面+推 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AMP-Base`（平地无对称） | 0.113 m/s | 16.74% | 0.297 | $+207.2^\circ / -236.2^\circ$ | **100.0%** | 60.0% (14.6 s) | 50.0% (13.2 s) |
| `Sym-AMP`（平地仅对称） | 0.054 m/s | 2.45% | 0.297 | $+357.0^\circ / -355.0^\circ$ | 40.0% | 30.0% (9.6 s) | 70.0% (16.6 s) |
| `VC-AMP`（平地仅条件） | **0.047 m/s** | 5.68% | 0.331 | $+377.5^\circ / -365.5^\circ$ | 60.0% | 50.0% (11.6 s) | 80.0% (18.4 s) |
| `Sym-VCAMP`（平地基线） | 0.075 m/s | 5.02% | **0.279** | **$+392.2^\circ / -391.8^\circ$** | 40.0% | 30.0% (8.5 s) | **100.0%** |
| `Fixed-λ=0.50`（3-Seed 均值） | $0.295 \pm 0.021$ | $2.77 \pm 1.04\%$ | $0.388 \pm 0.020$ | $+229.8^\circ / -233.3^\circ$ | $96.7 \pm 4.7\%$ | $86.7 \pm 4.7\%$ | **100.0%** |
| `Fixed-λ=0.65`（3-Seed 均值） | $0.153 \pm 0.098$ | **$2.28 \pm 0.20\%$** | $0.349 \pm 0.021$ | $+161.9^\circ / -117.3^\circ$ | **100.0%** | **$90.0 \pm 8.2\%$** | **100.0%** |
| `Fixed-λ=0.78`（3-Seed 均值） | $0.085 \pm 0.042$ | $5.27 \pm 1.21\%$ | $0.370 \pm 0.020$ | $+93.6^\circ / -124.1^\circ$ | **100.0%** | $73.3 \pm 4.7\%$ | **100.0%** |
| `Adaptive Sym-VCAMP`（种子 1） | 0.076 m/s | 2.38% | 0.303 | $+131.7^\circ / -133.7^\circ$ | **100.0%** | 90.0% (18.3 s) | **100.0%** |
| `Adaptive Sym-VCAMP`（种子 2） | 0.068 m/s | 1.89% | 0.280 | $+120.9^\circ / -234.8^\circ$ | **100.0%** | 80.0% (16.5 s) | **100.0%** |
| `Adaptive Sym-VCAMP`（种子 3） | 0.074 m/s | 3.94% | 0.309 | $+153.6^\circ / -116.9^\circ$ | **100.0%** | 80.0% (16.6 s) | **100.0%** |
| **`Adaptive Sym-VCAMP`（Ours, 3-Seed 均值±标准差）** | **$0.073 \pm 0.003$** | $2.74 \pm 0.87\%$ | **$0.297 \pm 0.012$** | $+135.4^\circ / -161.8^\circ$ | **`100.0%`** | $83.3 \pm 4.7\%$ | **`100.0%`** |

![Isaac Lab 至 MuJoCo 零样本跨引擎迁移侧推恢复序列](figures/fig5_mujoco_sim2sim_showcase.png)

*图 6　`Adaptive Sym-VCAMP` 零样本直迁 MuJoCo 后的 20 s 连续步行与 5 次交替 $\pm 1.40\text{ m/s}$ 侧推恢复序列。*

![MuJoCo 零样本推力强度、8 方向极坐标抗扰与全身 29 自由度自然度对比](figures/fig6_mujoco_push_curves.png)

*图 7　MuJoCo 零样本扩展压力测试：(a) $0.6\text{–}2.1\text{ m/s}$ 侧推强度衰减曲线；(b) $1.5\text{ m/s}$ 全向 8 方向抗推极坐标雷达图；(c) 下肢 12-DOF、上肢 17-DOF 与全身 29-DOF 客观真人自然度（`KS` 越低越佳）。*

跨引擎结果与 Isaac Lab 结论高度一致：（1）`AMP-Base` 在 MuJoCo 仍存在严重跛行（`LegAI = 16.74%`）与冰面失稳（50.0%），而 `Sym-VCAMP` 保持最优自然度（0.279）与 0.10% 转向对称偏差；（2）全部 9 个静态权重样本在 MuJoCo 中的自然度均被锁死在 `KS_leg12` $\in [0.324, 0.410]$（三档均值 $0.349\text{–}0.388$），且平地速度跟踪误差大或跨种子波动剧烈（$\lambda=0.50$: $0.295\pm0.021\text{ m/s}$；$\lambda=0.65$: $0.153\pm0.098\text{ m/s}$），而 **`Adaptive Sym-VCAMP`（3 种子）** 在保持 100.0%（$\pm 1.2\text{ m/s}$ 推与 $\mu=0.15$ 冰面）及 $83.3\% \pm 4.7\%$（$\pm 1.8\text{ m/s}$ 推，领先 $\lambda=0.78$ 达 $+10.0$ pp）存活率的同时，取得全地形组最低且最稳的速度误差（**$0.073\pm0.003\text{ m/s}$**），并将跨引擎 `KS_leg12` 改善至 **$0.297 \pm 0.012$**（较静态权重降 14.9%–23.5%，与全部 9 个静态样本零重叠，汇总 Welch $p = 0.00093$）；（3）在扩展推力与全身自然度测试中（图 7），本文方法在 $\pm 2.1\text{ m/s}$ 极限侧推下存活率达 **81.3%**（领先 `Fixed-λ` 31.3 pp），在 8 个推力方向上形成饱满外包络，并将全身 29-DOF 自然度由 0.517 改善至 **0.362**（降幅 30.0%，上肢 `KS_upper17` 由 0.592 降至 0.414），证实了策略的跨引擎泛化与全身自然度保护能力。

---

## 6 讨论与局限性

尽管 Adaptive Sym-VCAMP 在盲地形抗扰与平地自然度之间实现了良好的帕累托权衡，本研究仍存在三项边界与后续改进方向：
1. **持续高速转向与扰动门控的动态耦合**：实验表明，`Adaptive Sym-VCAMP` 虽较过敏感门控大幅恢复了 360° 转向能力且全程零摔倒，但其 34 s 连续转弯速率仍低于平地基线（$\pm 789^\circ$）与固定权重对照。其物理根源在于，人形机器人在持续大角速度转弯时会伴随自然的向心倾斜与躯干横滚/俯仰耦合角速度，略微触及门控死区。后续可在式 (7) 中引入由指令角速度 $\omega_z^{\text{cmd}}$ 预测的名义离心倾角前馈补偿，仅对残差扰动角速度触发风格松弛，以实现高速敏捷转向与抗扰门控的彻底解耦。
2. **实体机 Sim2Real 部署验证**：本文已完成 Isaac Sim / PhysX 至 MuJoCo 的零样本跨物理引擎迁移验证，证实了策略对接触求解器与动力学差异的鲁棒性，但尚未在 Unitree G1 实体机上开展真机实验。后续部署需引入执行器通信延迟、关节静摩擦与电机热限幅建模，并检验本体扰动门控在真实 IMU 噪声下的响应稳定性。
3. **平地基线的多种子扩展**：本文已对全部 4 组盲地形主方法（`Fixed-λ` $\in \{0.50, 0.65, 0.78\}$ 与 `Adaptive Sym-VCAMP`）完成完整 3 组独立随机种子复现及 Welch 双侧 $t$ 检验（覆盖 Isaac Lab 与 MuJoCo 双引擎共 12 组地形模型），后续将平地 2×2 消融基线同步扩展至 3 种子可进一步完善全篇统计覆盖。

---

## 7 结论

本文提出了 Adaptive Sym-VCAMP 统一盲态人形运动控制框架。通过剔除机身速度捷径并在状态–指令联合空间施加精确 $\mathbb{Z}_2$ 镜像等变约束，`Sym-VCAMP` 在零手工对称/防跳惩罚下消除了判别器 −14.5% 的镜像偏见，将平地 1.0 m/s 真人分布距离降至 `KS_leg12 = 0.220`、$\mathrm{MMD}^2 = 0.0280$（较 `AMP-Base` 降 66.5%）及 1.2% 偏差的 360° 对称转向；进一步结合局部高度不变性与死区校准型本体扰动感知门控，`Adaptive Sym-VCAMP`（3 种子）在 6 场景盲地形基准上实现 $81.9\% \pm 2.0\%$ 存活率（路缘 97.2%、冰面提升 2.4 倍），并在 Isaac Lab（$p=0.0010$）与零样本 MuJoCo（$p=0.00093$）双引擎中均以零区间重叠的显著优势突破全部 3 种子静态权重 $\lambda \in \{0.50, 0.65, 0.78\}$ 的平地自然度下限（`KS_leg12 = 0.228` / `0.297`，$\mathrm{MMD}^2$ 降 24.4%–37.7%），为兼具自然步态与盲地形强抗扰的人形控制器提供了简洁有效的方案。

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
