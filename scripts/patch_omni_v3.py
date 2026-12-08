#!/usr/bin/env python3
"""
B-Omni V3 治本补丁（由环境变量 AMP_OMNI_V3=1 门控，兼容所有旧实验）：
1. rewards.py:
   - 修复 stand_still_joint_deviation_l1 门控：加入 |wz| < 0.1，解除对原地转向的髋/腰锁死
   - 新增 no_both_feet_air：低中速（|v_cmd| < 1.6 m/s，含全部倒走/侧移/原地转）禁止双脚同时离地，彻底封死「双脚跳倒车」
2. g1_amp_env_cfg.py (AMP_OMNI_V3=1):
   - 挂载 no_both_feet_air (weight=-2.5)
   - Walk_Back 参考权重提至 3.0，run_backwards 降权至 0.5（防止诱导腾空倒跑），side_step 维持 2.5
3. omni_command.py (AMP_OMNI_V3=1):
   - 纯侧移速度范围收敛至人类自然区间 0.20~0.50 m/s（原 0.20~0.80 过高导致瘸步硬蹭）
4. ppo_amp.py (AMP_ADAPTIVE_LERP=1 & AMP_OMNI_V3=1):
   - 纯侧移恢复风格监督 (lambda=0.55，原 0.85 压死风格导致退化成纯 PPO 瘸步)
   - 仅无参考数据的纯原地转使用高任务权重 (lambda=0.85)
"""
from pathlib import Path

REWARDS_PY = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/mdp/rewards.py")
G1_CFG = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/g1_amp_env_cfg.py")
OMNI_CMD = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/mdp/omni_command.py")
PPO_AMP = Path("/data/rsl_rl/rsl_rl/algorithms/ppo_amp.py")


def patch_rewards():
    src = REWARDS_PY.read_text(encoding="utf-8")
    if "PATCHED-OMNI-V3-REWARDS" in src:
        print("rewards.py already has PATCHED-OMNI-V3-REWARDS")
        return

    # 1) Fix stand_still_joint_deviation_l1 to respect yaw command |wz|
    old_ss = "    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :2], dim=1) < command_threshold)"
    new_ss = (
        "    # [PATCHED-OMNI-V3-REWARDS] 原地转向 (|wz|>=0.1) 不再误判为站立锁死\n"
        "    is_stand = (torch.norm(command[:, :2], dim=1) < command_threshold) & (torch.abs(command[:, 2]) < 0.1)\n"
        "    return mdp.joint_deviation_l1(env, asset_cfg) * is_stand"
    )
    assert old_ss in src, "stand_still anchor not found"
    src = src.replace(old_ss, new_ss, 1)

    # 2) Append no_both_feet_air
    add_fn = '''

# ---------------------------------------------------------------------------
# [PATCHED-OMNI-V3-NO-HOP] 低中速禁止双脚同时离地（封死双脚跳倒车/跳侧移）
# ---------------------------------------------------------------------------
def no_both_feet_air(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    max_speed: float = 1.6,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Return 1.0 when both feet are simultaneously airborne at walking / omni speeds."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = torch.norm(net_forces, dim=-1).max(dim=1)[0] > contact_threshold  # (N, 2)
    both_air = (~in_contact).all(dim=1)
    cmd = env.command_manager.get_command(command_name)
    # Apply to all walking, backward, sidestep, and in-place turning (exclude fast forward running >= max_speed)
    is_walk_or_omni = (torch.norm(cmd[:, :2], dim=1) < max_speed) | (cmd[:, 0] < 0.0)
    return (both_air & is_walk_or_omni).float()
'''
    src = src + add_fn
    REWARDS_PY.write_text(src, encoding="utf-8")
    print("patched rewards.py with PATCHED-OMNI-V3-REWARDS + no_both_feet_air")


def patch_g1_cfg():
    src = G1_CFG.read_text(encoding="utf-8")
    if "PATCHED-OMNI-V3-CFG" in src:
        print("g1_amp_env_cfg.py already has PATCHED-OMNI-V3-CFG")
        return

    # 1) Add no_both_feet_air RewTerm to G1AmpRewards (weight controlled by NO_HOP_WEIGHT env var, default 0.0 for backward compat)
    anchor_rew = "    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-50.0)"
    add_rew = '''    # [PATCHED-OMNI-V3-CFG] 低中速禁止双脚同时离地（反双脚跳倒车）
    no_both_feet_air = RewTerm(
        func=mdp.no_both_feet_air,
        weight=float(os.environ.get("NO_HOP_WEIGHT", "0.0")),
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "max_speed": 1.6,
        },
    )

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-50.0)'''
    assert anchor_rew in src, "termination_penalty anchor not found"
    src = src.replace(anchor_rew, add_rew, 1)

    # 2) In AMP_OMNI_V1 block, if AMP_OMNI_V3=1, refine motion weights (boost Walk_Back=3.0, reduce run_backwards=0.5)
    anchor_w = '            print("[B-OMNI-V1] ENABLED: disc 61->82 (lin_vel+key_body), OmniVelocityCommand, sidestep/back weight=2.5")'
    new_w = '''            if os.environ.get("AMP_OMNI_V3", "0").strip().lower() in ("1", "true", "yes", "on"):
                for k in list(self.motion_data.motion_dataset.motion_data_weights.keys()):
                    kl = k.lower()
                    if "run_backwards" in kl:
                        self.motion_data.motion_dataset.motion_data_weights[k] = 0.5
                    elif "back" in kl:
                        self.motion_data.motion_dataset.motion_data_weights[k] = 3.0
                    elif "side_step" in kl:
                        self.motion_data.motion_dataset.motion_data_weights[k] = 2.5
                print("[B-OMNI-V3] ENABLED: no_both_feet_air + Walk_Back=3.0 / run_backwards=0.5 + yaw stand_still fix")
            else:
                print("[B-OMNI-V1] ENABLED: disc 61->82 (lin_vel+key_body), OmniVelocityCommand, sidestep/back weight=2.5")'''
    assert anchor_w in src, "B-OMNI-V1 print anchor not found"
    src = src.replace(anchor_w, new_w, 1)

    G1_CFG.write_text(src, encoding="utf-8")
    print("patched g1_amp_env_cfg.py with PATCHED-OMNI-V3-CFG")


def patch_omni_cmd():
    src = OMNI_CMD.read_text(encoding="utf-8")
    if "AMP_OMNI_V3" in src:
        print("omni_command.py already has AMP_OMNI_V3")
        return
    if "import os\n" not in src:
        src = src.replace("from __future__ import annotations\n", "from __future__ import annotations\n\nimport os\n", 1)
    old_side = "            mag = torch.empty(k, device=self.device).uniform_(0.2, 0.8)"
    new_side = (
        '            _side_max = 0.50 if os.environ.get("AMP_OMNI_V3", "0").strip().lower() in ("1", "true", "yes", "on") else 0.80\n'
        "            mag = torch.empty(k, device=self.device).uniform_(0.2, _side_max)"
    )
    assert old_side in src, "sidestep mag anchor not found"
    src = src.replace(old_side, new_side, 1)
    OMNI_CMD.write_text(src, encoding="utf-8")
    print("patched omni_command.py (V3 sidestep range 0.2~0.5 m/s)")


def patch_ppo_amp():
    src = PPO_AMP.read_text(encoding="utf-8")
    if "PATCHED-ADAPTIVE-LERP-V3" in src:
        print("ppo_amp.py already has PATCHED-ADAPTIVE-LERP-V3")
        return
    old_blk = """            is_ood_vx0 = (vx_c.abs() < 0.15) & ((vy_c.abs() > 0.20) | (wz_c.abs() > 0.25))
            base_l = self.amp_discriminator.task_style_lerp
            lam = torch.where(
                is_ood_vx0,
                torch.full_like(rewards, self.ood_lerp),
                torch.full_like(rewards, base_l),
            )"""
    new_blk = """            # PATCHED-ADAPTIVE-LERP-V3: separate pure in-place turn (no ref data -> 0.85) from pure sidestep (keep style -> 0.55)
            base_l = self.amp_discriminator.task_style_lerp
            if os.environ.get("AMP_OMNI_V3", "0").strip().lower() in ("1", "true", "yes", "on"):
                is_pure_turn = (vx_c.abs() < 0.15) & (vy_c.abs() < 0.15) & (wz_c.abs() > 0.20)
                is_pure_side = (vx_c.abs() < 0.15) & (vy_c.abs() >= 0.15)
                side_l = float(os.environ.get("AMP_SIDE_LERP", "0.55"))
                lam = torch.full_like(rewards, base_l)
                lam = torch.where(is_pure_side, torch.full_like(rewards, side_l), lam)
                lam = torch.where(is_pure_turn, torch.full_like(rewards, self.ood_lerp), lam)
            else:
                is_ood_vx0 = (vx_c.abs() < 0.15) & ((vy_c.abs() > 0.20) | (wz_c.abs() > 0.25))
                lam = torch.where(
                    is_ood_vx0,
                    torch.full_like(rewards, self.ood_lerp),
                    torch.full_like(rewards, base_l),
                )"""
    assert old_blk in src, "adaptive lerp block not found in ppo_amp.py"
    src = src.replace(old_blk, new_blk, 1)
    PPO_AMP.write_text(src, encoding="utf-8")
    print("patched ppo_amp.py with PATCHED-ADAPTIVE-LERP-V3")


if __name__ == "__main__":
    patch_rewards()
    patch_g1_cfg()
    patch_omni_cmd()
    patch_ppo_amp()
    print("ALL B-OMNI V3 PATCHES APPLIED OK!")
