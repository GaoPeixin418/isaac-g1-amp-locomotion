#!/usr/bin/env python3
"""
B-Omni V1 补丁（全部由环境变量 AMP_OMNI_V1=1 门控，默认 0 完全兼容旧实验）：
1. deepmimic/mdp/observations.py: 新增 ref_root_lin_vel_b
2. amp/mdp/omni_command.py: 新增 OmniVelocityCommand（50%常规全向 + 15%纯侧移 + 15%纯后退 + 15%原地转 + 5%站立）
3. g1_amp_env_cfg.py: AMP_OMNI_V1=1 时：
   - disc / disc_demo 加入 base_lin_vel (3) + key_body_pos_b (18)，总维度 61 -> 82
   - 启用 OmniVelocityCommand，扩宽指令范围 (-1.0~3.0, -0.8~0.8, -1.2~1.2)，rel_heading_envs=0.3
   - 提升 side_step / backward 参考动作权重至 2.5
4. rsl_rl/modules/amp_symmetry.py: 同时支持 61 维与 82 维的精确左右镜像变换
"""
from pathlib import Path

DM_OBS = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/deepmimic/mdp/observations.py")
AMP_MDP_INIT = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/mdp/__init__.py")
OMNI_CMD_PY = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/mdp/omni_command.py")
G1_CFG = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/g1_amp_env_cfg.py")
AMP_SYM = Path("/data/rsl_rl/rsl_rl/modules/amp_symmetry.py")


OMNI_CMD_CODE = '''from __future__ import annotations

import torch
from collections.abc import Sequence
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class OmniVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand with explicit pure-mode sampling on the vx=0 hyperplane.

    Mode probabilities on each resample:
      - 50% standard mixed omnidirectional command (from UniformVelocityCommand)
      - 15% pure lateral sidestep: vx=0, vy in [-0.8, 0.8] (|vy|>=0.2), wz=0
      - 15% pure backward walk:    vx in [-1.0, -0.2], vy=0, wz=0
      - 15% pure in-place turn:    vx=0, vy=0, wz in [-1.2, 1.2] (|wz|>=0.3)
      -  5% stand still:           vx=0, vy=0, wz=0
    """

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        r = torch.rand(n, device=self.device)

        # 1) Pure lateral sidestep: [0.50, 0.65)
        m_side = (r >= 0.50) & (r < 0.65)
        if m_side.any():
            ids = env_ids[m_side]
            k = len(ids)
            mag = torch.empty(k, device=self.device).uniform_(0.2, 0.8)
            sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[ids, 0] = 0.0
            self.vel_command_b[ids, 1] = mag * sgn
            self.vel_command_b[ids, 2] = 0.0
            self.is_heading_env[ids] = False
            self.is_standing_env[ids] = False

        # 2) Pure backward: [0.65, 0.80)
        m_back = (r >= 0.65) & (r < 0.80)
        if m_back.any():
            ids = env_ids[m_back]
            k = len(ids)
            self.vel_command_b[ids, 0] = torch.empty(k, device=self.device).uniform_(-1.0, -0.2)
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = 0.0
            self.is_heading_env[ids] = False
            self.is_standing_env[ids] = False

        # 3) Pure in-place turn: [0.80, 0.95)
        m_turn = (r >= 0.80) & (r < 0.95)
        if m_turn.any():
            ids = env_ids[m_turn]
            k = len(ids)
            mag = torch.empty(k, device=self.device).uniform_(0.3, 1.2)
            sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[ids, 0] = 0.0
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = mag * sgn
            self.is_heading_env[ids] = False
            self.is_standing_env[ids] = False

        # 4) Stand still: [0.95, 1.00)
        m_stand = r >= 0.95
        if m_stand.any():
            ids = env_ids[m_stand]
            self.vel_command_b[ids, :] = 0.0
            self.is_heading_env[ids] = False
            self.is_standing_env[ids] = True


@configclass
class OmniVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = OmniVelocityCommand
'''


AMP_SYM_CODE = '''from __future__ import annotations

import os
import torch

# Unitree G1 29-DOF Lab joint order (exact match with legged_lab/tasks/locomotion/amp/mdp/symmetry/g1.py)
_LEFT_IDX = [0, 3, 6, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27]
_RIGHT_IDX = [1, 4, 7, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
_ROLL_IDX = [3, 4, 15, 16, 17, 18, 23, 24]
_YAW_IDX = [6, 7, 19, 20, 27, 28]
_WAIST_FLIP = [2, 5]  # waist_yaw_joint, waist_roll_joint


def is_disc_symmetry_enabled() -> bool:
    return os.environ.get("AMP_DISC_SYMMETRY", "0").strip().lower() in ("1", "true", "yes", "on")


def _mirror_g1_29dof_joints(j: torch.Tensor) -> torch.Tensor:
    out = j.clone()
    out[..., _LEFT_IDX] = j[..., _RIGHT_IDX]
    out[..., _RIGHT_IDX] = j[..., _LEFT_IDX]
    out[..., _ROLL_IDX] *= -1.0
    out[..., _YAW_IDX] *= -1.0
    out[..., _WAIST_FLIP] *= -1.0
    return out


def _mirror_g1_key_body_pos(kb: torch.Tensor) -> torch.Tensor:
    # 6 key bodies in 3 L/R pairs: (L_ank, R_ank), (L_wrist, R_wrist), (L_shldr, R_shldr) -> 18 dims
    out = kb.clone()
    for i in range(3):
        l = (2 * i) * 3
        r = (2 * i + 1) * 3
        out[..., l : l + 3] = kb[..., r : r + 3]
        out[..., r : r + 3] = kb[..., l : l + 3]
        out[..., l + 1] *= -1.0
        out[..., r + 1] *= -1.0
    return out


def mirror_g1_disc_obs(disc_obs: torch.Tensor) -> torch.Tensor:
    """Apply exact left-right mirror symmetry to G1 AMP discriminator obs.

    Supports:
      - dim == 61: [base_ang_vel(3), joint_pos(29), joint_vel(29)]
      - dim == 82: [base_lin_vel(3), base_ang_vel(3), joint_pos(29), joint_vel(29), key_body_pos_b(18)]
    """
    d = disc_obs.shape[-1]
    out = disc_obs.clone()
    if d == 61:
        out[..., 0] *= -1.0
        out[..., 2] *= -1.0
        out[..., 3:32] = _mirror_g1_29dof_joints(disc_obs[..., 3:32])
        out[..., 32:61] = _mirror_g1_29dof_joints(disc_obs[..., 32:61])
        return out
    elif d == 82:
        # base_lin_vel: (vx, vy, vz) -> (vx, -vy, vz)
        out[..., 1] *= -1.0
        # base_ang_vel: (wx, wy, wz) -> (-wx, wy, -wz)
        out[..., 3] *= -1.0
        out[..., 5] *= -1.0
        # joint_pos & joint_vel
        out[..., 6:35] = _mirror_g1_29dof_joints(disc_obs[..., 6:35])
        out[..., 35:64] = _mirror_g1_29dof_joints(disc_obs[..., 35:64])
        # key_body_pos_b (18)
        out[..., 64:82] = _mirror_g1_key_body_pos(disc_obs[..., 64:82])
        return out
    else:
        raise ValueError(f"mirror_g1_disc_obs expects last dim 61 or 82, got {d}")
'''


def patch_dm_obs():
    src = DM_OBS.read_text(encoding="utf-8")
    if "def ref_root_lin_vel_b" in src:
        print("ref_root_lin_vel_b already exists")
        return
    anchor = "def ref_root_ang_vel_b("
    add = '''def ref_root_lin_vel_b(
    env: ManagerBasedAnimationEnv,
    animation: str,
    flatten_steps_dim: bool = True,
) -> torch.Tensor:
    animation_term: AnimationTerm = env.animation_manager.get_term(animation)
    num_envs = env.num_envs

    ref_root_vel_w = animation_term.get_root_vel_w()  # shape: (num_envs, num_steps, 3)
    ref_root_quat = animation_term.get_root_quat()  # shape: (num_envs, num_steps, 4)
    ref_root_lin_vel = math_utils.quat_apply_inverse(ref_root_quat, ref_root_vel_w)

    if flatten_steps_dim:
        return ref_root_lin_vel.reshape(num_envs, -1)
    else:
        return ref_root_lin_vel


'''
    assert anchor in src, "anchor not found in deepmimic observations.py"
    src = src.replace(anchor, add + anchor, 1)
    DM_OBS.write_text(src, encoding="utf-8")
    print("added ref_root_lin_vel_b to deepmimic/mdp/observations.py")


def patch_g1_cfg():
    src = G1_CFG.read_text(encoding="utf-8")
    if "AMP_OMNI_V1" in src:
        print("g1_amp_env_cfg.py already has AMP_OMNI_V1")
        return

    # Add ObsTerm import if needed
    if "from isaaclab.managers import ObservationTermCfg as ObsTerm" not in src:
        src = src.replace(
            "from isaaclab.managers import RewardTermCfg as RewTerm",
            "from isaaclab.managers import RewardTermCfg as RewTerm\nfrom isaaclab.managers import ObservationTermCfg as ObsTerm",
            1,
        )

    anchor = "        self.terminations.base_contact = None"
    omni_block = '''        self.terminations.base_contact = None

        # [PATCHED-B-OMNI-V1] 环境变量门控：判别器加 base_lin_vel + key_body_pos_b (61->82维) + 全向指令采样
        if os.environ.get("AMP_OMNI_V1", "0").strip().lower() in ("1", "true", "yes", "on"):
            from legged_lab.tasks.locomotion.amp.mdp.omni_command import OmniVelocityCommandCfg
            from isaaclab.utils import configclass as _cfgcls
            from isaaclab.managers import ObservationGroupCfg as _ObsGroup

            # 1) Rebuild disc & disc_demo with exact order:
            #    [base_lin_vel(3), base_ang_vel(3), joint_pos(29), joint_vel(29), key_body_pos_b(18)] = 82 dims
            @_cfgcls
            class _OmniDiscCfg(_ObsGroup):
                base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
                base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
                joint_pos = ObsTerm(func=mdp.joint_pos)
                joint_vel = ObsTerm(func=mdp.joint_vel)
                key_body_pos_b = ObsTerm(
                    func=mdp.key_body_pos_b,
                    params={"asset_cfg": SceneEntityCfg(name="robot", body_names=KEY_BODY_NAMES, preserve_order=True)},
                )
                def __post_init__(self):
                    self.enable_corruption = False
                    self.concatenate_terms = True
                    self.concatenate_dim = -1
                    self.history_length = AMP_NUM_STEPS
                    self.flatten_history_dim = False

            @_cfgcls
            class _OmniDiscDemoCfg(_ObsGroup):
                ref_root_lin_vel_b = ObsTerm(
                    func=mdp.ref_root_lin_vel_b,
                    params={"animation": ANIMATION_TERM_NAME, "flatten_steps_dim": False},
                )
                ref_root_ang_vel_b = ObsTerm(
                    func=mdp.ref_root_ang_vel_b,
                    params={"animation": ANIMATION_TERM_NAME, "flatten_steps_dim": False},
                )
                ref_joint_pos = ObsTerm(
                    func=mdp.ref_joint_pos,
                    params={"animation": ANIMATION_TERM_NAME, "flatten_steps_dim": False},
                )
                ref_joint_vel = ObsTerm(
                    func=mdp.ref_joint_vel,
                    params={"animation": ANIMATION_TERM_NAME, "flatten_steps_dim": False},
                )
                ref_key_body_pos_b = ObsTerm(
                    func=mdp.ref_key_body_pos_b,
                    params={"animation": ANIMATION_TERM_NAME, "flatten_steps_dim": False},
                )
                def __post_init__(self):
                    self.enable_corruption = False
                    self.concatenate_terms = True
                    self.concatenate_dim = -1

            self.observations.disc = _OmniDiscCfg()
            self.observations.disc_demo = _OmniDiscDemoCfg()

            # 2) Upweight sidestep & backward reference clips
            for k in list(self.motion_data.motion_dataset.motion_data_weights.keys()):
                kl = k.lower()
                if "side_step" in kl or "back" in kl:
                    self.motion_data.motion_dataset.motion_data_weights[k] = 2.5

            # 3) Explicit omnidirectional command sampling (covering vx=0 hyperplane)
            self.commands.base_velocity = OmniVelocityCommandCfg(
                asset_name="robot",
                resampling_time_range=(6.0, 10.0),
                rel_standing_envs=0.05,
                rel_heading_envs=0.3,
                heading_command=True,
                heading_control_stiffness=0.5,
                debug_vis=True,
                ranges=OmniVelocityCommandCfg.Ranges(
                    lin_vel_x=(-1.0, 3.0),
                    lin_vel_y=(-0.8, 0.8),
                    ang_vel_z=(-1.2, 1.2),
                    heading=(-math.pi, math.pi),
                ),
            )
            print("[B-OMNI-V1] ENABLED: disc 61->82 (lin_vel+key_body), OmniVelocityCommand, sidestep/back weight=2.5")'''

    assert anchor in src, "terminations anchor not found in g1_amp_env_cfg.py"
    src = src.replace(anchor, omni_block, 1)
    G1_CFG.write_text(src, encoding="utf-8")
    print("patched g1_amp_env_cfg.py with AMP_OMNI_V1")


def run_unit_test():
    import os, sys
    sys.path.insert(0, "/data/rsl_rl")
    import torch
    from rsl_rl.modules.amp_symmetry import mirror_g1_disc_obs
    from rsl_rl.modules.amp import AMPDiscriminator, LossType

    torch.manual_seed(0)
    for dim in (61, 82):
        x = torch.randn(16, 4, dim)
        xm = mirror_g1_disc_obs(x)
        xmm = mirror_g1_disc_obs(xm)
        assert (x - xmm).abs().max().item() == 0.0, f"involution failed for dim={dim}"
        os.environ["AMP_DISC_SYMMETRY"] = "1"
        os.environ["AMP_STYLE_SCALE"] = "1.5"
        disc = AMPDiscriminator(
            disc_obs_dim=dim, disc_obs_steps=4,
            obs_groups={"discriminator": ["disc"], "discriminator_demonstration": ["disc_demo"]},
            loss_type=LossType.LSGAN, hidden_dims=[64, 32], activation="elu",
            style_reward_scale=2.0, task_style_lerp=0.5, device="cpu",
        )
        disc.update_normalization(torch.cat([x, xm], dim=0))
        r1, _ = disc.predict_style_reward(x, dt=0.02)
        r2, _ = disc.predict_style_reward(xm, dt=0.02)
        err = (r1 - r2).abs().max().item()
        assert err < 1e-6, f"reward invariance failed for dim={dim}: {err}"
        print(f"UNIT TEST dim={dim} PASSED! rew_err={err:.1e}")


if __name__ == "__main__":
    OMNI_CMD_PY.write_text(OMNI_CMD_CODE, encoding="utf-8")
    print("wrote", OMNI_CMD_PY)
    AMP_SYM.write_text(AMP_SYM_CODE, encoding="utf-8")
    print("updated", AMP_SYM)
    patch_dm_obs()
    patch_g1_cfg()
    run_unit_test()
