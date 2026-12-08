#!/usr/bin/env python3
"""
Sym-CAMP (Symmetry-Equivariant Command-Conditioned AMP) 补丁
由环境变量 AMP_SYMCAMP=1 门控（默认 0 完全兼容所有旧实验）：

核心思想（零信息泄露、零手写对称/反跳补丁）：
1. 条件判别器 D(x, c) 输入 82 维 = [c(3), base_ang_vel(3), joint_pos(29), joint_vel(29), key_body_pos_b(18)]
   - 策略样本条件 c = 外部速度指令 (cmd_vx, cmd_vy, cmd_wz)
   - 参考样本条件 c = 人类参考动作的机身速度 (ref_vx, ref_vy, ref_wz)
   - 注意：动作状态 x 不含 base_lin_vel_xy，杜绝判别器靠 |c_xy - v_xy| 信息泄露作弊，
     迫使判别器真正学习「在速度条件 c 下，什么样的关节运动与足端轨迹像人类」。
2. 联合左右镜像群作用 g.(c, x)：
   - c: (vx, vy, wz) -> (vx, -vy, -wz)
   - base_ang_vel: (wx, wy, wz) -> (-wx, wy, -wz)
   - joint_pos / joint_vel: 左右互换 + roll/yaw/waist 取反
   - key_body_pos_b: 3 对左右互换 + y 取反
   训练时 2x 联合镜像增强，推理时 r_style(x, c) = 0.5*(r(x, c) + r(g.x, g.c)) 严格不变。
3. 配合 OmniVelocityCommand 全向采样（侧移 0.2~0.5 m/s）+ Walk_Back 提纯，
   不加任何手写 leg_work_asymmetry / no_both_feet_air / adaptive_lerp 补丁！
"""
from pathlib import Path

DM_OBS = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/deepmimic/mdp/observations.py")
G1_CFG = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/g1_amp_env_cfg.py")
AMP_SYM = Path("/data/rsl_rl/rsl_rl/modules/amp_symmetry.py")


def patch_dm_obs():
    src = DM_OBS.read_text(encoding="utf-8")
    if "def ref_vel_cmd_b" in src:
        print("ref_vel_cmd_b already exists")
        return
    anchor = "def ref_root_lin_vel_b("
    add = '''def ref_vel_cmd_b(
    env: ManagerBasedAnimationEnv,
    animation: str,
    flatten_steps_dim: bool = True,
) -> torch.Tensor:
    """Reference motion's body-frame velocity condition [ref_vx, ref_vy, ref_wz]."""
    animation_term: AnimationTerm = env.animation_manager.get_term(animation)
    num_envs = env.num_envs
    ref_root_quat = animation_term.get_root_quat()
    ref_lin_b = math_utils.quat_apply_inverse(ref_root_quat, animation_term.get_root_vel_w())
    ref_ang_b = math_utils.quat_apply_inverse(ref_root_quat, animation_term.get_root_ang_vel_w())
    ref_cmd = torch.cat([ref_lin_b[..., :2], ref_ang_b[..., 2:3]], dim=-1)  # (N, steps, 3)
    if flatten_steps_dim:
        return ref_cmd.reshape(num_envs, -1)
    return ref_cmd


'''
    assert anchor in src, "ref_root_lin_vel_b anchor not found"
    src = src.replace(anchor, add + anchor, 1)
    DM_OBS.write_text(src, encoding="utf-8")
    print("added ref_vel_cmd_b to deepmimic/mdp/observations.py")


def patch_amp_sym():
    src = AMP_SYM.read_text(encoding="utf-8")
    if "AMP_SYMCAMP" in src:
        print("amp_symmetry.py already supports AMP_SYMCAMP")
        return
    old = """    elif d == 82:
        # base_lin_vel: (vx, vy, vz) -> (vx, -vy, vz)
        out[..., 1] *= -1.0
        # base_ang_vel: (wx, wy, wz) -> (-wx, wy, -wz)
        out[..., 3] *= -1.0
        out[..., 5] *= -1.0"""
    new = """    elif d == 82:
        # If AMP_SYMCAMP=1: [0:3] is velocity condition (vx, vy, wz) -> (vx, -vy, -wz)
        # Else (B-Omni V1/V2/V3): [0:3] is base_lin_vel (vx, vy, vz) -> (vx, -vy, vz)
        out[..., 1] *= -1.0
        if os.environ.get("AMP_SYMCAMP", "0").strip().lower() in ("1", "true", "yes", "on"):
            out[..., 2] *= -1.0
        # base_ang_vel: (wx, wy, wz) -> (-wx, wy, -wz)
        out[..., 3] *= -1.0
        out[..., 5] *= -1.0"""
    assert old in src, "dim 82 anchor not found in amp_symmetry.py"
    src = src.replace(old, new, 1)
    AMP_SYM.write_text(src, encoding="utf-8")
    print("updated amp_symmetry.py with joint (c, x) equivariant mirror for AMP_SYMCAMP")


def patch_g1_cfg():
    src = G1_CFG.read_text(encoding="utf-8")
    if "PATCHED-SYMCAMP" in src:
        print("g1_amp_env_cfg.py already has PATCHED-SYMCAMP")
        return

    anchor = '        # [PATCHED-B-OMNI-V1] 环境变量门控：判别器加 base_lin_vel + key_body_pos_b (61->82维) + 全向指令采样'
    symcamp_block = '''        # [PATCHED-SYMCAMP] Symmetry-Equivariant Command-Conditioned AMP (82D: [cmd(3), ang_vel(3), q(29), dq(29), key_body(18)])
        if os.environ.get("AMP_SYMCAMP", "0").strip().lower() in ("1", "true", "yes", "on"):
            from legged_lab.tasks.locomotion.amp.mdp.omni_command import OmniVelocityCommandCfg
            from isaaclab.utils import configclass as _cfgcls
            from isaaclab.managers import ObservationGroupCfg as _ObsGroup

            @_cfgcls
            class _SymCampDiscCfg(_ObsGroup):
                velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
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
            class _SymCampDiscDemoCfg(_ObsGroup):
                ref_vel_cmd_b = ObsTerm(
                    func=mdp.ref_vel_cmd_b,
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

            self.observations.disc = _SymCampDiscCfg()
            self.observations.disc_demo = _SymCampDiscDemoCfg()

            for k in list(self.motion_data.motion_dataset.motion_data_weights.keys()):
                kl = k.lower()
                if "run_backwards" in kl:
                    self.motion_data.motion_dataset.motion_data_weights[k] = 0.5
                elif "back" in kl:
                    self.motion_data.motion_dataset.motion_data_weights[k] = 3.0
                elif "side_step" in kl:
                    self.motion_data.motion_dataset.motion_data_weights[k] = 2.5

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
                    lin_vel_y=(-0.5, 0.5),
                    ang_vel_z=(-1.2, 1.2),
                    heading=(-math.pi, math.pi),
                ),
            )
            print("[SYM-CAMP] ENABLED: 82D Joint-Equivariant Command-Conditioned Discriminator D(x, c)")

        # [PATCHED-B-OMNI-V1] 环境变量门控：判别器加 base_lin_vel + key_body_pos_b (61->82维) + 全向指令采样'''

    assert anchor in src, "B-OMNI-V1 anchor not found in g1_amp_env_cfg.py"
    src = src.replace(anchor, symcamp_block, 1)
    G1_CFG.write_text(src, encoding="utf-8")
    print("patched g1_amp_env_cfg.py with PATCHED-SYMCAMP")


def run_unit_test():
    import os, sys, py_compile
    for f in (DM_OBS, G1_CFG, AMP_SYM):
        py_compile.compile(str(f), doraise=True)
    sys.path.insert(0, "/data/rsl_rl")
    import torch
    from rsl_rl.modules.amp_symmetry import mirror_g1_disc_obs
    from rsl_rl.modules.amp import AMPDiscriminator, LossType

    os.environ["AMP_SYMCAMP"] = "1"
    os.environ["AMP_DISC_SYMMETRY"] = "1"
    os.environ["AMP_STYLE_SCALE"] = "1.5"
    torch.manual_seed(0)
    x = torch.randn(16, 4, 82)
    xm = mirror_g1_disc_obs(x)
    # Check condition mirroring: (vx, vy, wz) -> (vx, -vy, -wz)
    assert torch.allclose(xm[..., 0], x[..., 0])
    assert torch.allclose(xm[..., 1], -x[..., 1])
    assert torch.allclose(xm[..., 2], -x[..., 2])
    # Check involution
    assert (x - mirror_g1_disc_obs(xm)).abs().max().item() == 0.0
    disc = AMPDiscriminator(
        disc_obs_dim=82, disc_obs_steps=4,
        obs_groups={"discriminator": ["disc"], "discriminator_demonstration": ["disc_demo"]},
        loss_type=LossType.LSGAN, hidden_dims=[64, 32], activation="elu",
        style_reward_scale=2.0, task_style_lerp=0.5, device="cpu",
    )
    disc.update_normalization(torch.cat([x, xm], dim=0))
    r1, _ = disc.predict_style_reward(x, dt=0.02)
    r2, _ = disc.predict_style_reward(xm, dt=0.02)
    err = (r1 - r2).abs().max().item()
    assert err < 1e-6, f"reward invariance failed: {err}"
    print(f"SYM-CAMP UNIT TEST PASSED! cond_mirror=OK, inv_err=0.0, rew_err={err:.1e}")


if __name__ == "__main__":
    patch_dm_obs()
    patch_amp_sym()
    patch_g1_cfg()
    run_unit_test()
