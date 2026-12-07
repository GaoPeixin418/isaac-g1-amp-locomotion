#!/usr/bin/env python3
"""
Patch /data/rsl_rl to add Symmetry-Aware AMP Discriminator (A2),
gated cleanly by env var AMP_DISC_SYMMETRY=1 (default 0 = exact original behavior).

When AMP_DISC_SYMMETRY=1:
1. Discriminator training (ppo_amp.py): both policy disc_obs_batch and demo disc_demo_obs_batch
   are augmented with their left-right mirrored counterparts (2x batch), so:
   - Demo distribution is strictly left-right symmetric
   - Policy samples & normalizer statistics are strictly left-right symmetric
   - Gradient penalty is evaluated on both original & mirrored demo transitions
2. Style reward inference (amp.py): R_style(x) = 0.5 * (R(x) + R(M(x))),
   mathematically guaranteeing exact left-right invariance R_style(M(x)) == R_style(x).
"""
import os
from pathlib import Path

RSL_RL = Path("/data/rsl_rl/rsl_rl")
SYM_UTIL = RSL_RL / "modules" / "amp_symmetry.py"
AMP_PY = RSL_RL / "modules" / "amp.py"
PPO_AMP_PY = RSL_RL / "algorithms" / "ppo_amp.py"

SYM_UTIL_CODE = '''from __future__ import annotations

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


def mirror_g1_disc_obs(disc_obs: torch.Tensor) -> torch.Tensor:
    """Apply exact left-right mirror symmetry to G1 AMP discriminator obs.

    Args:
        disc_obs: shape (..., 61), concatenated [base_ang_vel(3), joint_pos(29), joint_vel(29)].
    """
    if disc_obs.shape[-1] != 61:
        raise ValueError(
            f"mirror_g1_disc_obs expects last dim == 61 (3+29+29), got {disc_obs.shape[-1]}"
        )
    out = disc_obs.clone()
    # base_ang_vel: (wx, wy, wz) -> (-wx, wy, -wz)
    out[..., 0] *= -1.0
    out[..., 2] *= -1.0
    # joint_pos & joint_vel
    out[..., 3:32] = _mirror_g1_29dof_joints(disc_obs[..., 3:32])
    out[..., 32:61] = _mirror_g1_29dof_joints(disc_obs[..., 32:61])
    return out
'''

def patch_amp_py():
    src = AMP_PY.read_text(encoding="utf-8")
    if "PATCHED-AMP-DISC-SYMMETRY" in src:
        print("amp.py already patched")
        return

    old_import = "from rsl_rl.networks import EmpiricalNormalization"
    new_import = (
        "from rsl_rl.networks import EmpiricalNormalization\n"
        "from rsl_rl.modules.amp_symmetry import is_disc_symmetry_enabled, mirror_g1_disc_obs  # PATCHED-AMP-DISC-SYMMETRY"
    )
    assert old_import in src, "import anchor not found in amp.py"
    src = src.replace(old_import, new_import, 1)

    old_init = "        self.loss_type = loss_type"
    new_init = (
        "        self.loss_type = loss_type\n"
        "        self.disc_symmetry = is_disc_symmetry_enabled()\n"
        "        if self.disc_symmetry:\n"
        "            print('[AMP] Symmetry-Aware Discriminator ENABLED (AMP_DISC_SYMMETRY=1)')"
    )
    assert old_init in src, "init anchor not found in amp.py"
    src = src.replace(old_init, new_init, 1)

    old_pred = """            # Normalize the input data
            disc_obs_reshaped = disc_obs.view(-1, self.disc_obs_dim)  # [num_envs * disc_obs_steps, disc_obs_dim]
            normed_disc_obs = self.disc_obs_normalizer(disc_obs_reshaped)
            normed_disc_obs = normed_disc_obs.view(-1, self.disc_obs_steps * self.disc_obs_dim)  # [num_envs, disc_obs_steps * disc_obs_dim]
        
            disc_score = self.forward(normed_disc_obs)  # [num_envs, 1]
            
            rew = 0
            if self.loss_type == LossType.GAN:
                prob = 1.0 / (1.0 + torch.exp(-disc_score))
                rew = - torch.log(torch.maximum(1-prob, torch.tensor(1e-6, device=self.device)))  # [num_envs, 1]
            elif self.loss_type == LossType.LSGAN:
                rew =  torch.clamp(1 - (1/4) * torch.square(disc_score - 1), min=0) # [num_envs, 1]
            elif self.loss_type == LossType.WGAN:
                rew = self.disc_output_normalizer(disc_score) # [num_envs, 1]
            else: 
                raise ValueError(f"Unknown AMP loss type: {self.loss_type}. Should be 'GAN', 'LSGAN', or 'WGAN'")"""

    new_pred = """            def _score_and_rew(x_3d: torch.Tensor):
                x_flat = x_3d.reshape(-1, self.disc_obs_dim)
                x_norm = self.disc_obs_normalizer(x_flat).reshape(-1, self.disc_obs_steps * self.disc_obs_dim)
                sc = self.forward(x_norm)
                if self.loss_type == LossType.GAN:
                    prob = 1.0 / (1.0 + torch.exp(-sc))
                    rw = - torch.log(torch.maximum(1 - prob, torch.tensor(1e-6, device=self.device)))
                elif self.loss_type == LossType.LSGAN:
                    rw = torch.clamp(1 - (1 / 4) * torch.square(sc - 1), min=0)
                elif self.loss_type == LossType.WGAN:
                    rw = self.disc_output_normalizer(sc)
                else:
                    raise ValueError(f"Unknown AMP loss type: {self.loss_type}. Should be 'GAN', 'LSGAN', or 'WGAN'")
                return sc, rw

            disc_score, rew = _score_and_rew(disc_obs)
            if self.disc_symmetry:
                disc_score_m, rew_m = _score_and_rew(mirror_g1_disc_obs(disc_obs))
                disc_score = 0.5 * (disc_score + disc_score_m)
                rew = 0.5 * (rew + rew_m)"""

    assert old_pred in src, "predict_style_reward anchor not found in amp.py"
    src = src.replace(old_pred, new_pred, 1)

    AMP_PY.write_text(src, encoding="utf-8")
    print("patched amp.py successfully")


def patch_ppo_amp_py():
    src = PPO_AMP_PY.read_text(encoding="utf-8")
    if "PATCHED-AMP-DISC-SYMMETRY" in src:
        print("ppo_amp.py already patched")
        return

    old_import = "from rsl_rl.modules.amp import LossType"
    new_import = (
        "from rsl_rl.modules.amp import LossType\n"
        "from rsl_rl.modules.amp_symmetry import mirror_g1_disc_obs  # PATCHED-AMP-DISC-SYMMETRY"
    )
    assert old_import in src, "import anchor not found in ppo_amp.py"
    src = src.replace(old_import, new_import, 1)

    old_block = """            # AMP discriminator loss
            with torch.no_grad():
                disc_obs_batch_normed = self.amp_discriminator.normalize_disc_obs(disc_obs_batch) # [mini_batch_size, disc_obs_steps, disc_obs_dim]
                disc_demo_obs_batch_normed = self.amp_discriminator.normalize_disc_obs(disc_demo_obs_batch)"""

    new_block = """            # AMP discriminator loss
            if getattr(self.amp_discriminator, "disc_symmetry", False):
                disc_obs_batch = torch.cat([disc_obs_batch, mirror_g1_disc_obs(disc_obs_batch)], dim=0)
                disc_demo_obs_batch = torch.cat([disc_demo_obs_batch, mirror_g1_disc_obs(disc_demo_obs_batch)], dim=0)
            with torch.no_grad():
                disc_obs_batch_normed = self.amp_discriminator.normalize_disc_obs(disc_obs_batch) # [mini_batch_size, disc_obs_steps, disc_obs_dim]
                disc_demo_obs_batch_normed = self.amp_discriminator.normalize_disc_obs(disc_demo_obs_batch)"""

    assert old_block in src, "disc loss anchor not found in ppo_amp.py"
    src = src.replace(old_block, new_block, 1)

    PPO_AMP_PY.write_text(src, encoding="utf-8")
    print("patched ppo_amp.py successfully")


def run_unit_test():
    import sys
    sys.path.insert(0, "/data/rsl_rl")
    import torch
    from rsl_rl.modules.amp_symmetry import mirror_g1_disc_obs
    from rsl_rl.modules.amp import AMPDiscriminator, LossType

    torch.manual_seed(0)
    x = torch.randn(16, 4, 61)
    xm = mirror_g1_disc_obs(x)
    xmm = mirror_g1_disc_obs(xm)
    inv_err = (x - xmm).abs().max().item()
    assert inv_err == 0.0, f"Involution failed: {inv_err}"

    # Test AMP_DISC_SYMMETRY=1 -> exact reward invariance
    os.environ["AMP_DISC_SYMMETRY"] = "1"
    disc = AMPDiscriminator(
        disc_obs_dim=61, disc_obs_steps=4, obs_groups={"discriminator": ["disc"], "discriminator_demonstration": ["disc_demo"]},
        loss_type=LossType.LSGAN, hidden_dims=[64, 32], activation="elu", style_reward_scale=2.0, task_style_lerp=0.5, device="cpu"
    )
    # Feed symmetric batch to normalizer
    x_aug = torch.cat([x, xm], dim=0)
    disc.update_normalization(x_aug)
    mean = disc.disc_obs_normalizer._mean.squeeze()
    mean_m = mirror_g1_disc_obs(mean.unsqueeze(0)).squeeze()
    norm_sym_err = (mean - mean_m).abs().max().item()
    assert norm_sym_err < 1e-6, f"Normalizer mean not symmetric: {norm_sym_err}"

    r1, s1 = disc.predict_style_reward(x, dt=0.02)
    r2, s2 = disc.predict_style_reward(xm, dt=0.02)
    rew_err = (r1 - r2).abs().max().item()
    sc_err = (s1 - s2).abs().max().item()
    assert rew_err < 1e-6 and sc_err < 1e-6, f"Style reward invariance failed: rew={rew_err}, sc={sc_err}"

    # Test grad penalty on augmented demo
    x_norm = disc.normalize_disc_obs(x_aug).reshape(32, -1)
    gp = disc.compute_grad_penalty(x_norm, scale=40.0)
    assert torch.isfinite(gp) and gp.item() > 0, f"Grad penalty invalid: {gp}"

    print(f"UNIT TEST PASSED! inv_err={inv_err:.1e}, norm_sym_err={norm_sym_err:.1e}, rew_err={rew_err:.1e}, gp={gp.item():.4f}")


if __name__ == "__main__":
    SYM_UTIL.write_text(SYM_UTIL_CODE, encoding="utf-8")
    print("wrote", SYM_UTIL)
    patch_amp_py()
    patch_ppo_amp_py()
    run_unit_test()
