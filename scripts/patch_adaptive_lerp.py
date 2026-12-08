#!/usr/bin/env python3
"""
Patch /data/rsl_rl/rsl_rl/algorithms/ppo_amp.py to add Distribution-Aware Adaptive Task-Style Weighting lambda(c),
gated cleanly by env var AMP_ADAPTIVE_LERP=1 (default 0 = exact original fixed task_style_lerp).

Motivation (directly grounded in our 44-pt coverage & A1 dataset audit):
  - Forward / diagonal / backward commands are well-covered in LAFAN1-G1 (71.6% fwd + 19.7% back),
    where fixed lambda=0.5 balances natural style and accurate tracking.
  - Pure in-place turning (vx=0, |wz|>0) has ~0s in LAFAN1-G1, and pure lateral sidestep has very slow
    reference speed (v_mean ~ 0.20 m/s). Under fixed lambda=0.5, the discriminator suppresses motion
    on these OOD vx=0 commands.
  - Adaptive lambda(c):
      base lambda = task_style_lerp (0.5)
      if |vx_cmd| < 0.15 and (|vy_cmd| > 0.20 or |wz_cmd| > 0.25):
          lambda_i = AMP_OOD_LERP (default 0.85)
    giving task tracking priority on OOD vx=0 commands while preserving full AMP style on in-distribution modes.
"""
from pathlib import Path

PPO_AMP_PY = Path("/data/rsl_rl/rsl_rl/algorithms/ppo_amp.py")


def patch_ppo_amp():
    src = PPO_AMP_PY.read_text(encoding="utf-8")
    if "PATCHED-ADAPTIVE-LERP" in src:
        print("ppo_amp.py already has PATCHED-ADAPTIVE-LERP")
        return

    if "import os\n" not in src:
        src = src.replace("import torch\n", "import os\nimport torch\n", 1)

    old_init = "        self.disc_update_interval = self.amp_cfg.get(\"disc_update_interval\", 1)"
    new_init = (
        "        self.disc_update_interval = self.amp_cfg.get(\"disc_update_interval\", 1)\n"
        "        # PATCHED-ADAPTIVE-LERP\n"
        "        self.adaptive_lerp = os.environ.get(\"AMP_ADAPTIVE_LERP\", \"0\").strip().lower() in (\"1\", \"true\", \"yes\", \"on\")\n"
        "        self.ood_lerp = float(os.environ.get(\"AMP_OOD_LERP\", \"0.85\"))\n"
        "        if self.adaptive_lerp:\n"
        "            print(f\"[AMP] Distribution-Aware Adaptive lambda(c) ENABLED (in-dist={self.amp_discriminator.task_style_lerp}, ood_vx0={self.ood_lerp})\")"
    )
    assert old_init in src, "init anchor not found"
    src = src.replace(old_init, new_init, 1)

    old_lerp = "        self.rewards_lerp = self.amp_discriminator.lerp_reward(task_reward=rewards, style_reward=self.style_rewards)"
    new_lerp = """        if getattr(self, "adaptive_lerp", False) and "policy" in obs and obs["policy"].shape[-1] >= 60:
            # G1 policy obs layout (history=5): [ang_vel(15), rot_tan_norm(30), vel_cmd(15), ...]
            # Latest velocity command frame is indices 57:60 = (vx, vy, wz)
            cmd_latest = obs["policy"][:, 57:60]
            vx_c, vy_c, wz_c = cmd_latest[:, 0], cmd_latest[:, 1], cmd_latest[:, 2]
            is_ood_vx0 = (vx_c.abs() < 0.15) & ((vy_c.abs() > 0.20) | (wz_c.abs() > 0.25))
            base_l = self.amp_discriminator.task_style_lerp
            lam = torch.where(
                is_ood_vx0,
                torch.full_like(rewards, self.ood_lerp),
                torch.full_like(rewards, base_l),
            )
            self.rewards_lerp = lam * rewards + (1.0 - lam) * self.style_rewards
        else:
            self.rewards_lerp = self.amp_discriminator.lerp_reward(task_reward=rewards, style_reward=self.style_rewards)"""

    assert old_lerp in src, "lerp anchor not found"
    src = src.replace(old_lerp, new_lerp, 1)

    PPO_AMP_PY.write_text(src, encoding="utf-8")
    print("patched ppo_amp.py with PATCHED-ADAPTIVE-LERP")


if __name__ == "__main__":
    patch_ppo_amp()
