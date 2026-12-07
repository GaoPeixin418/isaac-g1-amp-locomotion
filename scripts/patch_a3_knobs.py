#!/usr/bin/env python3
"""
Add clean env-var overrides (default = exact v2.3 behavior):
1. LEG_ASYM_WEIGHT (default -1.0) in g1_amp_env_cfg.py
2. AMP_STYLE_SCALE (default cfg value 2.0) in rsl_rl/modules/amp.py
"""
from pathlib import Path

ENV_CFG = Path("/data/legged_lab/source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/g1_amp_env_cfg.py")
AMP_PY = Path("/data/rsl_rl/rsl_rl/modules/amp.py")


def patch_env_cfg():
    src = ENV_CFG.read_text(encoding="utf-8")
    if "LEG_ASYM_WEIGHT" in src:
        print("g1_amp_env_cfg.py already patched")
        return
    if "import os\n" not in src:
        src = "import os\n" + src
    old = "        func=mdp.leg_work_asymmetry,\n        weight=-1.0,"
    new = '        func=mdp.leg_work_asymmetry,\n        weight=float(os.environ.get("LEG_ASYM_WEIGHT", "-1.0")),'
    assert old in src, "leg_work_asymmetry anchor not found"
    src = src.replace(old, new, 1)
    ENV_CFG.write_text(src, encoding="utf-8")
    print("patched g1_amp_env_cfg.py")


def patch_amp_py():
    src = AMP_PY.read_text(encoding="utf-8")
    if "AMP_STYLE_SCALE" in src:
        print("amp.py already patched")
        return
    if "import os\n" not in src:
        src = src.replace("from __future__ import annotations\n", "from __future__ import annotations\n\nimport os\n", 1)
    old = "        self.style_reward_scale = style_reward_scale"
    new = (
        '        self.style_reward_scale = float(os.environ.get("AMP_STYLE_SCALE", str(style_reward_scale)))\n'
        '        if "AMP_STYLE_SCALE" in os.environ:\n'
        '            print(f"[AMP] style_reward_scale overridden -> {self.style_reward_scale}")'
    )
    assert old in src, "style_reward_scale anchor not found"
    src = src.replace(old, new, 1)
    AMP_PY.write_text(src, encoding="utf-8")
    print("patched amp.py")


if __name__ == "__main__":
    patch_env_cfg()
    patch_amp_py()
    # Quick verification
    import os, sys
    sys.path.insert(0, "/data/rsl_rl")
    os.environ["AMP_STYLE_SCALE"] = "1.5"
    os.environ["AMP_DISC_SYMMETRY"] = "1"
    from rsl_rl.modules.amp import AMPDiscriminator, LossType
    d = AMPDiscriminator(
        disc_obs_dim=61, disc_obs_steps=4,
        obs_groups={"discriminator": ["disc"], "discriminator_demonstration": ["disc_demo"]},
        loss_type=LossType.LSGAN, hidden_dims=[32, 16], activation="elu",
        style_reward_scale=2.0, task_style_lerp=0.5, device="cpu",
    )
    assert abs(d.style_reward_scale - 1.5) < 1e-6 and d.disc_symmetry is True
    print("VERIFY OK: style_reward_scale=", d.style_reward_scale, "disc_symmetry=", d.disc_symmetry)
