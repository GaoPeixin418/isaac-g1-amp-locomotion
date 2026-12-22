# -*- coding: utf-8 -*-
"""Record a 24-second visual showcase video on mixed uneven terrain + periodic lateral push shocks."""
import argparse
import os
import sys

os.environ["AMP_TERRAIN_BENCH"] = "1"

import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="LeggedLab-Isaac-AMP-G1-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out_mp4", type=str, required=True)
parser.add_argument("--steps", type=int, default=1200)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(video=True, headless=True, enable_cameras=True)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import isaaclab.terrains as terrain_gen  # noqa: E402
from isaaclab.terrains import TerrainGeneratorCfg  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.runners import AMPRunner, OnPolicyRunner  # noqa: E402
import legged_lab.tasks  # noqa: F401,E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 42
    env_cfg.episode_length_s = 120.0
    env_cfg.terminations.base_height = None
    try:
        env_cfg.events.push_robot.params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
        env_cfg.events.reset_from_ref.params["height_offset"] = 0.12
    except Exception:
        pass

    # 1x3 arena: starts on 4cm discrete random curbs + rough gravel + 11 deg pyramid slope!
    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=10.0,
        num_rows=1,
        num_cols=3,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        seed=42,
        use_cache=False,
        sub_terrains={
            "curbs": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.34, grid_width=0.45, grid_height_range=(0.025, 0.038), platform_width=2.0
            ),
            "rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.33, noise_range=(0.035, 0.045), noise_step=0.01, border_width=0.25
            ),
            "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.33, slope_range=(0.17, 0.20), platform_width=2.0, border_width=0.25
            ),
        },
    )

    video_dir = os.path.dirname(os.path.abspath(args_cli.out_mp4))
    tmp_vid_dir = os.path.join(video_dir, "_tmp_terrain_vid")
    os.makedirs(tmp_vid_dir, exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        env, video_folder=tmp_vid_dir, step_trigger=lambda s: s == 0,
        video_length=args_cli.steps, disable_logger=True
    )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    dev = base_env.device
    dt = float(base_env.step_dt)

    try:
        term = base_env.command_manager.get_term("base_velocity")
        term.cfg.resampling_time_range = (1e9, 1e9)
        term.cfg.rel_standing_envs = 0.0
        term.cfg.heading_command = False
        term.is_standing_env[:] = False
        term.is_heading_env[:] = False
        term.set_debug_vis(False)
    except Exception:
        pass

    try:
        vcc = getattr(base_env, "viewport_camera_controller", None)
        if vcc is not None:
            vcc.cfg.env_index = 0
            vcc.update_view_location(eye=[2.6, 2.6, 1.7], lookat=[0.0, 0.0, 0.3])
            vcc.update_view_to_asset_root("robot")
    except Exception:
        pass

    resume_path = retrieve_file_path(args_cli.checkpoint)
    cls = agent_cfg.class_name
    runner = AMPRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device) if cls == "AMPRunner" \
        else OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=dev)
    policy_nn = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))

    obs = env.get_observations()
    for step in range(args_cli.steps):
        t = (step + 1) * dt
        ramp = min(1.0, t / 1.0)
        cmd = base_env.command_manager.get_command("base_velocity")
        cmd[:, 0] = 1.0 * ramp
        cmd[:, 1] = 0.0
        # Gentle 360 curve after 6s while traversing uneven terrain + periodic lateral push shocks every 4s!
        cmd[:, 2] = 0.35 if (6.0 <= t <= 20.0) else 0.0

        if step >= 150 and step % 200 == 0:
            vw = robot.data.root_vel_w.clone()
            sgn = 1.0 if ((step // 200) % 2 == 0) else -1.0
            vw[:, 1] += sgn * 1.30
            robot.write_root_velocity_to_sim(vw)
            print(f"[VID] t={t:.1f}s injected lateral push {sgn*1.30:+.2f} m/s", flush=True)

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if policy_nn is not None:
                policy_nn.reset(dones)

    env.close()
    import glob, shutil
    mp4s = sorted(glob.glob(os.path.join(tmp_vid_dir, "*.mp4")), key=os.path.getmtime)
    if mp4s:
        shutil.move(mp4s[-1], args_cli.out_mp4)
        print(f"[VID] saved -> {args_cli.out_mp4}", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
