# -*- coding: utf-8 -*-
"""Unified 6-Scenario Disturbance & Multi-Terrain Generalization Benchmark.

Tests a trained humanoid policy across 6 challenging physical scenarios in two fast runs
or one combined multi-terrain generator arena (M=24 robots per scenario, T=1000 steps = 20.0s,
episode_length_s=120.0 so first fall = permanent failure for clean survival rate measurement!):

  Scenario 0 [flat_push_3d]      : Flat ground, vx=1.0 m/s, heavy 3D pushes every 2.0s (|dv_y|=1.4, |dv_x|=0.7 m/s)
  Scenario 1 [run_push_extreme]  : Flat ground, vx=2.0 m/s, extreme lateral push every 2.4s (|dv_y|=1.5 m/s)
  Scenario 2 [ice_turn_push]     : Slippery ice (friction mu=0.18), 360-turning (vx=1.0, wz=0.5 rad/s) + 0.8 m/s push
  Scenario 3 [rough_gravel_5cm]  : Random uneven heightfield (±4.5 cm noise, 1 cm step), vx=1.0 m/s
  Scenario 4 [slope_11deg]       : Continuous 11.3-degree pyramid slope (slope=0.20, up & down), vx=1.0 m/s
  Scenario 5 [curbs_grid_4cm]    : Discrete random grid curbs/blocks (±3.8 cm height, 0.5m grid), vx=1.0 m/s

Metrics saved to <out>/terrain_bench_<tag>.npz & printed as CSV summary:
  - survival_rate (% of M=24 robots that never fell during the full 20s episode)
  - mean_survival_time_s (average seconds survived before first fall, max 20.0s)
  - vel_mae (mean |v_x - cmd_vx| over surviving steps)
"""
import argparse
import os
import sys
import time

os.environ["AMP_TERRAIN_BENCH"] = "1"

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="6-Scenario Multi-Terrain & Disturbance Generalization Benchmark")
parser.add_argument("--task", type=str, default="LeggedLab-Isaac-AMP-G1-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--tag", type=str, required=True)
parser.add_argument("--envs_per_scen", type=int, default=24)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--out", type=str, default="/data/eval_out")
AppLauncher.add_app_launcher_args(parser)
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

SCENARIOS = [
    "flat_push_3d",
    "run_push_extreme",
    "ice_turn_push",
    "rough_gravel_5cm",
    "slope_11deg",
    "curbs_grid_4cm",
]


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    M = args_cli.envs_per_scen
    N = M * len(SCENARIOS)
    os.makedirs(args_cli.out, exist_ok=True)

    env_cfg.scene.num_envs = N
    env_cfg.seed = 42
    env_cfg.episode_length_s = 120.0
    env_cfg.terminations.base_height = None

    # Turn off built-in random interval push & friction DR so benchmark perturbations are 100% controlled & deterministic!
    try:
        env_cfg.events.push_robot.params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
        env_cfg.events.physics_material.params["static_friction_range"] = (0.85, 0.85)
        env_cfg.events.physics_material.params["dynamic_friction_range"] = (0.85, 0.85)
        env_cfg.events.reset_from_ref.params["height_offset"] = 0.12
    except Exception as e:
        print("[WARN] event override:", e, flush=True)

    # Build deterministic 6-column terrain arena (col 0..2 = flat, col 3 = rough 4.5cm, col 4 = slope 11.3deg, col 5 = curbs 3.8cm)
    # Using num_rows=M, num_cols=6 with curriculum=True ensures sub_terrains map cleanly by proportion (1/6 each)!
    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(9.0, 9.0),
        border_width=15.0,
        num_rows=4,
        num_cols=6,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        seed=42,
        use_cache=False,
        sub_terrains={
            "c0_flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
            "c1_flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
            "c2_flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
            "c3_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=1.0 / 6.0, noise_range=(0.040, 0.050), noise_step=0.01, border_width=0.25
            ),
            "c4_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=1.0 / 6.0, slope_range=(0.20, 0.21), platform_width=1.8, border_width=0.25
            ),
            "c5_curbs": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=1.0 / 6.0, grid_width=0.48, grid_height_range=(0.035, 0.042), platform_width=1.8
            ),
        },
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    dt = float(base_env.step_dt)
    dev = base_env.device

    # Assign exact terrain column for each scenario group (scen k -> column k across the 4 rows!)
    terrain = base_env.scene.terrain
    if hasattr(terrain, "terrain_origins"):
        t_origins = terrain.terrain_origins  # shape (num_rows=4, num_cols=6, 3)
        for s_idx in range(6):
            ids = torch.arange(s_idx * M, (s_idx + 1) * M, device=dev)
            row_ids = torch.arange(M, device=dev) % t_origins.shape[0]
            terrain.env_origins[ids] = t_origins[row_ids, s_idx]
        # Reset once so robots spawn on their exact assigned scenario tiles!
        env.reset()

    # Set ultra-low ice friction (mu = 0.18) on Scenario 2 [ice_turn_push] rigid body shapes!
    try:
        ice_start, ice_end = 2 * M, 3 * M
        mats = robot.root_physx_view.get_material_properties().clone()  # (N, num_shapes, 3)
        mats[ice_start:ice_end, :, 0] = 0.18  # static friction
        mats[ice_start:ice_end, :, 1] = 0.18  # dynamic friction
        env_ids_cpu = torch.arange(N, dtype=torch.int32)
        robot.root_physx_view.set_material_properties(mats.cpu(), env_ids_cpu)
        print("[BENCH] Applied mu=0.18 ice friction to Scenario 2 envs", flush=True)
    except Exception as e:
        print("[WARN] ice material set failed:", e, flush=True)

    resume_path = retrieve_file_path(args_cli.checkpoint)
    cls = agent_cfg.class_name
    runner = AMPRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device) if cls == "AMPRunner" \
        else OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=dev)
    policy_nn = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))

    try:
        term = base_env.command_manager.get_term("base_velocity")
        term.cfg.resampling_time_range = (1e9, 1e9)
        term.cfg.rel_standing_envs = 0.0
        term.cfg.heading_command = False
        try:
            term.is_standing_env[:] = False
            term.is_heading_env[:] = False
        except Exception:
            pass
    except Exception:
        pass

    # Build target commands per scenario:
    # Scen 0: (1.0, 0, 0), Scen 1: (2.0, 0, 0), Scen 2: (1.0, 0, 0.5), Scen 3..5: (1.0, 0, 0)
    cmd_target = torch.zeros((N, 3), device=dev, dtype=torch.float32)
    cmd_target[:, 0] = 1.0
    cmd_target[1 * M:2 * M, 0] = 2.0
    cmd_target[2 * M:3 * M, 2] = 0.50

    ever_fell = np.zeros(N, dtype=bool)
    first_fall_step = np.full(N, args_cli.steps, dtype=np.int32)
    vel_err_sum = np.zeros(N, dtype=np.float64)
    alive_steps = np.zeros(N, dtype=np.int32)

    obs = env.get_observations()
    for step in range(args_cli.steps):
        ramp = min(1.0, (step + 1) * dt / 1.0)
        cmd = base_env.command_manager.get_command("base_velocity")
        cmd[:, :3] = cmd_target * ramp

        # Deterministic periodic push schedules (after 2.0s warmup):
        if step >= 100:
            # Scen 0: heavy 3D push every 100 steps (2.0s): dv_y=±1.4, dv_x=±0.7
            if step % 100 == 0:
                ids0 = torch.arange(0, M, device=dev)
                vw = robot.data.root_vel_w[ids0].clone()
                sgn = 1.0 if ((step // 100) % 2 == 0) else -1.0
                vw[:, 0] += sgn * 0.7
                vw[:, 1] += sgn * 1.4
                robot.write_root_velocity_to_sim(vw, env_ids=ids0)
            # Scen 1: fast running 2.0 m/s + extreme lateral push every 120 steps (2.4s): dv_y=±1.5
            if step % 120 == 0:
                ids1 = torch.arange(M, 2 * M, device=dev)
                vw = robot.data.root_vel_w[ids1].clone()
                sgn = 1.0 if ((step // 120) % 2 == 0) else -1.0
                vw[:, 1] += sgn * 1.5
                robot.write_root_velocity_to_sim(vw, env_ids=ids1)
            # Scen 2: ice turning + lateral slip push every 120 steps (2.4s): dv_y=±0.8
            if step % 120 == 0:
                ids2 = torch.arange(2 * M, 3 * M, device=dev)
                vw = robot.data.root_vel_w[ids2].clone()
                sgn = 1.0 if ((step // 120) % 2 == 0) else -1.0
                vw[:, 1] += sgn * 0.8
                robot.write_root_velocity_to_sim(vw, env_ids=ids2)

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if policy_nn is not None:
                policy_nn.reset(dones)

            # Local torso height above lowest foot (terrain-invariant fall check < 0.35m) + env termination dones
            feet_min_z = torch.min(robot.data.body_pos_w[:, :, 2], dim=1)[0]
            local_h = (robot.data.root_pos_w[:, 2] - feet_min_z).cpu().numpy()
            dn = dones.cpu().numpy().astype(bool)
            fell_now = dn | (local_h < 0.32)

            newly_fell = (~ever_fell) & fell_now
            first_fall_step[newly_fell] = step + 1
            ever_fell |= fell_now

            if step >= 75:  # steady tracking window after 1.5s ramp
                vx_act = robot.data.root_lin_vel_b[:, 0].cpu().numpy()
                vx_cmd = cmd_target[:, 0].cpu().numpy()
                alive = ~ever_fell
                vel_err_sum[alive] += np.abs(vx_act[alive] - vx_cmd[alive])
                alive_steps[alive] += 1

    print(f"\n=== 6-SCENARIO GENERALIZATION BENCHMARK [{args_cli.tag}] (M={M}/scen, T={args_cli.steps*dt:.1f}s) ===", flush=True)
    summary = []
    for s_idx, s_name in enumerate(SCENARIOS):
        sl = slice(s_idx * M, (s_idx + 1) * M)
        surv_rate = float(np.mean(~ever_fell[sl]) * 100.0)
        surv_time = float(np.mean(first_fall_step[sl]) * dt)
        valid = alive_steps[sl] > 0
        v_mae = float(np.mean(vel_err_sum[sl][valid] / alive_steps[sl][valid])) if np.any(valid) else float("nan")
        summary.append((s_name, surv_rate, surv_time, v_mae))
        print(f"  {s_name:20s} | Survival: {surv_rate:5.1f}% | MeanTime: {surv_time:5.2f}s | VelMAE: {v_mae:.3f} m/s", flush=True)

    overall_surv = float(np.mean([x[1] for x in summary]))
    print(f"  {'OVERALL_MEAN':20s} | Survival: {overall_surv:5.1f}%", flush=True)

    npz_path = os.path.join(args_cli.out, f"terrain_bench_{args_cli.tag}.npz")
    np.savez_compressed(
        npz_path,
        tag=args_cli.tag,
        scenarios=np.array(SCENARIOS, dtype=object),
        ever_fell=ever_fell,
        first_fall_step=first_fall_step,
        vel_err_sum=vel_err_sum,
        alive_steps=alive_steps,
        dt=dt,
        M=M,
    )
    print(f"[BENCH] saved -> {npz_path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
