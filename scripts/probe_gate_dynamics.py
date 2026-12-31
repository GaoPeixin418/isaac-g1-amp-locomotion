# -*- coding: utf-8 -*-
"""Fast single-launch Isaac Lab probe for Adaptive Sym-VCAMP gate dynamics.

Measures:
  1) Empirical time-averaged lambda_t (lambda_bar) and dormancy rate under the
     actual mixed-terrain training distribution (Pass 1: --mode train_dist).
  2) Controlled 50 Hz temporal traces of lambda_t, ||omega_xy||, and ||n_xy||
     across 6 deterministic scenarios including sustained 360-deg turning
     (Pass 2: --mode controlled) to diagnose turning deadzone coupling.

Reuses one Isaac Sim launch per mode to traverse v2 (s42/s43/s44) + v1.
"""
import argparse
import os
import sys

# Pre-parse --mode so terrain env var is set before gym/Isaac imports
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--mode", choices=["train_dist", "controlled"], required=True)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.mode == "train_dist":
    os.environ["AMP_ADAPTIVE_TERRAIN"] = "1"
    os.environ["AMP_TERRAIN_BENCH"] = "0"
else:
    os.environ["AMP_ADAPTIVE_TERRAIN"] = "0"
    os.environ["AMP_TERRAIN_BENCH"] = "1"

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["train_dist", "controlled"], required=True)
parser.add_argument("--task", type=str, default="LeggedLab-Isaac-AMP-G1-v0")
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

CKPTS = [
    ("v2_s42", "/data/legged_lab/logs/rsl_rl/g1_amp/2026-12-17_17-24-17/model_2999.pt",
     dict(w_th=1.25, w_d=1.50, g_th=0.26, g_d=0.24, decay=0.80, lam_base=0.50, lam_max=0.78)),
    ("v2_s43", "/data/legged_lab/logs/rsl_rl/g1_amp/2026-12-22_11-30-25/model_2999.pt",
     dict(w_th=1.25, w_d=1.50, g_th=0.26, g_d=0.24, decay=0.80, lam_base=0.50, lam_max=0.78)),
    ("v2_s44", "/data/legged_lab/logs/rsl_rl/g1_amp/2026-12-24_17-55-47/model_2999.pt",
     dict(w_th=1.25, w_d=1.50, g_th=0.26, g_d=0.24, decay=0.80, lam_base=0.50, lam_max=0.78)),
    ("v1",     "/data/legged_lab/logs/rsl_rl/g1_amp/2026-12-17_14-02-11/model_2999.pt",
     dict(w_th=0.45, w_d=1.25, g_th=0.14, g_d=0.22, decay=0.88, lam_base=0.50, lam_max=0.92)),
]

CTRL_SCENS = [
    "c0_flat_walk",
    "c1_flat_turn360",
    "c2_flat_push3d",
    "c3_ice_turn",
    "c4_slope_11deg",
    "c5_curbs_push",
]


def get_policy_obs_tensor(obs):
    if isinstance(obs, dict):
        return obs["policy"]
    if hasattr(obs, "get"):
        return obs.get("policy")
    return obs


def gate_step(p_obs, ema, dones, gcfg):
    # Matches patch_adaptive_symvcamp.py exact observation slice (history=5)
    w_xy = torch.norm(p_obs[:, 12:14], dim=-1)
    tilt_xy = torch.norm(p_obs[:, 42:44], dim=-1)
    inst = torch.clamp((w_xy - gcfg["w_th"]) / gcfg["w_d"] + (tilt_xy - gcfg["g_th"]) / gcfg["g_d"], 0.0, 1.0)
    if ema is None or ema.shape != inst.shape:
        ema = inst.clone()
    else:
        ema = torch.maximum(inst, gcfg["decay"] * ema)
    if dones is not None:
        ema = torch.where(dones.bool().view(-1), torch.zeros_like(ema), ema)
    lam = gcfg["lam_base"] + (gcfg["lam_max"] - gcfg["lam_base"]) * ema
    return lam, inst, ema, w_xy, tilt_xy


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    os.makedirs(args_cli.out, exist_ok=True)
    env_cfg.seed = 42

    if args_cli.mode == "train_dist":
        N = 256
        steps = 600
        warmup = 50
        env_cfg.scene.num_envs = N
    else:
        M = 16
        N = M * len(CTRL_SCENS)
        steps = 750
        warmup = 0
        env_cfg.scene.num_envs = N
        env_cfg.episode_length_s = 120.0
        env_cfg.terminations.base_height = None
        try:
            env_cfg.events.push_robot.params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
            env_cfg.events.physics_material.params["static_friction_range"] = (0.85, 0.85)
            env_cfg.events.physics_material.params["dynamic_friction_range"] = (0.85, 0.85)
            env_cfg.events.reset_from_ref.params["height_offset"] = 0.12
        except Exception as e:
            print("[WARN] event override:", e, flush=True)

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
                "c0_flat_walk": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
                "c1_flat_turn360": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
                "c2_flat_push3d": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
                "c3_ice_turn": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0 / 6.0),
                "c4_slope_11deg": terrain_gen.HfPyramidSlopedTerrainCfg(
                    proportion=1.0 / 6.0, slope_range=(0.20, 0.21), platform_width=1.8, border_width=0.25
                ),
                "c5_curbs_push": terrain_gen.MeshRandomGridTerrainCfg(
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

    if args_cli.mode == "controlled":
        terrain = base_env.scene.terrain
        if hasattr(terrain, "terrain_origins"):
            t_origins = terrain.terrain_origins
            for s_idx in range(6):
                ids = torch.arange(s_idx * M, (s_idx + 1) * M, device=dev)
                row_ids = torch.arange(M, device=dev) % t_origins.shape[0]
                terrain.env_origins[ids] = t_origins[row_ids, s_idx]
        # Ice friction on Scenario 3
        try:
            mats = robot.root_physx_view.get_material_properties().clone()
            mats[3 * M:4 * M, :, 0] = 0.18
            mats[3 * M:4 * M, :, 1] = 0.18
            robot.root_physx_view.set_material_properties(mats.cpu(), torch.arange(N, dtype=torch.int32))
        except Exception as e:
            print("[WARN] ice set failed:", e, flush=True)
        try:
            term = base_env.command_manager.get_term("base_velocity")
            term.cfg.resampling_time_range = (1e9, 1e9)
            term.cfg.rel_standing_envs = 0.0
            term.cfg.heading_command = False
            term.is_standing_env[:] = False
            term.is_heading_env[:] = False
        except Exception:
            pass

    cls = agent_cfg.class_name
    runner = AMPRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device) if cls == "AMPRunner" \
        else OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    out_dict = {"dt": np.float32(dt), "mode": args_cli.mode}
    if args_cli.mode == "controlled":
        out_dict["scenarios"] = np.array(CTRL_SCENS, dtype=object)

    for tag, ckpt_path, gcfg in CKPTS:
        print(f"\n[PROBE:{args_cli.mode}] Loading {tag} -> {ckpt_path}", flush=True)
        runner.load(retrieve_file_path(ckpt_path), map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=dev)
        policy_nn = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))

        obs, _ = env.reset()
        if args_cli.mode == "controlled":
            try:
                term = base_env.command_manager.get_term("base_velocity")
                term.is_standing_env[:] = False
                term.is_heading_env[:] = False
            except Exception:
                pass
            cmd_target = torch.zeros((N, 3), device=dev, dtype=torch.float32)
            cmd_target[:, 0] = 1.0
            cmd_target[1 * M:2 * M, 2] = 0.50
            cmd_target[3 * M:4 * M, 2] = 0.50
            ever_fell = np.zeros(N, dtype=bool)

        ema = None
        if args_cli.mode == "train_dist":
            lams, w_all, t_all = [], [], []
            for st in range(steps):
                p_obs = get_policy_obs_tensor(obs).detach().clone()
                with torch.no_grad():
                    actions = policy(obs).detach().clone()
                obs, _, dones, _ = env.step(actions)
                if policy_nn is not None:
                    with torch.no_grad():
                        policy_nn.reset(dones)
                with torch.no_grad():
                    lam, inst, ema, w_xy, tilt_xy = gate_step(p_obs, ema, dones, gcfg)
                if st >= warmup:
                    lams.append(lam.cpu().numpy())
                    w_all.append(w_xy.cpu().numpy())
                    t_all.append(tilt_xy.cpu().numpy())
            lams = np.concatenate(lams)
            w_all = np.concatenate(w_all)
            t_all = np.concatenate(t_all)
            stats = dict(
                lam_mean=float(np.mean(lams)),
                lam_std=float(np.std(lams)),
                lam_median=float(np.median(lams)),
                lam_p90=float(np.percentile(lams, 90)),
                lam_p95=float(np.percentile(lams, 95)),
                dormant_pct=float(np.mean(lams <= gcfg["lam_base"] + 1e-5) * 100.0),
                active55_pct=float(np.mean(lams > 0.55) * 100.0),
                high70_pct=float(np.mean(lams >= 0.70) * 100.0),
                w_xy_mean=float(np.mean(w_all)),
                w_xy_p95=float(np.percentile(w_all, 95)),
                tilt_xy_mean=float(np.mean(t_all)),
                tilt_xy_p95=float(np.percentile(t_all, 95)),
            )
            print(
                f"  [{tag:6s}] lam_bar={stats['lam_mean']:.4f} ± {stats['lam_std']:.4f} "
                f"(med={stats['lam_median']:.3f}, p90={stats['lam_p90']:.3f}, p95={stats['lam_p95']:.3f}) | "
                f"dormant={stats['dormant_pct']:5.1f}% | >0.55={stats['active55_pct']:5.1f}% | >=0.70={stats['high70_pct']:5.1f}% | "
                f"w_xy={stats['w_xy_mean']:.2f}(p95={stats['w_xy_p95']:.2f}) tilt={stats['tilt_xy_mean']:.3f}(p95={stats['tilt_xy_p95']:.3f})",
                flush=True,
            )
            for k, v in stats.items():
                out_dict[f"{tag}_{k}"] = np.float32(v)
        else:
            lam_hist = np.zeros((steps, N), dtype=np.float32)
            w_hist = np.zeros((steps, N), dtype=np.float32)
            t_hist = np.zeros((steps, N), dtype=np.float32)
            fell_hist = np.zeros((steps, N), dtype=bool)
            for st in range(steps):
                t_sec = st * dt
                ramp = min(1.0, (st + 1) * dt / 1.0)
                cmd = base_env.command_manager.get_command("base_velocity")
                cmd[:, :3] = cmd_target * ramp

                # Deterministic push pulses matching controlled schedule
                if st in (200, 400, 600):  # 4.0s, 8.0s, 12.0s flat 3D push
                    ids = torch.arange(2 * M, 3 * M, device=dev)
                    vw = robot.data.root_vel_w[ids].clone()
                    sgn = 1.0 if st != 400 else -1.0
                    vw[:, 0] += sgn * 0.7
                    vw[:, 1] += sgn * 1.4
                    robot.write_root_velocity_to_sim(vw, env_ids=ids)
                if st in (250, 500):  # 5.0s, 10.0s ice turn push
                    ids = torch.arange(3 * M, 4 * M, device=dev)
                    vw = robot.data.root_vel_w[ids].clone()
                    sgn = 1.0 if st == 250 else -1.0
                    vw[:, 1] += sgn * 0.8
                    robot.write_root_velocity_to_sim(vw, env_ids=ids)
                if st in (300, 550):  # 6.0s, 11.0s curbs push
                    ids = torch.arange(5 * M, 6 * M, device=dev)
                    vw = robot.data.root_vel_w[ids].clone()
                    sgn = 1.0 if st == 300 else -1.0
                    vw[:, 1] += sgn * 1.2
                    robot.write_root_velocity_to_sim(vw, env_ids=ids)

                p_obs = get_policy_obs_tensor(obs).detach().clone()
                with torch.no_grad():
                    actions = policy(obs).detach().clone()
                obs, _, dones, _ = env.step(actions)
                if policy_nn is not None:
                    with torch.no_grad():
                        policy_nn.reset(dones)
                with torch.no_grad():
                    lam, inst, ema, w_xy, tilt_xy = gate_step(p_obs, ema, dones, gcfg)

                feet_min_z = torch.min(robot.data.body_pos_w[:, :, 2], dim=1)[0]
                local_h = (robot.data.root_pos_w[:, 2] - feet_min_z).cpu().numpy()
                dn = dones.cpu().numpy().astype(bool)
                ever_fell |= (dn | (local_h < 0.32))

                lam_hist[st] = lam.cpu().numpy()
                w_hist[st] = w_xy.cpu().numpy()
                t_hist[st] = tilt_xy.cpu().numpy()
                fell_hist[st] = ever_fell.copy()

            # Summarize per scenario (steady window after 2.0s = step >= 100)
            lam_mean_t = np.zeros((6, steps), dtype=np.float32)
            lam_p90_t = np.zeros((6, steps), dtype=np.float32)
            w_mean_t = np.zeros((6, steps), dtype=np.float32)
            t_mean_t = np.zeros((6, steps), dtype=np.float32)
            lam_rep = np.zeros((6, steps), dtype=np.float32)
            scen_mean_lam = np.zeros(6, dtype=np.float32)
            scen_dormant = np.zeros(6, dtype=np.float32)
            scen_surv = np.zeros(6, dtype=np.float32)
            for s_idx, s_name in enumerate(CTRL_SCENS):
                sl = slice(s_idx * M, (s_idx + 1) * M)
                for st in range(steps):
                    alive_mask = ~fell_hist[st, sl]
                    vals = lam_hist[st, sl][alive_mask] if np.any(alive_mask) else lam_hist[st, sl]
                    lam_mean_t[s_idx, st] = float(np.mean(vals))
                    lam_p90_t[s_idx, st] = float(np.percentile(vals, 90))
                    wvals = w_hist[st, sl][alive_mask] if np.any(alive_mask) else w_hist[st, sl]
                    tvals = t_hist[st, sl][alive_mask] if np.any(alive_mask) else t_hist[st, sl]
                    w_mean_t[s_idx, st] = float(np.mean(wvals))
                    t_mean_t[s_idx, st] = float(np.mean(tvals))
                # Pick first surviving env as clean representative trace
                surv_ids = np.where(~ever_fell[sl])[0]
                pick = int(surv_ids[0]) if len(surv_ids) > 0 else 0
                lam_rep[s_idx] = lam_hist[:, s_idx * M + pick]
                steady_mask = ~fell_hist[100:, sl]
                s_vals = lam_hist[100:, sl][steady_mask] if np.any(steady_mask) else lam_hist[100:, sl]
                scen_mean_lam[s_idx] = float(np.mean(s_vals))
                scen_dormant[s_idx] = float(np.mean(s_vals <= gcfg["lam_base"] + 1e-5) * 100.0)
                scen_surv[s_idx] = float(np.mean(~ever_fell[sl]) * 100.0)
                print(
                    f"  [{tag:6s}] {s_name:16s} | mean_lam={scen_mean_lam[s_idx]:.4f} | "
                    f"dormant={scen_dormant[s_idx]:5.1f}% | surv={scen_surv[s_idx]:5.1f}% | "
                    f"w_xy_avg={np.mean(w_mean_t[s_idx, 100:]):.2f} tilt_avg={np.mean(t_mean_t[s_idx, 100:]):.3f}",
                    flush=True,
                )
            out_dict[f"{tag}_lam_mean_t"] = lam_mean_t
            out_dict[f"{tag}_lam_p90_t"] = lam_p90_t
            out_dict[f"{tag}_w_mean_t"] = w_mean_t
            out_dict[f"{tag}_t_mean_t"] = t_mean_t
            out_dict[f"{tag}_lam_rep"] = lam_rep
            out_dict[f"{tag}_scen_mean_lam"] = scen_mean_lam
            out_dict[f"{tag}_scen_dormant"] = scen_dormant
            out_dict[f"{tag}_scen_surv"] = scen_surv

    out_path = os.path.join(args_cli.out, f"gate_probe_{args_cli.mode}.npz")
    np.savez_compressed(out_path, **out_dict)
    print(f"\nSAVED -> {out_path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
