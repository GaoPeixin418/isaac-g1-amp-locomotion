# -*- coding: utf-8 -*-
"""360° 平面转向行走与闭合轨迹评估 (360-degree planar steering & closed-loop probe).

一次 Kit 启动同时在 4 个并行无扰动环境中测试拟人直走+转向轨迹 (steps=1800, 36s @ 50Hz)：
  * env 0 [ccw_circle_360] : 恒定开环角速度圆周 (vx=1.0 m/s, wz=+0.50 rad/s, 逆时针画圆)
  * env 1 [cw_circle_360]  : 恒定开环角速度圆周 (vx=1.0 m/s, wz=-0.50 rad/s, 顺时针画圆，与 env 0 精确镜像)
  * env 2 [figure8_closed] : 航向闭环 8 字形双 360° 环：
      0-3s 直走 -> 3-17s 连续 4x(+90°) 逆时针 360° -> 17-20s 直走 -> 20-34s 连续 4x(-90°) 顺时针 360° -> 34-36s 直走
  * env 3 [square_360]     : 方形闭合 360° 路线：4 段 (直走 4s + 90° 左转 4s)

输出：
  <out>/traj360_<tag>.npz，记录每步世界系 root_pos_w(x,y,z)、heading_w(yaw)、
  root_lin_vel_b(vx,vy)、root_ang_vel_b(wz)、cmd(vx,vy,wz)、dones。
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="360-degree planar steering trajectory probe")
parser.add_argument("--task", type=str, default="LeggedLab-Isaac-AMP-G1-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--steps", type=int, default=1800)
parser.add_argument("--out", type=str, default="/data/eval_out")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.runners import AMPRunner, OnPolicyRunner  # noqa: E402
import legged_lab.tasks  # noqa: F401,E402


def wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    N = 4
    os.makedirs(args_cli.out, exist_ok=True)
    env_cfg.scene.num_envs = N
    env_cfg.seed = 42
    # 训练配置 episode_length_s=20 s 会在第 999 步把所有 env 超时重置（位置/航向瞬移），
    # 36 s 的轨迹会被腰斩。评测必须把回合时长拉长，否则 20 s 之后的 (X,Y,yaw) 数据全部作废。
    env_cfg.episode_length_s = 120.0

    try:
        env_cfg.events.push_robot.params["velocity_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)
        }
    except Exception:
        pass

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    resume_path = retrieve_file_path(args_cli.checkpoint)
    cls = agent_cfg.class_name
    runner = AMPRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device) if cls == "AMPRunner" \
        else OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    dt = float(base_env.step_dt)
    dev = base_env.device

    try:
        term = base_env.command_manager.get_term("base_velocity")
        term.cfg.resampling_time_range = (1e9, 1e9)
        term.cfg.rel_standing_envs = 0.0
        term.cfg.heading_command = False
        try:
            term.is_standing_env[:] = False
        except Exception:
            pass
        try:
            term.is_heading_env[:] = False
        except Exception:
            pass
        term.cfg.ranges.lin_vel_x = (-2.0, 4.0)
        term.cfg.ranges.lin_vel_y = (-2.0, 2.0)
        term.cfg.ranges.ang_vel_z = (-2.0, 2.0)
    except Exception as exc:
        print(f"[WARN] term setup: {exc}", flush=True)

    # Record initial world origin & heading of each env so trajectories start at (0,0,yaw=0)
    obs = env.get_observations()
    origin_xy = robot.data.root_pos_w[:, :2].clone()
    init_yaw = robot.data.heading_w.clone()

    # Figure-8 heading schedule for env 2: [(t_end, d_yaw)]
    fig8_segs = [
        (3.0, 0.0),
        (6.5, 0.5 * math.pi), (10.0, 0.5 * math.pi), (13.5, 0.5 * math.pi), (17.0, 0.5 * math.pi),
        (20.0, 0.0),
        (23.5, -0.5 * math.pi), (27.0, -0.5 * math.pi), (30.5, -0.5 * math.pi), (34.0, -0.5 * math.pi),
        (36.5, 0.0),
    ]
    # Square-360 heading schedule for env 3: 4 sides x (4.5s straight/turn)
    sq_segs = [
        (4.0, 0.0),
        (12.0, 0.5 * math.pi),
        (20.0, 0.5 * math.pi),
        (28.0, 0.5 * math.pi),
        (36.5, 0.5 * math.pi),
    ]
    seg_idx_2, seg_idx_3 = -1, -1
    tgt_yaw_2 = float(init_yaw[2].item())
    tgt_yaw_3 = float(init_yaw[3].item())
    vx_cur = 0.0

    records = {
        "rel_x": [], "rel_y": [], "root_z": [], "yaw": [],
        "act_vx": [], "act_vy": [], "act_wz": [], "cmd_rb": [], "dones": [],
    }

    t0 = time.time()
    for step in range(args_cli.steps):
        t = (step + 1) * dt
        # Smooth 1.0 m/s ramp over first 1.0s (rate = 1.0 m/s^2) to prevent step-input stumble
        vx_cur = min(1.0, vx_cur + 1.0 * dt)

        yaw_now = robot.data.heading_w
        # Env 2 figure-8 target yaw update
        s2 = len(fig8_segs) - 1
        for idx, (te, _) in enumerate(fig8_segs):
            if t <= te:
                s2 = idx
                break
        if s2 != seg_idx_2:
            seg_idx_2 = s2
            tgt_yaw_2 += fig8_segs[s2][1]

        # Env 3 square target yaw update
        s3 = len(sq_segs) - 1
        for idx, (te, _) in enumerate(sq_segs):
            if t <= te:
                s3 = idx
                break
        if s3 != seg_idx_3:
            seg_idx_3 = s3
            tgt_yaw_3 += sq_segs[s3][1]

        wz_2 = float(torch.clamp(0.8 * wrap_to_pi(torch.tensor(tgt_yaw_2, device=dev) - yaw_now[2]), -0.8, 0.8).item())
        wz_3 = float(torch.clamp(0.8 * wrap_to_pi(torch.tensor(tgt_yaw_3, device=dev) - yaw_now[3]), -0.8, 0.8).item())

        # Env 0/1: 2s straight warmup, then constant +/-0.50 rad/s open-loop circle for 34s (~2+ loops!)
        wz_circle = 0.50 if t >= 2.0 else 0.0

        cmd = base_env.command_manager.get_command("base_velocity")
        cmd[:, 0] = vx_cur
        cmd[:, 1] = 0.0
        cmd[0, 2] = wz_circle
        cmd[1, 2] = -wz_circle
        cmd[2, 2] = wz_2
        cmd[3, 2] = wz_3
        cmd_snap = cmd[:, :3].detach().clone()

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if policy_nn is not None:
                policy_nn.reset(dones)

            # Rotate relative world displacement by -init_yaw so every env starts at (0,0) facing +X
            rel_w = robot.data.root_pos_w[:, :2] - origin_xy
            c0, s0 = torch.cos(-init_yaw), torch.sin(-init_yaw)
            rx = rel_w[:, 0] * c0 - rel_w[:, 1] * s0
            ry = rel_w[:, 0] * s0 + rel_w[:, 1] * c0

            records["rel_x"].append(rx.cpu().numpy())
            records["rel_y"].append(ry.cpu().numpy())
            records["root_z"].append(robot.data.root_pos_w[:, 2].cpu().numpy())
            records["yaw"].append((robot.data.heading_w - init_yaw).cpu().numpy())
            records["act_vx"].append(robot.data.root_lin_vel_b[:, 0].cpu().numpy())
            records["act_vy"].append(robot.data.root_lin_vel_b[:, 1].cpu().numpy())
            records["act_wz"].append(robot.data.root_ang_vel_b[:, 2].cpu().numpy())
            records["cmd_rb"].append(cmd_snap.cpu().numpy())
            records["dones"].append(dones.cpu().numpy())

        if step % 300 == 0:
            print(f"[TRAJ360] step {step}/{args_cli.steps} ({time.time()-t0:.0f}s)", flush=True)

    arr = {k: np.stack(v, axis=0) for k, v in records.items()}
    tag = os.path.basename(resume_path).replace(".pt", "")
    npz = os.path.join(args_cli.out, f"traj360_{tag}.npz")
    modes = np.array(["ccw_circle_360", "cw_circle_360", "figure8_closed", "square_360"], dtype=object)
    np.savez_compressed(npz, dt=dt, modes=modes, steps=args_cli.steps, **arr)
    print(f"[TRAJ360] saved -> {npz}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
