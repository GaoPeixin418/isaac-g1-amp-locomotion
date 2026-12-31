# -*- coding: utf-8 -*-
"""Zero-shot Cross-Engine Sim2Sim Benchmark: Isaac Lab (PhysX) -> MuJoCo.
Evaluates trained Unitree G1 29-DOF policies directly in MuJoCo (scene_29dof.xml)
with exact PhysX-BFS <-> MuJoCo-DFS joint mapping, exact PD gains, and 5-frame
495-dim observation history.

Scenarios per checkpoint (zero-shot, no retuning):
  1) flat_walk_10      : 20s straight walking at vx=1.0 m/s (survival, VelMAE, LegAI)
  2) turn_ccw_cw       : 20s CCW (+0.5) & CW (-0.5) turning (survival, yaw symmetry)
  3) push_recovery_12  : 10 trials x 20s walking + ±1.2 m/s lateral pushes every 3.0s
  4) slippery_push     : 10 trials x 20s on low-friction floor (mu=0.25) + ±0.8 m/s pushes

Writes docs/data/mujoco_sim2sim_summary.csv.
"""
import csv
import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import mujoco

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML_PATH = os.path.join(REPO, "sim2sim", "g1", "scene_29dof.xml")
OUT_CSV = os.path.join(REPO, "docs", "data", "mujoco_sim2sim_summary.csv")

# Exact 29-DOF Isaac Lab PhysX BFS joint order (verified against g1_sym.py)
LAB_JOINT_NAMES = [
    "left_hip_pitch_joint",       # 0
    "right_hip_pitch_joint",      # 1
    "waist_yaw_joint",            # 2
    "left_hip_roll_joint",        # 3
    "right_hip_roll_joint",       # 4
    "waist_roll_joint",           # 5
    "left_hip_yaw_joint",         # 6
    "right_hip_yaw_joint",        # 7
    "waist_pitch_joint",          # 8
    "left_knee_joint",            # 9
    "right_knee_joint",           # 10
    "left_shoulder_pitch_joint",  # 11
    "right_shoulder_pitch_joint", # 12
    "left_ankle_pitch_joint",     # 13
    "right_ankle_pitch_joint",    # 14
    "left_shoulder_roll_joint",   # 15
    "right_shoulder_roll_joint",  # 16
    "left_ankle_roll_joint",      # 17
    "right_ankle_roll_joint",     # 18
    "left_shoulder_yaw_joint",    # 19
    "right_shoulder_yaw_joint",   # 20
    "left_elbow_joint",           # 21
    "right_elbow_joint",          # 22
    "left_wrist_roll_joint",      # 23
    "right_wrist_roll_joint",     # 24
    "left_wrist_pitch_joint",     # 25
    "right_wrist_pitch_joint",    # 26
    "left_wrist_yaw_joint",       # 27
    "right_wrist_yaw_joint",      # 28
]

LEG_PAIRS = [(0, 1), (3, 4), (6, 7), (9, 10), (13, 14), (17, 18)]

# Exact UNITREE_G1_29DOF_CFG default joint positions & PD gains (from unitree.py)
DEFAULT_POS_MAP = {
    "left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3, "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": 0.3, "right_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint": 0.97, "right_elbow_joint": 0.97,
    "left_wrist_roll_joint": 0.15, "right_wrist_roll_joint": -0.15,
}


def get_pd_params(jname):
    if "hip_pitch" in jname or "hip_yaw" in jname:
        return 100.0, 2.0, 88.0
    if "hip_roll" in jname:
        return 100.0, 2.0, 139.0
    if "knee" in jname:
        return 150.0, 4.0, 139.0
    if "waist_yaw" in jname:
        return 200.0, 5.0, 88.0
    if "waist_roll" in jname or "waist_pitch" in jname:
        return 40.0, 5.0, 25.0
    if "ankle" in jname:
        return 40.0, 2.0, 25.0
    if "wrist_pitch" in jname or "wrist_yaw" in jname:
        return 40.0, 1.0, 5.0
    return 40.0, 1.0, 25.0  # shoulder, elbow, wrist_roll


class ActorMLP(nn.Module):
    def __init__(self, obs_dim=495, act_dim=29):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_policy(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    actor = ActorMLP()
    actor_sd = {k.replace("actor.", "net."): v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd)
    actor.eval()
    return actor


def quat_to_rotmat(q):
    """w, x, y, z -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def root_local_rot_tan_norm(quat_wxyz):
    """Exact match to Isaac Lab observations.root_local_rot_tan_norm."""
    w, x, y, z = quat_wxyz
    # Yaw angle
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = math.cos(-0.5 * yaw), math.sin(-0.5 * yaw)
    # q_local = q_yaw_inv * q
    lw = cy * w - sy * z
    lx = cy * x - sy * y
    ly = cy * y + sy * x
    lz = cy * z + sy * w
    R = quat_to_rotmat((lw, lx, ly, lz))
    return np.concatenate([R[:, 0], R[:, 2]]).astype(np.float32)


def get_yaw(quat_wxyz):
    w, x, y, z = quat_wxyz
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def run_episode(model, policy, cmd_fn, duration_s=20.0, friction=1.0, push_fn=None):
    data = mujoco.MjData(model)
    # Set floor friction (geom 0 is floor in scene_29dof.xml)
    orig_fric = model.geom_friction[0].copy()
    model.geom_friction[0, 0] = friction

    # Build exact name-based mapping: lab_idx -> (qpos_adr, dof_adr, act_id)
    lab_qpos_idx = []
    lab_qvel_idx = []
    lab_act_idx = []
    kp_lab = np.zeros(29, dtype=np.float64)
    kd_lab = np.zeros(29, dtype=np.float64)
    lim_lab = np.zeros(29, dtype=np.float64)
    def_lab = np.zeros(29, dtype=np.float64)

    act_name_to_id = {}
    for a_id in range(model.nu):
        j_id = model.actuator_trnid[a_id, 0]
        act_name_to_id[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id)] = a_id

    for i, jn in enumerate(LAB_JOINT_NAMES):
        j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        lab_qpos_idx.append(model.jnt_qposadr[j_id])
        lab_qvel_idx.append(model.jnt_dofadr[j_id])
        lab_act_idx.append(act_name_to_id[jn])
        kp_lab[i], kd_lab[i], lim_lab[i] = get_pd_params(jn)
        def_lab[i] = DEFAULT_POS_MAP.get(jn, 0.0)

    lab_qpos_idx = np.array(lab_qpos_idx)
    lab_qvel_idx = np.array(lab_qvel_idx)
    lab_act_idx = np.array(lab_act_idx)

    # Reset robot to default standing pose
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.795]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[lab_qpos_idx] = def_lab
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sim_dt = 0.005  # 200 Hz
    model.opt.timestep = sim_dt
    decimation = 4  # 50 Hz policy
    ctrl_dt = sim_dt * decimation
    n_steps = int(round(duration_s / ctrl_dt))

    # 5-frame per-term history buffers (oldest -> newest)
    H = 5
    h_ang = np.zeros((H, 3), dtype=np.float32)
    h_rot = np.zeros((H, 6), dtype=np.float32)
    h_cmd = np.zeros((H, 3), dtype=np.float32)
    h_q = np.tile(def_lab.astype(np.float32), (H, 1))
    h_dq = np.zeros((H, 29), dtype=np.float32)
    h_act = np.zeros((H, 29), dtype=np.float32)
    last_act = np.zeros(29, dtype=np.float32)

    # Fill initial rot history
    init_rot = root_local_rot_tan_norm(data.qpos[3:7])
    h_rot[:] = init_rot

    vx_log, cmdx_log, yaw_log, tau_log, jp_log = [], [], [], [], []
    fell_t = duration_s

    for step in range(n_steps):
        t = step * ctrl_dt
        cmd = np.array(cmd_fn(t), dtype=np.float32)

        # Optional push shock
        if push_fn is not None:
            dv = push_fn(step, t)
            if dv is not None:
                data.qvel[0:3] += dv

        # Build observations
        quat = data.qpos[3:7]
        R_wb = quat_to_rotmat(quat)
        ang_vel_b = data.qvel[3:6].astype(np.float32)  # MuJoCo freejoint qvel[3:6] is already in body frame!
        lin_vel_b = (R_wb.T @ data.qvel[0:3]).astype(np.float32)
        rot_tn = root_local_rot_tan_norm(quat)
        q_lab = data.qpos[lab_qpos_idx].astype(np.float32)
        dq_lab = data.qvel[lab_qvel_idx].astype(np.float32)

        h_ang = np.roll(h_ang, -1, axis=0); h_ang[-1] = ang_vel_b
        h_rot = np.roll(h_rot, -1, axis=0); h_rot[-1] = rot_tn
        h_cmd = np.roll(h_cmd, -1, axis=0); h_cmd[-1] = cmd
        h_q = np.roll(h_q, -1, axis=0); h_q[-1] = q_lab
        h_dq = np.roll(h_dq, -1, axis=0); h_dq[-1] = dq_lab
        h_act = np.roll(h_act, -1, axis=0); h_act[-1] = last_act

        obs = np.concatenate([
            h_ang.reshape(-1),
            h_rot.reshape(-1),
            h_cmd.reshape(-1),
            h_q.reshape(-1),
            h_dq.reshape(-1),
            h_act.reshape(-1),
        ])
        with torch.no_grad():
            act = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        act = np.clip(act, -10.0, 10.0)
        last_act = act.astype(np.float32)

        q_target = def_lab + 0.25 * act
        step_tau = np.zeros(29, dtype=np.float64)
        for _ in range(decimation):
            q_cur = data.qpos[lab_qpos_idx]
            dq_cur = data.qvel[lab_qvel_idx]
            tau = np.clip(kp_lab * (q_target - q_cur) - kd_lab * dq_cur, -lim_lab, lim_lab)
            data.ctrl[lab_act_idx] = tau
            mujoco.mj_step(model, data)
            step_tau = tau

        vx_log.append(float(lin_vel_b[0]))
        cmdx_log.append(float(cmd[0]))
        yaw_log.append(get_yaw(data.qpos[3:7]))
        tau_log.append(step_tau.copy())
        jp_log.append(q_lab.copy())

        # Check fall: pelvis height < 0.42m or severe tilt (R[2,2] < 0.45)
        z_pelvis = float(data.qpos[2])
        upright = float(quat_to_rotmat(data.qpos[3:7])[2, 2])
        if z_pelvis < 0.42 or upright < 0.45:
            fell_t = t
            break

    model.geom_friction[0] = orig_fric
    survived = (fell_t >= duration_s - 0.05)

    # Steady-state metrics (after 3.0s)
    n0 = min(150, len(vx_log) // 3)
    vel_mae = float(np.mean(np.abs(np.array(vx_log[n0:]) - np.array(cmdx_log[n0:])))) if len(vx_log) > n0 else 9.9
    tau_arr = np.array(tau_log[n0:]) if len(tau_log) > n0 else np.zeros((1, 29))
    rms = np.sqrt(np.mean(tau_arr ** 2, axis=0))
    leg_ai = float(np.mean([abs(rms[l] - rms[r]) / (0.5 * (rms[l] + rms[r]) + 1e-9) * 100.0 for l, r in LEG_PAIRS]))
    uy = np.degrees(np.unwrap(yaw_log)) if len(yaw_log) > 1 else np.array([0.0])
    net_yaw = float(uy[-1] - uy[0])
    jp_arr = np.array(jp_log[n0:]) if len(jp_log) > n0 else np.zeros((1, 29))
    return {"survived": survived, "time": fell_t, "vel_mae": vel_mae, "leg_ai": leg_ai, "net_yaw": net_yaw, "jp": jp_arr}


def main():
    import re
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from naturalness_mmd_ks import load_ref, ks_stat
    ref_dof, ref_speed = load_ref(r"D:\Projects\lafan1_ref\walk_and_run")
    m_ref = (ref_speed >= 0.65) & (ref_speed <= 1.35)
    ref_10 = ref_dof[m_ref]
    TRUE_LEG = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18]

    g1_xml = os.path.join(REPO, "sim2sim", "g1", "g1_29dof.xml")
    s_xml = open(g1_xml, "r", encoding="utf-8").read()
    if "actuatorfrc" in s_xml or 'autolimits="true"' not in s_xml:
        s_xml = re.sub(r'\s+actuatorfrc\w+="[^"]*"', "", s_xml)
        if 'autolimits="true"' not in s_xml:
            s_xml = s_xml.replace("<compiler ", '<compiler autolimits="true" ', 1)
        open(g1_xml, "w", encoding="utf-8").write(s_xml)
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    specs = [
        ("AMP-Base-3000 (Flat)", "backup/checkpoints/amp_base_s42_3000/model_2999.pt"),
        ("AMP-Base-3000 (Flat, s43)", "backup/checkpoints/amp_base_s43_3000/model_2999.pt"),
        ("AMP-Base-3000 (Flat, s44)", "backup/checkpoints/amp_base_s44_3000/model_2999.pt"),
        ("Sym-82D-3000 (Flat)", "backup/checkpoints/sym82d_s42_3000/model_2999.pt"),
        ("Sym-82D-3000 (Flat, s43)", "backup/checkpoints/sym82d_s43_3000/model_2999.pt"),
        ("Sym-82D-3000 (Flat, s44)", "backup/checkpoints/sym82d_s44_3000/model_2999.pt"),
        ("Cond-82D-3000 (Flat)", "backup/checkpoints/cond82d_s42_3000/model_2999.pt"),
        ("Cond-82D-3000 (Flat, s43)", "backup/checkpoints/cond82d_s43_3000/model_2999.pt"),
        ("Cond-82D-3000 (Flat, s44)", "backup/checkpoints/cond82d_s44_3000/model_2999.pt"),
        ("Sym-VCAMP-3000 (Flat)", "backup/checkpoints/symcamp_s42_3000/model_2999.pt"),
        ("Sym-VCAMP-3000 (Flat, s43)", "backup/checkpoints/symcamp_s43_3000/model_2999.pt"),
        ("Sym-VCAMP-3000 (Flat, s44)", "backup/checkpoints/symcamp_s44_3000/model_2999.pt"),
        ("Fixed-lam 0.50 Terrain v2 (s42)", "backup/checkpoints/fixedlam_v2_s42_3000/model_2999.pt"),
        ("Fixed-lam 0.50 Terrain v2 (s43)", "backup/checkpoints/fixedlam_v2_s43_3000/model_2999.pt"),
        ("Fixed-lam 0.50 Terrain v2 (s44)", "backup/checkpoints/fixed_lam050_s44_3000/model_2999.pt"),
        ("Fixed-lam 0.65 Terrain v2 (s42)", "backup/checkpoints/fixedlam065_s42_3000/model_2999.pt"),
        ("Fixed-lam 0.65 Terrain v2 (s43)", "backup/checkpoints/fixed_lam065_s43_3000/model_2999.pt"),
        ("Fixed-lam 0.65 Terrain v2 (s44)", "backup/checkpoints/fixed_lam065_s44_3000/model_2999.pt"),
        ("Fixed-lam 0.78 Terrain v2 (s42)", "backup/checkpoints/fixedlam078_s42_3000/model_2999.pt"),
        ("Fixed-lam 0.78 Terrain v2 (s43)", "backup/checkpoints/fixed_lam078_s43_3000/model_2999.pt"),
        ("Fixed-lam 0.78 Terrain v2 (s44)", "backup/checkpoints/fixed_lam078_s44_3000/model_2999.pt"),
        ("Adaptive Sym-VCAMP v2 (s42)", "backup/checkpoints/adaptive_v2_s42_3000/model_2999.pt"),
        ("Adaptive Sym-VCAMP v2 (s43)", "backup/checkpoints/adaptive_v2_s43_3000/model_2999.pt"),
        ("Adaptive Sym-VCAMP v2 (s44)", "backup/checkpoints/adaptive_v2_s44_3000/model_2999.pt"),
    ]

    # Reuse already-computed rows in OUT_CSV if present so incremental runs are fast
    existing = {}
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing[r["model"]] = r

    rows = []
    for name, rel_ckpt in specs:
        if name in existing and os.environ.get("FORCE_ALL_MJ") != "1":
            rows.append(existing[name])
            print(f"[CACHED] {name}", flush=True)
            continue
        ckpt = os.path.join(REPO, rel_ckpt)
        if not os.path.exists(ckpt):
            print("SKIP missing:", ckpt)
            continue
        pol = load_policy(ckpt)
        # 1) Flat 1.0 m/s walk (20s) + MuJoCo KS_leg12
        r_walk = run_episode(model, pol, lambda t: (min(1.0, t / 1.0), 0.0, 0.0), duration_s=20.0, friction=1.0)
        ks_mj = float(np.mean([ks_stat(r_walk["jp"][:, k], ref_10[:, k]) for k in TRUE_LEG]))
        # 2) CCW & CW turn (20s)
        r_ccw = run_episode(model, pol, lambda t: (min(1.0, t / 1.0), 0.0, 0.5 if t >= 2.0 else 0.0), duration_s=20.0, friction=1.0)
        r_cw = run_episode(model, pol, lambda t: (min(1.0, t / 1.0), 0.0, -0.5 if t >= 2.0 else 0.0), duration_s=20.0, friction=1.0)
        # 3) Push recovery: 10 trials x 20s, ±1.2 m/s lateral push every 3.0s
        push12_surv = []
        for tr in range(10):
            rng = np.random.default_rng(100 + tr)
            dirs = rng.choice([-1.0, 1.0], size=10)
            def _pfn(step, t, _dirs=dirs, _rng=rng):
                if step >= 100 and (step - 100) % 150 == 0:
                    k = ((step - 100) // 150) % len(_dirs)
                    return np.array([_rng.uniform(-0.3, 0.3), _dirs[k] * 1.20, 0.0])
                return None
            rp = run_episode(model, pol, lambda t: (min(1.0, t / 1.0), 0.0, 0.0), duration_s=20.0, friction=1.0, push_fn=_pfn)
            push12_surv.append(float(rp["survived"]))
        # 4) Extreme Push recovery: 10 trials x 20s, ±1.8 m/s lateral push every 3.0s
        push18_surv, push18_t = [], []
        for tr in range(10):
            rng = np.random.default_rng(300 + tr)
            dirs = rng.choice([-1.0, 1.0], size=10)
            def _p18(step, t, _dirs=dirs, _rng=rng):
                if step >= 100 and (step - 100) % 150 == 0:
                    k = ((step - 100) // 150) % len(_dirs)
                    return np.array([_rng.uniform(-0.4, 0.4), _dirs[k] * 1.80, 0.0])
                return None
            rp = run_episode(model, pol, lambda t: (min(1.0, t / 1.0), 0.0, 0.0), duration_s=20.0, friction=1.0, push_fn=_p18)
            push18_surv.append(float(rp["survived"]))
            push18_t.append(rp["time"])
        # 5) Ultra-slippery ice (mu=0.15) + ±1.0 m/s pushes (10 trials x 20s)
        ice_surv, ice_t = [], []
        for tr in range(10):
            rng = np.random.default_rng(400 + tr)
            dirs = rng.choice([-1.0, 1.0], size=10)
            def _ice(step, t, _dirs=dirs):
                if step >= 100 and (step - 100) % 150 == 0:
                    k = ((step - 100) // 150) % len(_dirs)
                    return np.array([0.0, _dirs[k] * 1.00, 0.0])
                return None
            rs = run_episode(model, pol, lambda t: (min(1.0, t / 1.0), 0.0, 0.0), duration_s=20.0, friction=0.15, push_fn=_ice)
            ice_surv.append(float(rs["survived"]))
            ice_t.append(rs["time"])

        row = {
            "model": name,
            "walk_time_s": round(r_walk["time"], 2),
            "walk_vel_mae": round(r_walk["vel_mae"], 3),
            "walk_legAI_pct": round(r_walk["leg_ai"], 2),
            "mj_ks_leg12": round(ks_mj, 3),
            "ccw_yaw_deg": round(r_ccw["net_yaw"], 1),
            "cw_yaw_deg": round(r_cw["net_yaw"], 1),
            "push12_surv_pct": round(100.0 * np.mean(push12_surv), 1),
            "push18_surv_pct": round(100.0 * np.mean(push18_surv), 1),
            "push18_time_s": round(float(np.mean(push18_t)), 2),
            "ice015_surv_pct": round(100.0 * np.mean(ice_surv), 1),
            "ice015_time_s": round(float(np.mean(ice_t)), 2),
        }
        rows.append(row)
        print(f"{name:28s} | MAE={row['walk_vel_mae']:.3f} LegAI={row['walk_legAI_pct']:4.2f}% KS={row['mj_ks_leg12']:.3f} "
              f"| Turn={row['ccw_yaw_deg']:+6.1f}/{row['cw_yaw_deg']:+6.1f} "
              f"| P1.2={row['push12_surv_pct']:5.1f}% | P1.8={row['push18_surv_pct']:5.1f}% ({row['push18_time_s']:4.1f}s) "
              f"| Ice0.15={row['ice015_surv_pct']:5.1f}% ({row['ice015_time_s']:4.1f}s)", flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Wrote", OUT_CSV)


if __name__ == "__main__":
    main()
