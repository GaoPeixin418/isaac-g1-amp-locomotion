# -*- coding: utf-8 -*-
"""Zero-shot MuJoCo Sim2Real Gap Stress Suite (12 Terrain-Trained Models).

Evaluates all 4 terrain-trained 3-seed groups (Fixed-lam in {0.50, 0.65, 0.78}
and Adaptive Sym-VCAMP v2; 12 checkpoints total) under three physical
Sim2Real mismatch axes (zero fine-tuning, no PD retuning):
  1) Actuator action latency : 0, 10, 20, 30, 40 ms (FIFO at 200 Hz sim_dt)
  2) Sensor noise injection  : 0x, 1x, 2x, 3x typical IMU + encoder Gaussian noise
  3) Motor torque derating   : 100%, 90%, 80%, 70% torque output scaling

Base protocol per setting: 5 deterministic trials x 15.0 s walking at vx=1.0 m/s
with alternating ±1.0 m/s lateral pushes at t=3.0s, 7.0s, 11.0s.

Writes docs/data/mujoco_sim2real_gap_stress.csv.
"""
import collections
import csv
import os
import re
import sys
import numpy as np
import torch
import mujoco
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from eval_mujoco_sim2sim import (
    XML_PATH, LAB_JOINT_NAMES, DEFAULT_POS_MAP,
    get_pd_params, load_policy, quat_to_rotmat, root_local_rot_tan_norm,
)

OUT_CSV = os.path.join(REPO, "docs", "data", "mujoco_sim2real_gap_stress.csv")

MODELS = [
    ("Fixed-lam-0.50", 42, "backup/checkpoints/fixedlam_v2_s42_3000/model_2999.pt"),
    ("Fixed-lam-0.50", 43, "backup/checkpoints/fixedlam_v2_s43_3000/model_2999.pt"),
    ("Fixed-lam-0.50", 44, "backup/checkpoints/fixed_lam050_s44_3000/model_2999.pt"),
    ("Fixed-lam-0.65", 42, "backup/checkpoints/fixedlam065_s42_3000/model_2999.pt"),
    ("Fixed-lam-0.65", 43, "backup/checkpoints/fixed_lam065_s43_3000/model_2999.pt"),
    ("Fixed-lam-0.65", 44, "backup/checkpoints/fixed_lam065_s44_3000/model_2999.pt"),
    ("Fixed-lam-0.78", 42, "backup/checkpoints/fixedlam078_s42_3000/model_2999.pt"),
    ("Fixed-lam-0.78", 43, "backup/checkpoints/fixed_lam078_s43_3000/model_2999.pt"),
    ("Fixed-lam-0.78", 44, "backup/checkpoints/fixed_lam078_s44_3000/model_2999.pt"),
    ("Adaptive-v2",    42, "backup/checkpoints/adaptive_v2_s42_3000/model_2999.pt"),
    ("Adaptive-v2",    43, "backup/checkpoints/adaptive_v2_s43_3000/model_2999.pt"),
    ("Adaptive-v2",    44, "backup/checkpoints/adaptive_v2_s44_3000/model_2999.pt"),
]

# Precomputed joint mapping helper
def build_mapping(model):
    lab_qpos_idx, lab_qvel_idx, lab_act_idx = [], [], []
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
    return (np.array(lab_qpos_idx), np.array(lab_qvel_idx), np.array(lab_act_idx),
            kp_lab, kd_lab, lim_lab, def_lab)


def run_trial(model, mapping, policy, trial_seed, delay_ms=0, noise_scale=0.0, torque_scale=1.0, duration_s=15.0):
    lab_qpos_idx, lab_qvel_idx, lab_act_idx, kp_lab, kd_lab, lim_lab, def_lab = mapping
    rng = np.random.default_rng(trial_seed)
    data = mujoco.MjData(model)
    model.geom_friction[0, 0] = 1.0
    sim_dt = 0.005
    model.opt.timestep = sim_dt
    decimation = 4
    ctrl_dt = sim_dt * decimation
    n_steps = int(round(duration_s / ctrl_dt))

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.795]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[lab_qpos_idx] = def_lab
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    H = 5
    h_ang = np.zeros((H, 3), dtype=np.float32)
    h_rot = np.tile(root_local_rot_tan_norm(data.qpos[3:7]), (H, 1))
    h_cmd = np.zeros((H, 3), dtype=np.float32)
    h_q = np.tile(def_lab.astype(np.float32), (H, 1))
    h_dq = np.zeros((H, 29), dtype=np.float32)
    h_act = np.zeros((H, 29), dtype=np.float32)
    last_act = np.zeros(29, dtype=np.float32)

    delay_substeps = int(round(delay_ms / (sim_dt * 1000.0)))
    q_buf = collections.deque([def_lab.copy() for _ in range(delay_substeps + 1)], maxlen=delay_substeps + 1)

    push_steps = {150: 1.0, 350: -1.0, 550: 1.0}  # t=3.0s, 7.0s, 11.0s
    sign_flip = rng.choice([-1.0, 1.0])
    vx_err = []
    fell_t = duration_s

    for step in range(n_steps):
        t = step * ctrl_dt
        cmd = np.array([min(1.0, t / 1.0), 0.0, 0.0], dtype=np.float32)

        if step in push_steps:
            data.qvel[0] += rng.uniform(-0.2, 0.2)
            data.qvel[1] += sign_flip * push_steps[step] * 1.0

        quat = data.qpos[3:7]
        R_wb = quat_to_rotmat(quat)
        ang_vel_b = data.qvel[3:6].astype(np.float32)
        lin_vel_b = (R_wb.T @ data.qvel[0:3]).astype(np.float32)
        rot_tn = root_local_rot_tan_norm(quat)
        q_lab = data.qpos[lab_qpos_idx].astype(np.float32)
        dq_lab = data.qvel[lab_qvel_idx].astype(np.float32)

        if noise_scale > 0.0:
            ang_vel_b = ang_vel_b + rng.normal(0.0, 0.05 * noise_scale, size=3).astype(np.float32)
            rot_tn = rot_tn + rng.normal(0.0, 0.02 * noise_scale, size=6).astype(np.float32)
            q_lab = q_lab + rng.normal(0.0, 0.01 * noise_scale, size=29).astype(np.float32)
            dq_lab = dq_lab + rng.normal(0.0, 0.10 * noise_scale, size=29).astype(np.float32)

        h_ang = np.roll(h_ang, -1, axis=0); h_ang[-1] = ang_vel_b
        h_rot = np.roll(h_rot, -1, axis=0); h_rot[-1] = rot_tn
        h_cmd = np.roll(h_cmd, -1, axis=0); h_cmd[-1] = cmd
        h_q = np.roll(h_q, -1, axis=0); h_q[-1] = q_lab
        h_dq = np.roll(h_dq, -1, axis=0); h_dq[-1] = dq_lab
        h_act = np.roll(h_act, -1, axis=0); h_act[-1] = last_act

        obs = np.concatenate([
            h_ang.reshape(-1), h_rot.reshape(-1), h_cmd.reshape(-1),
            h_q.reshape(-1), h_dq.reshape(-1), h_act.reshape(-1),
        ])
        with torch.no_grad():
            act = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        act = np.clip(act, -10.0, 10.0)
        last_act = act.astype(np.float32)

        q_cmd = def_lab + 0.25 * act
        for _ in range(decimation):
            q_buf.append(q_cmd.copy())
            q_exec = q_buf[0]
            q_cur = data.qpos[lab_qpos_idx]
            dq_cur = data.qvel[lab_qvel_idx]
            tau = np.clip(kp_lab * (q_exec - q_cur) - kd_lab * dq_cur, -lim_lab, lim_lab) * torque_scale
            data.ctrl[lab_act_idx] = tau
            mujoco.mj_step(model, data)

        if step >= 100:
            vx_err.append(abs(float(lin_vel_b[0]) - float(cmd[0])))

        if float(data.qpos[2]) < 0.42 or float(quat_to_rotmat(data.qpos[3:7])[2, 2]) < 0.45:
            fell_t = t
            break

    survived = fell_t >= (duration_s - 0.05)
    return survived, fell_t, (float(np.mean(vx_err)) if vx_err else 9.9)


def main():
    g1_xml = os.path.join(REPO, "sim2sim", "g1", "g1_29dof.xml")
    s_xml = open(g1_xml, "r", encoding="utf-8").read()
    if "actuatorfrc" in s_xml or 'autolimits="true"' not in s_xml:
        s_xml = re.sub(r'\s+actuatorfrc\w+="[^"]*"', "", s_xml)
        if 'autolimits="true"' not in s_xml:
            s_xml = s_xml.replace("<compiler ", '<compiler autolimits="true" ', 1)
        open(g1_xml, "w", encoding="utf-8").write(s_xml)

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    mapping = build_mapping(model)

    settings = []
    for d in [0, 10, 20, 30, 40]:
        settings.append(("delay_ms", float(d), dict(delay_ms=d, noise_scale=0.0, torque_scale=1.0)))
    for ns in [0.0, 1.0, 2.0, 3.0]:
        settings.append(("noise_scale", float(ns), dict(delay_ms=0, noise_scale=ns, torque_scale=1.0)))
    for ts in [1.00, 0.90, 0.80, 0.70]:
        settings.append(("torque_scale", float(ts), dict(delay_ms=0, noise_scale=0.0, torque_scale=ts)))

    rows = []
    for grp, seed, rel_ckpt in MODELS:
        ckpt = os.path.join(REPO, rel_ckpt)
        pol = load_policy(ckpt)
        print(f"Evaluating {grp} (s{seed})...", flush=True)
        for axis, val, kwargs in settings:
            survs, times, maes = [], [], []
            for tr in range(5):
                sv, tm, ae = run_trial(model, mapping, pol, 700 + tr * 17, **kwargs)
                survs.append(float(sv))
                times.append(tm)
                maes.append(ae)
            rows.append({
                "group": grp,
                "seed": seed,
                "axis": axis,
                "value": val,
                "surv_pct": round(100.0 * float(np.mean(survs)), 1),
                "mean_time_s": round(float(np.mean(times)), 2),
                "vel_mae": round(float(np.mean(maes)), 3),
            })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "seed", "axis", "value", "surv_pct", "mean_time_s", "vel_mae"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {OUT_CSV} ({len(rows)} rows)", flush=True)

    # Summary print
    for axis, vals in [("delay_ms", [0, 10, 20, 30, 40]), ("noise_scale", [0, 1, 2, 3]), ("torque_scale", [1.0, 0.9, 0.8, 0.7])]:
        print(f"\n=== AXIS: {axis} (3-seed mean ± ddof=0 std, 5 trials/seed) ===")
        for v in vals:
            parts = [f"v={v:<4}"]
            grp_data = {}
            for grp in ["Fixed-lam-0.50", "Fixed-lam-0.65", "Fixed-lam-0.78", "Adaptive-v2"]:
                arr = np.array([r["surv_pct"] for r in rows if r["axis"] == axis and abs(r["value"] - v) < 1e-6 and r["group"] == grp])
                grp_data[grp] = arr
                parts.append(f"{grp}:{arr.mean():5.1f}±{arr.std(ddof=0):4.1f}%")
            print(" | ".join(parts))


if __name__ == "__main__":
    main()
