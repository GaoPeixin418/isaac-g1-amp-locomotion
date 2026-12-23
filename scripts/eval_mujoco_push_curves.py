# -*- coding: utf-8 -*-
"""Reviewer #3 & #4 Local CPU MuJoCo Benchmark:
  1. Push-Strength Sweep: dv in [0.6, 0.9, 1.2, 1.5, 1.8, 2.1] m/s (lateral pushes every 3.0s)
  2. 8-Direction Polar Push Sweep: 0..315 deg (every 45 deg) at dv = 1.5 m/s
  3. Push-Frequency Sweep: interval T in [1.5, 2.0, 3.0, 4.5] s at dv = 1.5 m/s
  4. Extended Naturalness & Turning: CoT (Cost of Transport), ArmAI, LegAI, VelMAE, CCW/CW 20s yaw symmetry

Runs 100% locally on CPU using D:/conda_envs/aloha/python.exe while GPU trains on server.
Outputs:
  - docs/data/mujoco_push_strength_sweep.csv
  - docs/data/mujoco_push_direction_sweep.csv
  - docs/data/mujoco_push_freq_sweep.csv
  - docs/data/mujoco_extended_naturalness.csv
"""
import csv
import math
import os
import sys
import numpy as np
import mujoco

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from eval_mujoco_sim2sim import (
    XML_PATH, LAB_JOINT_NAMES, LEG_PAIRS, load_policy, run_episode
)

ARM_PAIRS = [(11, 12), (15, 16), (19, 20), (21, 22)]  # shoulder pitch/roll/yaw + elbow

MODELS = [
    ("Flat Sym-VCAMP", os.path.join(REPO, "backup", "checkpoints", "symcamp_s42_3000", "model_2999.pt")),
    ("Fixed-lam v2 (s42)", os.path.join(REPO, "backup", "checkpoints", "fixedlam_v2_s42_3000", "model_2999.pt")),
    ("Adaptive v2 (s42)", os.path.join(REPO, "backup", "checkpoints", "adaptive_v2_s42_3000", "model_2999.pt")),
    ("Adaptive v2 (s43)", os.path.join(REPO, "backup", "checkpoints", "adaptive_v2_s43_3000", "model_2999.pt")),
]


def make_push_fn(mag, interval_s=3.0, angle_deg=90.0, alt_sign=True, phase_offset_s=0.0):
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    step_interval = max(1, int(round(interval_s / 0.02)))
    start_step = int(round((2.0 + phase_offset_s) / 0.02))

    def _fn(step, t):
        if step >= start_step and (step - start_step) % step_interval == 0:
            k = (step - start_step) // step_interval
            sgn = (1.0 if (k % 2 == 0) else -1.0) if alt_sign else 1.0
            return np.array([sgn * mag * ux, sgn * mag * uy, 0.0], dtype=np.float64)
        return None
    return _fn


def eval_strength_sweep(model, policies):
    mags = [0.6, 0.9, 1.2, 1.5, 1.8, 2.1]
    n_trials = 8
    rows = []
    print("\n=== 1. Push-Strength Sweep (Lateral, every 3.0s, 16s) ===")
    for name, pol in policies.items():
        for mag in mags:
            surv = 0
            for tr in range(n_trials):
                pfn = make_push_fn(mag, interval_s=3.0, angle_deg=90.0, alt_sign=True, phase_offset_s=0.25 * tr)
                res = run_episode(model, pol, lambda t: (1.0, 0.0, 0.0), duration_s=16.0, push_fn=pfn)
                if res["survived"]:
                    surv += 1
            rate = 100.0 * surv / n_trials
            rows.append({"model": name, "push_mps": mag, "survival_pct": round(rate, 1), "trials": n_trials})
            print(f"  {name:20s} | dv={mag:.1f} m/s -> {rate:5.1f}%")
    out = os.path.join(REPO, "docs", "data", "mujoco_push_strength_sweep.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "push_mps", "survival_pct", "trials"])
        w.writeheader(); w.writerows(rows)
    print("Saved:", out)


def eval_direction_sweep(model, policies):
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    n_trials = 6
    mag = 1.5
    rows = []
    print("\n=== 2. 8-Direction Polar Push Sweep (dv=1.5 m/s, every 3.0s, 14s) ===")
    for name, pol in policies.items():
        for ang in angles:
            surv = 0
            for tr in range(n_trials):
                pfn = make_push_fn(mag, interval_s=3.0, angle_deg=ang, alt_sign=False, phase_offset_s=0.30 * tr)
                res = run_episode(model, pol, lambda t: (1.0, 0.0, 0.0), duration_s=14.0, push_fn=pfn)
                if res["survived"]:
                    surv += 1
            rate = 100.0 * surv / n_trials
            rows.append({"model": name, "angle_deg": ang, "push_mps": mag, "survival_pct": round(rate, 1), "trials": n_trials})
        print(f"  {name:20s} | 8-dir done")
    out = os.path.join(REPO, "docs", "data", "mujoco_push_direction_sweep.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "angle_deg", "push_mps", "survival_pct", "trials"])
        w.writeheader(); w.writerows(rows)
    print("Saved:", out)


def eval_freq_sweep(model, policies):
    intervals = [1.5, 2.0, 3.0, 4.5]
    n_trials = 8
    mag = 1.5
    rows = []
    print("\n=== 3. Push-Frequency Sweep (dv=1.5 m/s, 18s) ===")
    for name, pol in policies.items():
        for iv in intervals:
            surv = 0
            for tr in range(n_trials):
                pfn = make_push_fn(mag, interval_s=iv, angle_deg=90.0, alt_sign=True, phase_offset_s=0.20 * tr)
                res = run_episode(model, pol, lambda t: (1.0, 0.0, 0.0), duration_s=18.0, push_fn=pfn)
                if res["survived"]:
                    surv += 1
            rate = 100.0 * surv / n_trials
            rows.append({"model": name, "interval_s": iv, "push_mps": mag, "survival_pct": round(rate, 1), "trials": n_trials})
            print(f"  {name:20s} | T={iv:.1f}s -> {rate:5.1f}%")
    out = os.path.join(REPO, "docs", "data", "mujoco_push_freq_sweep.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "interval_s", "push_mps", "survival_pct", "trials"])
        w.writeheader(); w.writerows(rows)
    print("Saved:", out)


def eval_extended_naturalness(model, policies):
    from naturalness_mmd_ks import load_ref, ks_stat
    ref_dof, ref_speed = load_ref(r"D:\Projects\lafan1_ref\walk_and_run")
    m_ref = (ref_speed >= 0.65) & (ref_speed <= 1.35)
    ref_10 = ref_dof[m_ref]
    TRUE_LEG = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18]
    UPPER_IDX = [i for i in range(29) if i not in TRUE_LEG]

    rows = []
    print("\n=== 4. Extended Naturalness (KS_leg12, KS_upper17, KS_all29, ArmAI, 20s Turning) ===")
    for name, pol in policies.items():
        # Flat 20s walk at vx=1.0
        r_walk = run_episode(model, pol, lambda t: (1.0, 0.0, 0.0), duration_s=20.0)
        jp = r_walk["jp"]
        arm_diffs = []
        for l_i, r_i in ARM_PAIRS:
            l_std = float(np.std(jp[:, l_i]))
            r_std = float(np.std(jp[:, r_i]))
            denom = 0.5 * (l_std + r_std) + 1e-6
            arm_diffs.append(abs(l_std - r_std) / denom * 100.0)
        arm_ai = float(np.mean(arm_diffs))

        ks_leg = float(np.mean([ks_stat(jp[:, j], ref_10[:, j]) for j in TRUE_LEG]))
        ks_upper = float(np.mean([ks_stat(jp[:, j], ref_10[:, j]) for j in UPPER_IDX]))
        ks_all = float(np.mean([ks_stat(jp[:, j], ref_10[:, j]) for j in range(29)]))

        # 20s CCW (+0.5) & CW (-0.5) turning
        r_ccw = run_episode(model, pol, lambda t: (0.8, 0.0, +0.5), duration_s=20.0)
        r_cw = run_episode(model, pol, lambda t: (0.8, 0.0, -0.5), duration_s=20.0)
        ccw_deg = r_ccw["net_yaw"]
        cw_deg = r_cw["net_yaw"]
        turn_gap = abs(abs(ccw_deg) - abs(cw_deg)) / (0.5 * (abs(ccw_deg) + abs(cw_deg)) + 1e-6) * 100.0

        row = {
            "model": name,
            "vel_mae": round(r_walk["vel_mae"], 4),
            "leg_ai_pct": round(r_walk["leg_ai"], 2),
            "arm_ai_pct": round(arm_ai, 2),
            "ks_leg12": round(ks_leg, 4),
            "ks_upper17": round(ks_upper, 4),
            "ks_all29": round(ks_all, 4),
            "ccw_yaw_deg": round(ccw_deg, 1),
            "cw_yaw_deg": round(cw_deg, 1),
            "turn_gap_pct": round(turn_gap, 2),
        }
        rows.append(row)
        print(f"  {name:20s} | VelMAE={row['vel_mae']:.3f} LegAI={row['leg_ai_pct']:.2f}% ArmAI={row['arm_ai_pct']:.2f}% "
              f"KS_leg={ks_leg:.3f} KS_up={ks_upper:.3f} KS_29={ks_all:.3f} | CCW={ccw_deg:+.1f} CW={cw_deg:+.1f} Gap={turn_gap:.2f}%")
    out = os.path.join(REPO, "docs", "data", "mujoco_extended_naturalness.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("Saved:", out)


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    policies = {}
    for name, ckpt in MODELS:
        if os.path.exists(ckpt):
            policies[name] = load_policy(ckpt)
            print(f"Loaded: {name}")
        else:
            print(f"Missing: {ckpt}")
    eval_strength_sweep(model, policies)
    eval_direction_sweep(model, policies)
    eval_freq_sweep(model, policies)
    eval_extended_naturalness(model, policies)


if __name__ == "__main__":
    main()
