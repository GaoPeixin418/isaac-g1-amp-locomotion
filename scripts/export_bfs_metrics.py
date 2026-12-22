# -*- coding: utf-8 -*-
"""Export audited PhysX BFS-indexed symmetry (TrueLegAI / TrueWorkAI) and
true 12-leg-DOF objective naturalness (TrueKS_leg / TrueMMD2) across all models.

Why this exists (2026-12-16 Metric Audit):
  Legacy analyze_sweep.py and naturalness_mmd_ks.py assumed MuJoCo depth-first
  joint ordering ([0:6] = left leg, [6:12] = right leg), so rms[k] vs rms[k+6]
  inadvertently compared left_hip_pitch (0) against left_hip_yaw (6) and
  included waist/shoulder indices (2, 5, 8, 11).
  In Isaac Lab's 29-DOF Unitree G1 articulation (verified against
  legged_lab/tasks/locomotion/amp/mdp/symmetry/g1.py), the true bilateral leg
  joint pairs are:
    (0, 1)   hip_pitch
    (3, 4)   hip_roll
    (6, 7)   hip_yaw
    (9, 10)  knee
    (13, 14) ankle_pitch
    (17, 18) ankle_roll
  Old CSVs are preserved untouched for audit traceability; this script writes
  docs/data/bfs_sweep11_<tag>.csv and docs/data/bfs_summary_all_models.csv.
"""
import csv
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from naturalness_mmd_ks import load_ref, ks_stat, mmd_rbf

EVAL_DIR = os.path.join(REPO, "backup", "eval_out")
DATA_DIR = os.path.join(REPO, "docs", "data")
REF_DIR = r"D:\Projects\lafan1_ref\walk_and_run"

PAIRS = [
    ("hip_pitch", 0, 1),
    ("hip_roll", 3, 4),
    ("hip_yaw", 6, 7),
    ("knee", 9, 10),
    ("ankle_pitch", 13, 14),
    ("ankle_roll", 17, 18),
]
TRUE_LEG = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18]


def ai(a, b):
    return abs(a - b) / (0.5 * (abs(a) + abs(b)) + 1e-9) * 100.0


def main():
    ref_dof, ref_speed = load_ref(REF_DIR)

    specs = [
        ("a2_2999", "A2-2999 (Sym-Disc, Fwd)", "gait_a2_disc_sym_sweep11.npz"),
        ("a3_2200", "A3-2200 (Sym-Disc, No-Pen)", "gait_a3_2200_sweep11.npz"),
        ("b_omni_1800", "B-Omni V1-1800 (Sym-82D, Uncond)", "gait_b_omni_1800_sweep11.npz"),
        ("b_omni_v2_2999", "B-Omni V2-2999 (AdaptLerp)", "gait_b_omni_v2_2999_sweep11.npz"),
        ("b_omni_v3_1999", "B-Omni V3-1999 (No-Hop)", "gait_b_omni_v3_1999_sweep11.npz"),
        ("cond82d_1800", "Cond-82D-1800 (Cond-Only, No-Sym)", "gait_cond82d_1800_sweep11.npz"),
        ("symcamp_1800", "Sym-VCAMP-1800 (Sym+Cond)", "gait_symcamp_1800_sweep11.npz"),
        ("symcamp_3000", "Sym-VCAMP-3000 (Sym+Cond)", "gait_symcamp_3000_sweep11.npz"),
        ("cond82d_3000", "Cond-82D-3000 (Cond-Only, No-Sym)", "gait_cond82d_3000_sweep11.npz"),
        ("sym82d_3000", "Sym-82D-3000 (Sym-Only, Uncond)", "gait_sym82d_3000_sweep11.npz"),
        ("symcamp_s43_1800", "Sym-VCAMP-1800 seed43", "gait_symcamp_s43_1800_sweep11.npz"),
        ("symcamp_s43_3000", "Sym-VCAMP-3000 seed43", "gait_symcamp_s43_3000_sweep11.npz"),
        ("symcamp_s44_1800", "Sym-VCAMP-1800 seed44", "gait_symcamp_s44_1800_sweep11.npz"),
        ("adaptive_symvcamp_3000", "Adaptive Sym-VCAMP-3000 (terrain+gate)", "gait_adaptive_symvcamp_3000_sweep11.npz"),
        ("adaptive_v2_3000", "Adaptive Sym-VCAMP v2-3000 (calibrated)", "gait_adaptive_v2_3000_sweep11.npz"),
        ("fixedlam_v2_2600", "Fixed-lam Terrain v2-2600 (ablation)", "gait_fixedlam_v2_2600_sweep11.npz"),
        ("fixedlam_v2_3000", "Fixed-lam Terrain v2-3000 (ablation)", "gait_fixedlam_v2_3000_sweep11.npz"),
        ("adaptive_v2_s43_3000", "Adaptive Sym-VCAMP v2-3000 seed43", "gait_adaptive_v2_s43_3000_sweep11.npz"),
    ]

    summary_rows = []
    for tag, title, fn in specs:
        p = os.path.join(EVAL_DIR, fn)
        if not os.path.exists(p):
            print("SKIP (not yet available):", fn)
            continue
        d = np.load(p, allow_pickle=True)
        vels = [round(float(v), 2) for v in d["velocities"]]
        T = d["torque"].shape[0]
        n0 = int(T * 0.3)
        rng = np.random.default_rng(42)

        per_speed = []
        for j, v in enumerate(vels):
            cmd_mean = float(d["cmd_x"][n0:, j].mean())
            cmd_dev = abs(cmd_mean - v)
            clean = cmd_dev <= 0.03
            vx = d["lin_vel_x"][n0:, j]
            vy = d["lin_vel_y"][n0:, j] if "lin_vel_y" in d.files else np.zeros_like(vx)
            v_act = float(np.mean(np.hypot(vx, vy)))

            tq = d["torque"][n0:, j, :]
            jv = d["joint_vel"][n0:, j, :]
            jp = d["joint_pos"][n0:, j, :]
            rms = np.sqrt(np.mean(tq ** 2, axis=0))
            work = np.mean(np.abs(tq * jv), axis=0)

            pair_ai = {nm: ai(rms[l], rms[r]) for nm, l, r in PAIRS}
            pair_wai = {nm: ai(work[l], work[r]) for nm, l, r in PAIRS}
            leg_ai = float(np.mean(list(pair_ai.values())))
            work_ai = float(np.mean(list(pair_wai.values())))
            hip3_ai = float(np.mean([pair_ai["hip_pitch"], pair_ai["hip_roll"], pair_ai["hip_yaw"]]))
            ank2_ai = float(np.mean([pair_ai["ankle_pitch"], pair_ai["ankle_roll"]]))

            m = (ref_speed >= v - 0.35) & (ref_speed <= v + 0.35)
            ref_m = ref_dof[m] if np.sum(m) >= 200 else ref_dof
            ks_leg12 = float(np.mean([ks_stat(jp[:, k], ref_m[:, k]) for k in TRUE_LEG]))
            mmd2_leg12, _ = mmd_rbf(jp[:, TRUE_LEG], ref_m[:, TRUE_LEG], 0, rng)

            per_speed.append({
                "v_cmd": v,
                "cmd_mean": round(cmd_mean, 4),
                "cmd_dev": round(cmd_dev, 4),
                "clean": clean,
                "v_act": round(v_act, 4),
                "err_actual": round(v_act - cmd_mean, 4),
                "true_legAI": round(leg_ai, 4),
                "true_workAI": round(work_ai, 4),
                "hip_pitchAI": round(pair_ai["hip_pitch"], 4),
                "hip3_AI": round(hip3_ai, 4),
                "knee_AI": round(pair_ai["knee"], 4),
                "ank2_AI": round(ank2_ai, 4),
                "true_ks_leg12": round(ks_leg12, 4),
                "true_mmd2_leg12": round(mmd2_leg12, 5),
            })

        out_csv = os.path.join(DATA_DIR, f"bfs_sweep11_{tag}.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_speed[0].keys()))
            w.writeheader()
            w.writerows(per_speed)

        good = [r for r in per_speed if r["clean"]]
        r075 = next((r for r in good if abs(r["v_cmd"] - 0.75) < 1e-3), None)
        r100 = next((r for r in good if abs(r["v_cmd"] - 1.00) < 1e-3), None)
        c_arr = np.array([r["cmd_mean"] for r in good])
        a_arr = np.array([r["v_act"] for r in good])
        lo = [r for r in good if r["v_cmd"] <= 1.5]
        hi = [r for r in good if r["v_cmd"] >= 2.0]

        summary_rows.append({
            "tag": tag,
            "title": title,
            "n_clean": len(good),
            "rho": round(float(np.corrcoef(c_arr, a_arr)[0, 1]), 4),
            "mae": round(float(np.mean(np.abs(a_arr - c_arr))), 4),
            "lo_mae": round(float(np.mean([abs(r["err_actual"]) for r in lo])), 4),
            "hi_mae": round(float(np.mean([abs(r["err_actual"]) for r in hi])), 4),
            "mean_legAI": round(float(np.mean([r["true_legAI"] for r in good])), 2),
            "mean_workAI": round(float(np.mean([r["true_workAI"] for r in good])), 2),
            "legAI_075": round(r075["true_legAI"], 2) if r075 else "",
            "legAI_100": round(r100["true_legAI"], 2) if r100 else "",
            "workAI_100": round(r100["true_workAI"], 2) if r100 else "",
            "mean_ks_leg12": round(float(np.mean([r["true_ks_leg12"] for r in good])), 3),
            "ks_leg12_100": round(r100["true_ks_leg12"], 3) if r100 else "",
            "mmd2_leg12_100": round(r100["true_mmd2_leg12"], 4) if r100 else "",
        })

    sum_csv = os.path.join(DATA_DIR, "bfs_summary_all_models.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print("Exported", sum_csv)
    for r in summary_rows:
        print(r)


if __name__ == "__main__":
    main()
