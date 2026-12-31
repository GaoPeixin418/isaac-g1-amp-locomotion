# -*- coding: utf-8 -*-
"""Single-protocol master metric audit for the IEEE RA-L manuscript.

Computes ALL Isaac Lab metrics across EVERY model checkpoint using ONE exact protocol:
  - Warmup drop: first 30% of frames (450/1500 for sweep11; 100/1800 for traj360)
  - Leg pairs (audited PhysX BFS): (0,1), (3,4), (6,7), (9,10), (13,14), (17,18)
  - True 12 leg indices: [0,1,3,4,6,7,9,10,13,14,17,18]
  - Upper 17 indices: complement of TRUE_LEG in range(29)
  - Reference matching @1.0 m/s: LAFAN1 frames with |v| in [0.65, 1.35] m/s
  - MMD^2 (unbiased RBF, median heuristic): exact call to naturalness_mmd_ks.mmd_rbf (n<=600, rng seed=0)
  - 6-Scenario terrain benchmark: loaded directly from terrain_bench_*.npz

Saves:
  docs/data/ral_master_metrics.csv
"""
import csv
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(REPO, "backup", "eval_out")
REF_DIR = r"D:\Projects\lafan1_ref\walk_and_run"
OUT_CSV = os.path.join(REPO, "docs", "data", "ral_master_metrics.csv")

sys.path.insert(0, os.path.join(REPO, "scripts"))
from naturalness_mmd_ks import load_ref, ks_stat, mmd_rbf

LEG_PAIRS = [(0, 1), (3, 4), (6, 7), (9, 10), (13, 14), (17, 18)]
TRUE_LEG = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18]
UPPER = [i for i in range(29) if i not in TRUE_LEG]

MODELS = [
    ("AMP-Base-3000",         "amp_base_3000",           "amp_base_3000_sweep11",           "amp_base_3000"),
    ("AMP-Base-3000 (s43)",   "amp_base_s43_3000",       "amp_base_s43_3000_sweep11",       "amp_base_s43_3000"),
    ("AMP-Base-3000 (s44)",   "amp_base_s44_3000",       "amp_base_s44_3000_sweep11",       "amp_base_s44_3000"),
    ("Sym-AMP-3000",          "sym82d_3000_flat",        "sym82d_3000_sweep11",             "sym82d_3000"),
    ("Sym-AMP-3000 (s43)",    "sym82d_s43_3000",         "sym82d_s43_3000_sweep11",         "sym82d_s43_3000"),
    ("Sym-AMP-3000 (s44)",    "sym82d_s44_3000",         "sym82d_s44_3000_sweep11",         "sym82d_s44_3000"),
    ("VC-AMP-3000",           "cond82d_3000_flat",       "cond82d_3000_sweep11",            "cond82d_3000"),
    ("VC-AMP-3000 (s43)",     "cond82d_s43_3000",        "cond82d_s43_3000_sweep11",        "cond82d_s43_3000"),
    ("VC-AMP-3000 (s44)",     "cond82d_s44_3000",        "cond82d_s44_3000_sweep11",        "cond82d_s44_3000"),
    ("Sym-VCAMP-3000",        "symcamp_3000_flat",       "symcamp_3000_sweep11",            "symcamp_3000"),
    ("Sym-VCAMP-3000 (s43)",  "symcamp_s43_3000",        "symcamp_s43_3000_sweep11",        "symcamp_s43_3000"),
    ("Sym-VCAMP-3000 (s44)",  "symcamp_s44_3000",        "symcamp_s44_3000_sweep11",        "symcamp_s44_3000"),
    ("Fixed-lam-0.50 (s42)",  "fixedlam_v2_3000",        "fixedlam_v2_3000_sweep11",        "fixedlam_v2_3000"),
    ("Fixed-lam-0.50 (s43)",  "fixedlam_v2_s43_3000",    "fixedlam_v2_s43_3000_sweep11",    "fixedlam_v2_s43_3000"),
    ("Fixed-lam-0.50 (s44)",  "fixedlam050_s44_3000",    "fixedlam050_s44_3000_sweep11",    "fixedlam050_s44_3000"),
    ("Fixed-lam-0.65 (s42)",  "fixedlam065_s42_3000",    "fixedlam065_s42_3000_sweep11",    "fixedlam065_s42_3000"),
    ("Fixed-lam-0.65 (s43)",  "fixedlam065_s43_3000",    "fixedlam065_s43_3000_sweep11",    "fixedlam065_s43_3000"),
    ("Fixed-lam-0.65 (s44)",  "fixedlam065_s44_3000",    "fixedlam065_s44_3000_sweep11",    "fixedlam065_s44_3000"),
    ("Fixed-lam-0.78 (s42)",  "fixedlam078_s42_3000",    "fixedlam078_s42_3000_sweep11",    "fixedlam078_s42_3000"),
    ("Fixed-lam-0.78 (s43)",  "fixedlam078_s43_3000",    "fixedlam078_s43_3000_sweep11",    "fixedlam078_s43_3000"),
    ("Fixed-lam-0.78 (s44)",  "fixedlam078_s44_3000",    "fixedlam078_s44_3000_sweep11",    "fixedlam078_s44_3000"),
    ("Adaptive-v1 (Sens.)",   "adaptive_symvcamp_3000",  "adaptive_symvcamp_3000_sweep11",  "adaptive_symvcamp_3000"),
    ("Adaptive-v2 (s42)",     "adaptive_v2_3000",        "adaptive_v2_3000_sweep11",        "adaptive_v2_3000"),
    ("Adaptive-v2 (s43)",     "adaptive_v2_s43_3000",    "adaptive_v2_s43_3000_sweep11",    "adaptive_v2_s43_3000"),
    ("Adaptive-v2 (s44)",     "adaptive_v2_s44_3000",    "adaptive_v2_s44_3000_sweep11",    "adaptive_v2_s44_3000"),
]


def calc_ai(vec):
    return float(np.mean([
        abs(vec[l] - vec[r]) / (0.5 * (vec[l] + vec[r]) + 1e-9) * 100.0
        for l, r in LEG_PAIRS
    ]))


def parse_terrain_npz(path):
    if not os.path.exists(path):
        return {}
    d = np.load(path, allow_pickle=True)
    out = {}
    if "scenarios" in d.files and "ever_fell" in d.files:
        scens = [str(s) for s in d["scenarios"]]
        ever_fell = np.asarray(d["ever_fell"], dtype=bool)
        M = int(np.asarray(d["M"]).ravel()[0]) if "M" in d.files else len(ever_fell) // len(scens)
        vals = []
        for idx, s in enumerate(scens):
            sl = ever_fell[idx * M:(idx + 1) * M]
            surv = 100.0 * float(np.mean(~sl))
            out[s] = surv
            vals.append(surv)
        out["mean"] = float(np.mean(vals))
    return out


def main():
    ref_dof, ref_speed = load_ref(REF_DIR)
    ref_10 = ref_dof[(ref_speed >= 0.65) & (ref_speed <= 1.35)]
    print(f"Loaded LAFAN1 ref: {len(ref_dof)} total frames, {len(ref_10)} matched @1.0±0.35 m/s")

    # Inspect one terrain_bench npz format once
    sample_tb = os.path.join(EVAL_DIR, "terrain_bench_adaptive_v2_3000.npz")
    if os.path.exists(sample_tb):
        sd = np.load(sample_tb, allow_pickle=True)
        print("terrain_bench keys:", [(k, np.asarray(sd[k]).shape) for k in sd.files])

    rows = []
    for label, tb_tag, sw_tag, tr_tag in MODELS:
        row = {"model": label}

        # 1. Sweep11 metrics (warmup_drop = 0.30 -> 450:)
        sw_path = os.path.join(EVAL_DIR, f"gait_{sw_tag}.npz")
        if os.path.exists(sw_path):
            d = np.load(sw_path, allow_pickle=True)
            vels = np.asarray(d["velocities"], float)
            n0 = int(d["joint_pos"].shape[0] * 0.30)
            vx_mean = np.mean(d["lin_vel_x"][n0:], axis=0)
            row["vel_rho"] = round(float(np.corrcoef(vels, vx_mean)[0, 1]), 4)
            row["vel_mae_all"] = round(float(np.mean(np.abs(vx_mean - vels))), 3)

            leg_ais, work_ais = [], []
            for vi in range(len(vels)):
                tau = d["torque"][n0:, vi, :]
                dq = d["joint_vel"][n0:, vi, :]
                rms = np.sqrt(np.mean(tau ** 2, axis=0))
                wk = np.mean(np.abs(tau * dq), axis=0)
                leg_ais.append(calc_ai(rms))
                work_ais.append(calc_ai(wk))
            row["leg_ai_mean"] = round(float(np.mean(leg_ais)), 2)
            row["work_ai_mean"] = round(float(np.mean(work_ais)), 2)

            i10 = int(np.argmin(np.abs(vels - 1.0)))
            row["leg_ai_10"] = round(float(leg_ais[i10]), 2)
            row["work_ai_10"] = round(float(work_ais[i10]), 2)

            jp10 = d["joint_pos"][n0:, i10, :]
            row["ks_leg12_10"] = round(float(np.mean([ks_stat(jp10[:, j], ref_10[:, j]) for j in TRUE_LEG])), 3)
            row["ks_upper17_10"] = round(float(np.mean([ks_stat(jp10[:, j], ref_10[:, j]) for j in UPPER])), 3)
            row["ks_all29_10"] = round(float(np.mean([ks_stat(jp10[:, j], ref_10[:, j]) for j in range(29)])), 3)
            mmd2_val, _ = mmd_rbf(jp10[:, TRUE_LEG], ref_10[:, TRUE_LEG], n_boot=0, rng=np.random.default_rng(0))
            row["mmd2_leg12_10"] = round(float(mmd2_val), 4)

        # 2. Traj360 metrics
        tr_path = os.path.join(EVAL_DIR, f"traj360_{tr_tag}.npz")
        if os.path.exists(tr_path):
            td = np.load(tr_path, allow_pickle=True)
            yaw = td["yaw"]
            uy0 = np.degrees(np.unwrap(yaw[100:, 0]))
            uy1 = np.degrees(np.unwrap(yaw[100:, 1]))
            uy2 = np.degrees(np.unwrap(yaw[100:, 2]))
            ccw = float(uy0[-1] - uy0[0])
            cw = float(uy1[-1] - uy1[0])
            fig8 = float(uy2[-1] - uy2[0])
            gap = abs(abs(ccw) - abs(cw)) / (0.5 * (abs(ccw) + abs(cw)) + 1e-6) * 100.0
            row["ccw_deg"] = round(ccw, 1)
            row["cw_deg"] = round(cw, 1)
            row["turn_gap_pct"] = round(gap, 2)
            row["fig8_deg"] = round(fig8, 1)

        # 3. Terrain bench metrics
        tb_path = os.path.join(EVAL_DIR, f"terrain_bench_{tb_tag}.npz")
        tb = parse_terrain_npz(tb_path)
        for k in ["mean", "flat_push_3d", "run_push_extreme", "ice_turn_push",
                  "rough_gravel_5cm", "slope_11deg", "curbs_grid_4cm"]:
            if k in tb:
                row[f"tb_{k}"] = round(tb[k], 1)

        rows.append(row)
        print(
            f"{label:22s} | rho={row.get('vel_rho',-1):.4f} LegAI={row.get('leg_ai_mean',-1):5.2f}% "
            f"| KS_leg={row.get('ks_leg12_10',-1):.3f} KS_up={row.get('ks_upper17_10',-1):.3f} "
            f"KS_29={row.get('ks_all29_10',-1):.3f} MMD2={row.get('mmd2_leg12_10',-1):.4f} "
            f"| 360={row.get('ccw_deg',0):+6.1f}/{row.get('cw_deg',0):+6.1f} ({row.get('turn_gap_pct',-1):4.1f}%) "
            f"F8={row.get('fig8_deg',0):+5.1f} | TB={row.get('tb_mean',-1):4.1f}%"
        )

    # Save CSV
    all_keys = []
    for r in rows:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)
    print("\nSaved master audit CSV ->", OUT_CSV)


if __name__ == "__main__":
    main()
