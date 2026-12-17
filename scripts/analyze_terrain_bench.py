# -*- coding: utf-8 -*-
"""Summarize terrain_bench_*.npz files into docs/data/terrain_bench_summary.csv."""
import csv
import glob
import os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(REPO, "backup", "eval_out")
OUT_CSV = os.path.join(REPO, "docs", "data", "terrain_bench_summary.csv")


def main():
    files = sorted(glob.glob(os.path.join(EVAL_DIR, "terrain_bench_*.npz")))
    rows = []
    for p in files:
        d = np.load(p, allow_pickle=True)
        tag = str(d["tag"])
        scens = [str(s) for s in d["scenarios"]]
        M = int(d["M"])
        dt = float(d["dt"])
        ever_fell = d["ever_fell"]
        first_fall = d["first_fall_step"]
        vel_err_sum = d["vel_err_sum"]
        alive_steps = d["alive_steps"]

        row = {"tag": tag}
        survs = []
        for idx, s in enumerate(scens):
            sl = slice(idx * M, (idx + 1) * M)
            sr = float(np.mean(~ever_fell[sl]) * 100.0)
            st = float(np.mean(first_fall[sl]) * dt)
            valid = alive_steps[sl] > 0
            vmae = float(np.mean(vel_err_sum[sl][valid] / alive_steps[sl][valid])) if np.any(valid) else float("nan")
            row[f"{s}_surv"] = round(sr, 2)
            row[f"{s}_time"] = round(st, 2)
            row[f"{s}_mae"] = round(vmae, 4) if not np.isnan(vmae) else ""
            survs.append(sr)
        row["overall_surv"] = round(float(np.mean(survs)), 2)
        rows.append(row)

    if rows:
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("Wrote", OUT_CSV)
        for r in rows:
            print(f"  {r['tag']:26s} | overall={r['overall_surv']:5.1f}% | "
                  + " | ".join(f"{s.split('_')[0]}={r[s+'_surv']:4.1f}%" for s in scens))


if __name__ == "__main__":
    main()
