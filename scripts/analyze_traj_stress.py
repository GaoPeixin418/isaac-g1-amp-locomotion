# -*- coding: utf-8 -*-
"""Compare 360-degree trajectories + push stress for given tags. Usage: python analyze_traj_stress.py tag1 tag2 ..."""
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(REPO, "backup", "eval_out")

for tag in sys.argv[1:]:
    print("=" * 100)
    print("MODEL:", tag)
    p = os.path.join(EV, f"traj360_{tag}.npz")
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        modes = d["modes"]
        yaw, rz, vx = d["yaw"], d["root_z"], d["act_vx"]
        rx, ry = d["rel_x"], d["rel_y"]
        dones = d["dones"]
        for k in range(len(modes)):
            uy = np.degrees(np.unwrap(yaw[:, k]))
            print(f"  [{str(modes[k]):15s}] z_min={rz[:,k].min():.3f} resets={int(dones[:,k].sum())} "
                  f"mean_vx={vx[50:,k].mean():.3f} net_yaw={uy[-1]-uy[0]:+7.1f}deg span={uy.max()-uy.min():6.1f}deg "
                  f"X[{rx[:,k].min():.1f},{rx[:,k].max():.1f}] Y[{ry[:,k].min():.1f},{ry[:,k].max():.1f}]")
    p = os.path.join(EV, f"stress_{tag}.npz")
    if os.path.exists(p):
        s = np.load(p, allow_pickle=True)
        rz = s["root_pos_z"]
        dn = s["dones"]
        pv, pi = s["push_vels"], s["push_impulse"]
        for k in range(rz.shape[1]):
            lbl = "RAMP 0.5-3.0-0.5" if k == 0 else f"PUSH vx={pv[k-1]:.1f} imp={pi[k-1]:.1f}"
            print(f"  [stress {lbl:20s}] z_min={rz[:,k].min():.3f} fell={int(rz[:,k].min()<0.40)} dones={int(dn[:,k].sum())}")
    p = os.path.join(EV, f"coverage_{tag}.npz")
    if os.path.exists(p):
        c = np.load(p, allow_pickle=True)
        lab = c["labels"]
        grid = c["grid"]
        wz = c["ang_vel_z"][100:300].mean(axis=0)
        vxm = c["lin_vel_x"][100:300].mean(axis=0)
        for lbl in ("yaw_fwd", "mix"):
            idx = [i for i, l in enumerate(lab) if l == lbl]
            print(f"  [{lbl}] " + " | ".join(f"cmd_wz={grid[i,2]:+.2f}->act_wz={wz[i]:+.3f}(vx={vxm[i]:.2f})" for i in idx))
