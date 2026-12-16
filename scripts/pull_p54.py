# -*- coding: utf-8 -*-
"""Pull pipeline_54 artifacts that exist on the server. Usage: python pull_p54.py tag1 tag2 ..."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import remote

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
conf = remote.load_conf()
cli = None
for _ in range(5):
    try:
        cli = remote.connect(conf)
        break
    except Exception:
        time.sleep(2)
assert cli is not None, "SSH connect failed"

remote.run(cli, "tail -n 12 /data/logs/pipeline_54.log; ls /data/progress/p54_* 2>/dev/null; "
                "ls -lh /data/eval_out | grep -E 'clean11|3000|s43|s44' ; ls -lh /data/videos | grep -E 'turn360'", timeout=25)

sftp = cli.open_sftp()
names = []
for tag in sys.argv[1:]:
    names += [
        (f"/data/eval_out/gait_{tag}_sweep11.npz", os.path.join("backup", "eval_out", f"gait_{tag}_sweep11.npz")),
        (f"/data/eval_out/coverage_{tag}.npz", os.path.join("backup", "eval_out", f"coverage_{tag}.npz")),
        (f"/data/eval_out/coverage_switch_{tag}.npz", os.path.join("backup", "eval_out", f"coverage_switch_{tag}.npz")),
        (f"/data/eval_out/traj360_{tag}.npz", os.path.join("backup", "eval_out", f"traj360_{tag}.npz")),
        (f"/data/eval_out/stress_{tag}.npz", os.path.join("backup", "eval_out", f"stress_{tag}.npz")),
        (f"/data/videos/{tag}_turn360_fig8.mp4", os.path.join("backup", "videos", f"{tag}_turn360_fig8.mp4")),
    ]
names.append(("/data/eval_out/gait_symcamp_3000_clean11.npz", os.path.join("backup", "eval_out", "gait_symcamp_3000_clean11.npz")))
for rp, lp in names:
    lp = os.path.join(REPO, lp)
    try:
        sftp.get(rp, lp)
        print("PULLED", lp, os.path.getsize(lp))
    except Exception as e:
        print("MISSING", rp)
sftp.close()
cli.close()
