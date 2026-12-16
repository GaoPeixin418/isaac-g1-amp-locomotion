#!/usr/bin/env bash
# Re-run 360-traj + stress with episode_length_s=120 (fixes 20 s timeout reset contamination)
set -u
export CONDA_PREFIX=/data/envs/isaaclab
export PYTHON=/data/envs/isaaclab/bin/python
export OMNI_KIT_ACCEPT_EULA=YES
export PATH="$CONDA_PREFIX/bin:$PATH"
LAB=/data/legged_lab
RUNROOT=$LAB/logs/rsl_rl/g1_amp
TASK="LeggedLab-Isaac-AMP-G1-v0"
export AMP_ADAPTIVE_LERP=0 LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

rerun() {
    local run="$1" ckpt="$2" tag="$3" disc_sym="$4"
    export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY="$disc_sym" AMP_OMNI_V1=0 AMP_OMNI_V3=1
    local stem="${ckpt%.pt}"
    cd "$LAB" || return 1
    for kind in traj360 stress; do
        [ -f /data/eval_out/${kind}_${tag}.npz ] && mv -f /data/eval_out/${kind}_${tag}.npz /data/eval_out/${kind}_${tag}_reset20s.npz
    done
    rm -f /data/eval_out/traj360_${stem}.npz /data/eval_out/stress_${stem}.npz
    log "traj360 $tag"
    "$PYTHON" /data/setup/eval_360_trajectories.py --task "$TASK" --headless --checkpoint "$RUNROOT/$run/$ckpt" \
        --out /data/eval_out --steps 1800 > /data/logs/fix_traj360_${tag}.log 2>&1
    [ -f /data/eval_out/traj360_${stem}.npz ] && mv -f /data/eval_out/traj360_${stem}.npz /data/eval_out/traj360_${tag}.npz
    log "stress $tag"
    "$PYTHON" /data/setup/eval_stress.py --task "$TASK" --headless --checkpoint "$RUNROOT/$run/$ckpt" \
        --out /data/eval_out --steps 1200 > /data/logs/fix_stress_${tag}.log 2>&1
    [ -f /data/eval_out/stress_${stem}.npz ] && mv -f /data/eval_out/stress_${stem}.npz /data/eval_out/stress_${tag}.npz
}

rerun 2026-12-16_13-12-55 model_2999.pt symcamp_3000 1
rerun 2026-12-16_15-08-37 model_2999.pt cond82d_3000 0
echo FIX_DONE > /data/progress/fix_traj_done.txt
log "FIX DONE"
