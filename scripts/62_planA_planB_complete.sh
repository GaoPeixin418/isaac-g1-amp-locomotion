#!/usr/bin/env bash
# =============================================================================
# 62_planA_planB_complete.sh (6-Hour RTX 3090 Complete Finalization Window)
#
#   Plan A-1 (~1.6h): Fixed-lambda=0.65 (seed=42, 1800 -> 3000) + 3-suite eval
#                     -> Completes full 0.50 -> 0.65 -> 0.78 static lambda Pareto curve!
#   Plan A-2 (~1.6h): Flat AMP-Base-3000 (Mirror=0, Cond=0, 0 -> 3000) + 3-suite eval
#                     -> Completes exact 4th cell of 2x2 flat ablation!
#   Plan B   (~1.6h): Adaptive Sym-VCAMP v2 (seed=44, 1800 -> 3000) + 3-suite eval
#                     -> Completes full 3-seed (s42, s43, s44) statistical rigor!
# =============================================================================
set -u

export CONDA_PREFIX=/data/envs/isaaclab
export PYTHON=/data/envs/isaaclab/bin/python
export ISAACLAB_PATH=/data/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"

LAB=/data/legged_lab
RUNROOT=$LAB/logs/rsl_rl/g1_amp
TASK="LeggedLab-Isaac-AMP-G1-v0"
VELS="0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5,2.75,3.0"

mkdir -p /data/logs /data/progress /data/eval_out

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
kill_train() { pgrep -f "rsl_rl/[t]rain.py" | xargs -r kill -9 2>/dev/null; }

eval_all() {
    local run_name="$1"
    local ckpt_name="$2"
    local tag="$3"
    local ckpt_full="$RUNROOT/$run_name/$ckpt_name"
    local stem="${ckpt_name%.pt}"

    export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=0 AMP_ADAPTIVE_PERTURB=0
    unset AMP_FIXED_LERP
    export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

    log "--- Full Eval Suite [$tag] ($run_name/$ckpt_name) ---"
    cd "$LAB" || return 1

    "$PYTHON" /data/setup/eval_terrain_and_push.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --tag "$tag" --envs_per_scen 24 --steps 1000 \
        --out /data/eval_out > "/data/logs/bench_terrain_${tag}.log" 2>&1
    grep -E "Survival:|OVERALL_MEAN" "/data/logs/bench_terrain_${tag}.log" || true

    RUN="$run_name" CKPT="$ckpt_name" TAG="${tag}_sweep11" VELS="$VELS" STEPS=1500 \
        bash /data/setup/10_eval_gait.sh > "/data/logs/eval_${tag}_sweep11.log" 2>&1

    rm -f "/data/eval_out/traj360_${stem}.npz"
    "$PYTHON" /data/setup/eval_360_trajectories.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out --steps 1800 \
        > "/data/logs/eval_${tag}_traj360.log" 2>&1
    [ -f "/data/eval_out/traj360_${stem}.npz" ] && mv -f "/data/eval_out/traj360_${stem}.npz" "/data/eval_out/traj360_${tag}.npz"
}

train_until_ckpt() {
    local train_log="$1"
    local run_file="$2"
    local target_ckpt="$3"
    shift 3

    kill_train
    sleep 2
    : > "$train_log"
    touch /tmp/train62_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    for _ in $(seq 1 90); do
        sleep 4
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train62_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
        [ -n "$newrun" ] && break
    done
    echo "$newrun" > "$run_file"
    log "Detected run_dir=$newrun"

    local last_n=0
    local stall=0
    while kill -0 $tpid 2>/dev/null; do
        sleep 15
        local n=$(grep -c "Learning iteration" "$train_log" 2>/dev/null || echo 0)
        if [ "$n" = "$last_n" ]; then
            stall=$((stall + 15))
        else
            stall=0
            last_n=$n
        fi
        if [ -n "$newrun" ] && [ -f "$newrun/$target_ckpt" ]; then
            log "Detected $newrun/$target_ckpt! Waiting 8s for flush..."
            sleep 8
            kill_train
            break
        fi
        if [ "$stall" -ge 420 ]; then
            log "!! Train stalled ${stall}s -> kill"
            kill_train
            break
        fi
    done
    sleep 3
}

# =============================================================================
# PLAN A-1: Static Lambda Midpoint -- Fixed-lambda=0.65 (SEED=42, 1800 -> 3000)
# =============================================================================
log "========== PLAN A-1: Fixed-lambda=0.65 (SEED=42, 1800 -> 3000) =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=0
export AMP_FIXED_LERP=0.65
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_fixedlam065_s42_3000.log" "/data/progress/fixedlam065_s42_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 42 \
    --resume --load_run "2026-12-08_16-26-23"

FX65_RUN=$(cat /data/progress/fixedlam065_s42_run.txt)
if [ -n "$FX65_RUN" ] && [ -f "$FX65_RUN/model_2999.pt" ]; then
    eval_all "$(basename "$FX65_RUN")" "model_2999.pt" "fixedlam065_s42_3000"
    echo "PLANA1_FX65_DONE:$FX65_RUN" > /data/progress/p62_step1_done.txt
fi

# =============================================================================
# PLAN A-2: Flat 2x2 Ablation 4th Cell -- AMP-Base-3000 (Mirror=0, Cond=0)
# =============================================================================
log "========== PLAN A-2: Flat AMP-Base-3000 (Mirror=0, Cond=0, 0 -> 3000) =========="
export AMP_SYMCAMP=0 AMP_DISC_SYMMETRY=0 AMP_OMNI_V1=0 AMP_OMNI_V3=0
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=0 AMP_ADAPTIVE_PERTURB=0
unset AMP_FIXED_LERP
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_amp_base_3000.log" "/data/progress/amp_base_3000_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 3000 --seed 42

BASE_RUN=$(cat /data/progress/amp_base_3000_run.txt)
if [ -n "$BASE_RUN" ] && [ -f "$BASE_RUN/model_2999.pt" ]; then
    eval_all "$(basename "$BASE_RUN")" "model_2999.pt" "amp_base_3000"
    echo "PLANA2_BASE_DONE:$BASE_RUN" > /data/progress/p62_step2_done.txt
fi

# =============================================================================
# PLAN B: Adaptive Sym-VCAMP v2 SEED=44 (1800 -> 3000, completes 3-seed!)
# =============================================================================
log "========== PLAN B: Adaptive Sym-VCAMP v2 SEED=44 (1800 -> 3000) =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=1 AMP_PERTURB_MAX_LERP=0.78
unset AMP_FIXED_LERP
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_adaptive_v2_s44_3000.log" "/data/progress/adaptive_v2_s44_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 44 \
    --resume --load_run "2026-12-08_16-26-23"

S44_RUN=$(cat /data/progress/adaptive_v2_s44_run.txt)
if [ -n "$S44_RUN" ] && [ -f "$S44_RUN/model_2999.pt" ]; then
    eval_all "$(basename "$S44_RUN")" "model_2999.pt" "adaptive_v2_s44_3000"
    echo "PLANB_S44_DONE:$S44_RUN" > /data/progress/p62_step3_done.txt
fi

log "========== ALL PIPELINE 62 (PLAN A + PLAN B) COMPLETE =========="
