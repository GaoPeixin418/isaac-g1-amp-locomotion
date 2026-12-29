#!/usr/bin/env bash
# =============================================================================
# 63_complete_3seed_baselines.sh (RTX 3090 Autonomous Multi-Seed Completion)
#
# Already complete at 3 seeds:
#   - Adaptive Sym-VCAMP v2 (Ours): s42, s43, s44  [DONE]
#
# Completes full 3-seed (s42, s43, s44) coverage across ALL static-lambda
# terrain baselines in strict priority order (~87-95 min each on RTX 3090):
#   Step 1 (~1.5h): Fixed-lambda=0.50 (seed=44) -> 3-seed DONE for 0.50!
#   Step 2 (~1.5h): Fixed-lambda=0.65 (seed=43) -> 2-seed for 0.65
#   Step 3 (~1.5h): Fixed-lambda=0.78 (seed=43) -> 2-seed for 0.78
#   Step 4 (~1.5h): Fixed-lambda=0.65 (seed=44) -> 3-seed DONE for 0.65!
#   Step 5 (~1.5h): Fixed-lambda=0.78 (seed=44) -> 3-seed DONE for 0.78!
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
    touch /tmp/train63_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    # Extended cold-start detection window (up to 10 min for first Isaac Sim startup)
    for _ in $(seq 1 120); do
        sleep 5
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train63_mark 2>/dev/null | grep -v "_FAKE_" | sort | tail -1)
        [ -n "$newrun" ] && break
        kill -0 $tpid 2>/dev/null || break
    done
    if [ -z "$newrun" ]; then
        newrun=$(ls -dt "$RUNROOT"/2026-* 2>/dev/null | head -1)
    fi
    echo "$newrun" > "$run_file"
    log "Detected run_dir=$newrun"

    local last_n=0
    local stall=0
    while kill -0 $tpid 2>/dev/null; do
        sleep 15
        # Re-check run_dir if still empty
        if [ -z "$newrun" ]; then
            newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train63_mark 2>/dev/null | grep -v "_FAKE_" | sort | tail -1)
            [ -n "$newrun" ] && echo "$newrun" > "$run_file" && log "Late-detected run_dir=$newrun"
        fi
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

run_fixed_lam_seed() {
    local step_name="$1"
    local lam="$2"
    local seed="$3"
    local tag="$4"
    local done_file="$5"

    log "========== $step_name: Fixed-lambda=$lam (SEED=$seed, 1800 -> 3000) =========="
    export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=0
    export AMP_FIXED_LERP="$lam"
    export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

    local tlog="/data/logs/train_${tag}.log"
    local rfile="/data/progress/${tag}_run.txt"

    train_until_ckpt "$tlog" "$rfile" "model_2999.pt" \
        --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed "$seed" \
        --resume --load_run "2026-12-08_16-26-23"

    local rdir
    rdir=$(cat "$rfile")
    if [ -n "$rdir" ] && [ -f "$rdir/model_2999.pt" ]; then
        eval_all "$(basename "$rdir")" "model_2999.pt" "$tag"
        echo "${step_name}_DONE:$rdir" > "/data/progress/${done_file}"
    else
        log "!! FAILED or missing model_2999.pt for $tag (run_dir=$rdir)"
    fi
}

run_fixed_lam_seed "STEP 1" "0.50" "44" "fixedlam050_s44_3000" "p63_step1_done.txt"
run_fixed_lam_seed "STEP 2" "0.65" "43" "fixedlam065_s43_3000" "p63_step2_done.txt"
run_fixed_lam_seed "STEP 3" "0.78" "43" "fixedlam078_s43_3000" "p63_step3_done.txt"
run_fixed_lam_seed "STEP 4" "0.65" "44" "fixedlam065_s44_3000" "p63_step4_done.txt"
run_fixed_lam_seed "STEP 5" "0.78" "44" "fixedlam078_s44_3000" "p63_step5_done.txt"

log "========== ALL PIPELINE 63 (FULL 3-SEED STATIC BASELINES) COMPLETE =========="
