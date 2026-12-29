#!/usr/bin/env bash
# =============================================================================
# 64_complete_flat_2x2_3seed.sh (RTX 4090 Autonomous Full 3-Seed Flat 2x2 Ablation)
#
# Completes full 3-seed (s42, s43, s44) coverage across ALL FOUR flat-ground 2x2
# ablation groups (zero handcrafted gait penalties, 0 -> 3000 iter + 3-suite eval):
#   Step 1 (~2.4h): Sym-VCAMP (seed=43)  [Cond=1, Sym=1]
#   Step 2 (~2.4h): Sym-VCAMP (seed=44)  [Cond=1, Sym=1] -> Sym-VCAMP 3-seed DONE
#   Step 3 (~2.2h): AMP-Base  (seed=43)  [Cond=0, Sym=0]
#   Step 4 (~2.2h): AMP-Base  (seed=44)  [Cond=0, Sym=0] -> AMP-Base  3-seed DONE
#   Step 5 (~2.3h): VC-AMP    (seed=43)  [Cond=1, Sym=0]
#   Step 6 (~2.3h): VC-AMP    (seed=44)  [Cond=1, Sym=0] -> VC-AMP    3-seed DONE
#   Step 7 (~2.4h): Sym-AMP   (seed=43)  [Cond=0, Sym=1]
#   Step 8 (~2.4h): Sym-AMP   (seed=44)  [Cond=0, Sym=1] -> Sym-AMP   3-seed DONE
#
# Features:
#   - Automatic skip of already-completed steps via /data/progress/p64_step*_done.txt
#   - Automatic partial-checkpoint resume if a step was interrupted by auto-shutdown!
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

set_flat_mode_env() {
    local mode="$1"   # symcamp | amp_base | cond82d | sym82d
    export AMP_ADAPTIVE_LERP=0
    export AMP_ADAPTIVE_TERRAIN=0
    export AMP_ADAPTIVE_PERTURB=0
    unset AMP_FIXED_LERP
    export LEG_ASYM_WEIGHT=0.0
    export NO_HOP_WEIGHT=0.0
    export AMP_STYLE_SCALE=1.5
    export LEG_ASYM_WARMUP_STEPS=0

    if [ "$mode" = "symcamp" ]; then
        export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    elif [ "$mode" = "amp_base" ]; then
        export AMP_SYMCAMP=0 AMP_DISC_SYMMETRY=0 AMP_OMNI_V1=0 AMP_OMNI_V3=0
    elif [ "$mode" = "cond82d" ]; then
        export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=0 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    elif [ "$mode" = "sym82d" ]; then
        export AMP_SYMCAMP=0 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=1 AMP_OMNI_V3=0
    else
        log "!! Unknown mode: $mode"
        return 1
    fi
}

eval_all() {
    local run_name="$1"
    local ckpt_name="$2"
    local tag="$3"
    local mode="$4"
    local ckpt_full="$RUNROOT/$run_name/$ckpt_name"
    local stem="${ckpt_name%.pt}"

    set_flat_mode_env "$mode"

    log "--- Full Eval Suite [$tag] ($run_name/$ckpt_name, mode=$mode) ---"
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
    ls -lh "/data/eval_out/terrain_bench_${tag}.npz" "/data/eval_out/gait_${tag}_sweep11.npz" "/data/eval_out/traj360_${tag}.npz" 2>/dev/null || true
}

train_until_ckpt() {
    local train_log="$1"
    local run_file="$2"
    local target_ckpt="$3"
    shift 3

    kill_train
    sleep 2
    : > "$train_log"
    touch /tmp/train64_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    for _ in $(seq 1 120); do
        sleep 5
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train64_mark 2>/dev/null | grep -v "_FAKE_" | sort | tail -1)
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
        if [ -z "$newrun" ]; then
            newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train64_mark 2>/dev/null | grep -v "_FAKE_" | sort | tail -1)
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

run_flat_seed() {
    local step_name="$1"
    local mode="$2"
    local seed="$3"
    local tag="$4"
    local done_file="/data/progress/${5}"

    if [ -f "$done_file" ]; then
        log "========== $step_name [$tag]: ALREADY DONE ($(cat "$done_file")), SKIPPING =========="
        return 0
    fi

    log "========== $step_name: Flat $mode (SEED=$seed, 0 -> 3000) =========="
    set_flat_mode_env "$mode"

    local tlog="/data/logs/train_${tag}.log"
    local rfile="/data/progress/${tag}_run.txt"

    # Check for interrupted partial run so we can resume cleanly without wasting GPU hours!
    local prev_dir=""
    local resume_args=()
    local target_iters=3000
    if [ -f "$rfile" ]; then
        prev_dir=$(cat "$rfile" 2>/dev/null || true)
        if [ -n "$prev_dir" ] && [ -d "$prev_dir" ]; then
            if [ -f "$prev_dir/model_2999.pt" ]; then
                log "Found already-trained $prev_dir/model_2999.pt! Jumping directly to eval_all."
                eval_all "$(basename "$prev_dir")" "model_2999.pt" "$tag" "$mode"
                echo "${step_name}_DONE:$prev_dir" > "$done_file"
                return 0
            fi
            local latest_ckpt
            latest_ckpt=$(ls -1 "$prev_dir"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
            if [ -n "$latest_ckpt" ] && [ "$latest_ckpt" -gt 0 ] && [ "$latest_ckpt" -lt 2999 ]; then
                target_iters=$((3000 - latest_ckpt))
                resume_args=(--resume --load_run "$(basename "$prev_dir")" --checkpoint "model_${latest_ckpt}.pt")
                log "Resuming interrupted $tag from $(basename "$prev_dir")/model_${latest_ckpt}.pt (remaining $target_iters iters)"
            fi
        fi
    fi

    train_until_ckpt "$tlog" "$rfile" "model_2999.pt" \
        --task "$TASK" --headless --num_envs 4096 --max_iterations "$target_iters" --seed "$seed" \
        "${resume_args[@]}"

    local rdir
    rdir=$(cat "$rfile")
    if [ -n "$rdir" ] && [ -f "$rdir/model_2999.pt" ]; then
        eval_all "$(basename "$rdir")" "model_2999.pt" "$tag" "$mode"
        echo "${step_name}_DONE:$rdir" > "$done_file"
    else
        log "!! FAILED or missing model_2999.pt for $tag (run_dir=$rdir)"
    fi
}

run_flat_seed "STEP 1" "symcamp"  "43" "symcamp_s43_3000"  "p64_step1_done.txt"
run_flat_seed "STEP 2" "symcamp"  "44" "symcamp_s44_3000"  "p64_step2_done.txt"
run_flat_seed "STEP 3" "amp_base" "43" "amp_base_s43_3000" "p64_step3_done.txt"
run_flat_seed "STEP 4" "amp_base" "44" "amp_base_s44_3000" "p64_step4_done.txt"
run_flat_seed "STEP 5" "cond82d"  "43" "cond82d_s43_3000"  "p64_step5_done.txt"
run_flat_seed "STEP 6" "cond82d"  "44" "cond82d_s44_3000"  "p64_step6_done.txt"
run_flat_seed "STEP 7" "sym82d"   "43" "sym82d_s43_3000"   "p64_step7_done.txt"
run_flat_seed "STEP 8" "sym82d"   "44" "sym82d_s44_3000"   "p64_step8_done.txt"

log "========== ALL PIPELINE 64 (FULL 3-SEED FLAT 2x2 ABLATION) COMPLETE =========="
