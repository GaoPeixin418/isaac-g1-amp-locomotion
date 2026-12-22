#!/usr/bin/env bash
# =============================================================================
# 60_videos_and_multiseed.sh
#
#   Step 1 (~5 min): Record 3-way uneven terrain (4cm curbs + rough + 11deg slope)
#     + periodic ±1.30 m/s lateral push showcase videos (with --enable_cameras!):
#       1) adaptive_v2_3000_terrain_push.mp4   (Ours: Adaptive Sym-VCAMP v2)
#       2) fixedlam_v2_3000_terrain_push.mp4   (Control: Fixed-lambda Terrain v2)
#       3) flat_symvcamp_3000_terrain_push.mp4 (Baseline: Flat Sym-VCAMP-3000)
#
#   Step 2 (~90 min on RTX 3090):
#     Train Fixed-lambda Terrain v2 (PERTURB=0, SEED=43, 1800 -> 3000) + full evals
#     -> Completes matched 2-seed vs 2-seed (seed=42,43) single-variable ablation!
#
#   Step 3 (Bonus if server stays on):
#     Train Adaptive Sym-VCAMP v2 (PERTURB=1, SEED=44, 1800 -> 3000) + full evals
#     -> Completes full 3-seed (seed=42,43,44) statistical rigor!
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

mkdir -p /data/logs /data/progress /data/eval_out /data/videos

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
    export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

    log "--- Full Eval Suite [$tag] ($run_name/$ckpt_name) ---"
    cd "$LAB" || return 1

    "$PYTHON" /data/setup/eval_terrain_and_push.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --tag "$tag" --envs_per_scen 24 --steps 1000 \
        --out /data/eval_out > "/data/logs/bench_terrain_${tag}.log" 2>&1
    grep -E "Survival:|OVERALL_MEAN" "/data/logs/bench_terrain_${tag}.log"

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
    touch /tmp/train60_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    for _ in $(seq 1 90); do
        sleep 4
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train60_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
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
    sleep 4
}

# =============================================================================
# STEP 1: Record 3-Way Uneven Terrain + Push Showcase Videos (~5 min)
# =============================================================================
log "========== STEP 1: Record 3-Way Terrain+Push Showcase Videos =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1 AMP_ADAPTIVE_TERRAIN=0 AMP_ADAPTIVE_PERTURB=0
cd "$LAB" || exit 1

"$PYTHON" /data/setup/record_terrain_push_video.py --enable_cameras \
    --checkpoint "$RUNROOT/2026-12-17_17-24-17/model_2999.pt" \
    --out_mp4 "/data/videos/adaptive_v2_3000_terrain_push.mp4" --steps 1200 \
    > /data/logs/vid60_adaptive_v2.log 2>&1
log "Video 1 (Adaptive v2): $(ls -lh /data/videos/adaptive_v2_3000_terrain_push.mp4 2>/dev/null || echo FAILED)"

"$PYTHON" /data/setup/record_terrain_push_video.py --enable_cameras \
    --checkpoint "$RUNROOT/2026-12-22_10-33-29/model_2999.pt" \
    --out_mp4 "/data/videos/fixedlam_v2_3000_terrain_push.mp4" --steps 1200 \
    > /data/logs/vid60_fixedlam_v2.log 2>&1
log "Video 2 (Fixed-lambda v2): $(ls -lh /data/videos/fixedlam_v2_3000_terrain_push.mp4 2>/dev/null || echo FAILED)"

"$PYTHON" /data/setup/record_terrain_push_video.py --enable_cameras \
    --checkpoint "$RUNROOT/2026-12-16_13-12-55/model_2999.pt" \
    --out_mp4 "/data/videos/flat_symvcamp_3000_terrain_push.mp4" --steps 1200 \
    > /data/logs/vid60_flat_symvcamp.log 2>&1
log "Video 3 (Flat Sym-VCAMP): $(ls -lh /data/videos/flat_symvcamp_3000_terrain_push.mp4 2>/dev/null || echo FAILED)"

echo "STEP1_VIDEOS_DONE" > /data/progress/p60_step1_done.txt

# =============================================================================
# STEP 2: Fixed-lambda Terrain v2 SEED=43 (PERTURB=0, 1800 -> 3000)
# =============================================================================
log "========== STEP 2: Fixed-lambda Terrain v2 SEED=43 (1800 -> 3000) =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=0
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_fixedlam_v2_s43_3000.log" "/data/progress/fixedlam_v2_s43_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 43 \
    --resume --load_run "2026-12-08_16-26-23"

FX43_RUN=$(cat /data/progress/fixedlam_v2_s43_run.txt)
if [ -n "$FX43_RUN" ] && [ -f "$FX43_RUN/model_2999.pt" ]; then
    eval_all "$(basename "$FX43_RUN")" "model_2999.pt" "fixedlam_v2_s43_3000"
    echo "STEP2_FX43_DONE:$FX43_RUN" > /data/progress/p60_step2_done.txt
fi

# =============================================================================
# STEP 3: Adaptive Sym-VCAMP v2 SEED=44 (PERTURB=1, 1800 -> 3000)
# =============================================================================
log "========== STEP 3: Adaptive Sym-VCAMP v2 SEED=44 (1800 -> 3000) =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=1 AMP_PERTURB_MAX_LERP=0.78
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_adaptive_v2_s44_3000.log" "/data/progress/adaptive_v2_s44_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 44 \
    --resume --load_run "2026-12-08_16-26-23"

S44_RUN=$(cat /data/progress/adaptive_v2_s44_run.txt)
if [ -n "$S44_RUN" ] && [ -f "$S44_RUN/model_2999.pt" ]; then
    eval_all "$(basename "$S44_RUN")" "model_2999.pt" "adaptive_v2_s44_3000"
    echo "STEP3_S44_DONE:$S44_RUN" > /data/progress/p60_step3_done.txt
fi

log "========== ALL PIPELINE 60 TASKS COMPLETE =========="
