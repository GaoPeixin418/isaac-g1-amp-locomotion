#!/usr/bin/env bash
# =============================================================================
# 57_option_b_v2_complete_pipeline.sh  (2-Hour Self-Contained Option B v2 Run)
#
#   Stage 1 (~72 min on RTX 4090 / ~55-75 min):
#     Train Calibrated Adaptive Sym-VCAMP v2 (1800 -> 3000 iter, SEED=42):
#       - Calibrated perturbation gate: w_xy > 1.25, tilt > 0.26 (~15 deg), max_lerp=0.78
#       - Yaw protection: track_ang_vel_z_exp weight = 1.8
#       - Mixed terrains: 40% flat + 22% rough + 23% slopes + 15% curbs, Friction[0.20,1.20]
#     Immediately evaluate:
#       1) 6-Scenario Terrain & Push Benchmark (@2600 & @2999)
#       2) Flat 11-speed clean sweep + 360-degree trajectories + coverage (@2999)
#       3) Record adaptive_v2_3000_terrain_push.mp4 & adaptive_v2_3000_turn360_fig8.mp4
#
#   Stage 2 (Remaining time bonus):
#     Train Strict Single-Variable Control: Fixed-lambda Terrain v2 (PERTURB=0, 1800 -> 2601)
#     and evaluate @2600 on 6-scenario terrain + flat 11-speed sweep + 360-traj!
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
FIG8_SCRIPT="3,1.0,0,0; 6.5,1.0,0,1.5708; 10,1.0,0,1.5708; 13.5,1.0,0,1.5708; 17,1.0,0,1.5708; 20,1.0,0,0; 23.5,1.0,0,-1.5708; 27,1.0,0,-1.5708; 30.5,1.0,0,-1.5708; 34,1.0,0,-1.5708; 36,1.0,0,0"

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

    # 1) 6-Scenario Terrain & Push Benchmark
    "$PYTHON" /data/setup/eval_terrain_and_push.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --tag "$tag" --envs_per_scen 24 --steps 1000 \
        --out /data/eval_out > "/data/logs/bench_terrain_${tag}.log" 2>&1
    grep -E "Survival:|OVERALL_MEAN" "/data/logs/bench_terrain_${tag}.log"

    # 2) Flat 11-speed clean sweep
    RUN="$run_name" CKPT="$ckpt_name" TAG="${tag}_sweep11" VELS="$VELS" STEPS=1500 \
        bash /data/setup/10_eval_gait.sh > "/data/logs/eval_${tag}_sweep11.log" 2>&1

    # 3) Flat 360-degree trajectories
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
    touch /tmp/train57_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    for _ in $(seq 1 90); do
        sleep 4
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train57_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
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
# STAGE 1: Train Calibrated Adaptive Sym-VCAMP v2 (1800 -> 3000, SEED=42)
# =============================================================================
log "========== STAGE 1: Train Adaptive Sym-VCAMP v2 (1800 -> 3000) =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=1 AMP_PERTURB_MAX_LERP=0.78
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_adaptive_v2_3000.log" "/data/progress/adaptive_v2_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 42 \
    --resume --load_run "2026-12-08_16-26-23"

V2_RUN=$(cat /data/progress/adaptive_v2_run.txt)
if [ -n "$V2_RUN" ] && [ -f "$V2_RUN/model_2999.pt" ]; then
    V2_BASE=$(basename "$V2_RUN")
    eval_all "$V2_BASE" "model_2999.pt" "adaptive_v2_3000"
    [ -f "$V2_RUN/model_2600.pt" ] && eval_all "$V2_BASE" "model_2600.pt" "adaptive_v2_2600"

    # Record Terrain+Push & 360-Fig8 Showcase Videos for Adaptive Sym-VCAMP v2!
    log "--- Recording Adaptive v2 Showcase Videos ---"
    export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1 AMP_ADAPTIVE_TERRAIN=0 AMP_ADAPTIVE_PERTURB=0
    cd "$LAB" || exit 1
    "$PYTHON" /data/setup/record_terrain_push_video.py \
        --checkpoint "$V2_RUN/model_2999.pt" \
        --out_mp4 "/data/videos/adaptive_v2_3000_terrain_push.mp4" --steps 1200 \
        > /data/logs/video_adaptive_v2_terrain_push.log 2>&1

    "$PYTHON" /data/setup/patch_play_cmd.py /data/legged_lab/scripts/rsl_rl/play.py >/dev/null 2>&1
    "$PYTHON" /data/setup/patch_play_env.py >/dev/null 2>&1
    rm -f "$V2_RUN/videos/play/rl-video-step-0.mp4"
    PIN_MODE=omni OMNI_SCRIPT="$FIG8_SCRIPT" RAMP_RATE="1.0" \
    CAM_FOLLOW="1" CAM_EYE="3.2,3.2,2.3" CAM_LOOKAT="0.0,0.0,0.4" \
    TASK=LeggedLab-Isaac-AMP-G1-Play-v0 RUN="$V2_BASE" CKPT="model_2999.pt" NUM_ENVS=1 VIDEO_LEN=1800 \
        bash /data/setup/07_mid_eval.sh > /data/logs/video_adaptive_v2_fig8.log 2>&1
    cp -f "$V2_RUN/videos/play/rl-video-step-0.mp4" "/data/videos/adaptive_v2_3000_turn360_fig8.mp4" 2>/dev/null
    ls -lh /data/videos/adaptive_v2_3000_*.mp4 2>/dev/null
    echo "STAGE1_V2_DONE:$V2_RUN" > /data/progress/p57_stage1_done.txt
fi

# =============================================================================
# STAGE 2 (Bonus): Strict Single-Variable Control (Fixed-lambda Terrain v2, PERTURB=0)
# =============================================================================
log "========== STAGE 2: Fixed-lambda Terrain Control (PERTURB=0, 1800 -> 2601) =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 AMP_ADAPTIVE_TERRAIN=1 AMP_ADAPTIVE_PERTURB=0
export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_fixedlam_v2_2600.log" "/data/progress/fixedlam_v2_run.txt" "model_2600.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 801 --seed 42 \
    --resume --load_run "2026-12-08_16-26-23"

FX_RUN=$(cat /data/progress/fixedlam_v2_run.txt)
if [ -n "$FX_RUN" ] && [ -f "$FX_RUN/model_2600.pt" ]; then
    eval_all "$(basename "$FX_RUN")" "model_2600.pt" "fixedlam_v2_2600"
    echo "STAGE2_FIXEDLAM_DONE:$FX_RUN" > /data/progress/p57_stage2_done.txt
fi

log "========== ALL PIPELINE 57 TASKS COMPLETE =========="
