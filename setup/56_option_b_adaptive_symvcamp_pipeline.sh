#!/usr/bin/env bash
# =============================================================================
# 56_option_b_adaptive_symvcamp_pipeline.sh  (RTX 4090 2-Hour Option B Pipeline)
#
#   Stage 1 (~4 min):
#     Zero-Shot 6-Scenario Multi-Terrain & Extreme-Push Baseline Audit on
#     flat-trained 3000-iter models: Sym-VCAMP-3000, Cond-82D-3000, Sym-82D-3000.
#
#   Stage 2 (~58 min):
#     Train Flagship Adaptive Sym-VCAMP (1800 -> 3000 iter, SEED=42):
#       AMP_SYMCAMP=1, AMP_DISC_SYMMETRY=1, AMP_ADAPTIVE_TERRAIN=1, AMP_ADAPTIVE_PERTURB=1
#     Evaluate on:
#       (a) 6-Scenario Terrain & Push Benchmark (@2600 & @2999)
#       (b) Flat-ground 11-speed clean sweep & 360-degree trajectories (@2999)
#       (c) Record Before-vs-After Rough-Terrain+Push videos & 360-Fig8 video!
#
#   Stage 3 (~38 min):
#     Train Strict Single-Variable Ablation Control: Fixed-lambda Terrain Sym-VCAMP
#     (1800 -> 2601 iter, SEED=42):
#       AMP_SYMCAMP=1, AMP_DISC_SYMMETRY=1, AMP_ADAPTIVE_TERRAIN=1, AMP_ADAPTIVE_PERTURB=0
#     Evaluate @2600 on 6-Scenario Terrain & Push + Flat 11-speed sweep (isolating
#     the exact algorithmic contribution of Perturbation-Aware Style Gate lambda_t!).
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

run_terrain_bench() {
    local run_name="$1"
    local ckpt_name="$2"
    local tag="$3"
    local mode="$4"   # symcamp | cond82d | sym82d

    export AMP_ADAPTIVE_TERRAIN=0
    export AMP_ADAPTIVE_PERTURB=0
    export AMP_ADAPTIVE_LERP=0
    export LEG_ASYM_WEIGHT=0.0
    export NO_HOP_WEIGHT=0.0
    export AMP_STYLE_SCALE=1.5
    export LEG_ASYM_WARMUP_STEPS=0
    if [ "$mode" = "symcamp" ]; then
        export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    elif [ "$mode" = "cond82d" ]; then
        export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=0 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    elif [ "$mode" = "sym82d" ]; then
        export AMP_SYMCAMP=0 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=1 AMP_OMNI_V3=0
    fi

    log "--- 6-Scenario Terrain & Push Benchmark [$tag] ($run_name/$ckpt_name) ---"
    cd "$LAB" || return 1
    "$PYTHON" /data/setup/eval_terrain_and_push.py --task "$TASK" --headless \
        --checkpoint "$RUNROOT/$run_name/$ckpt_name" --tag "$tag" --envs_per_scen 24 --steps 1000 \
        --out /data/eval_out > "/data/logs/bench_terrain_${tag}.log" 2>&1
    grep -E "Survival:|OVERALL_MEAN" "/data/logs/bench_terrain_${tag}.log" || tail -n 15 "/data/logs/bench_terrain_${tag}.log"
}

run_flat_preservation_evals() {
    local run_name="$1"
    local ckpt_name="$2"
    local tag="$3"
    local ckpt_full="$RUNROOT/$run_name/$ckpt_name"
    local stem="${ckpt_name%.pt}"

    export AMP_ADAPTIVE_TERRAIN=0
    export AMP_ADAPTIVE_PERTURB=0
    export AMP_ADAPTIVE_LERP=0
    export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
    export LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 LEG_ASYM_WARMUP_STEPS=0

    log "--- Flat Preservation Evals (11-speed + 360-traj) [$tag] ---"
    RUN="$run_name" CKPT="$ckpt_name" TAG="${tag}_sweep11" VELS="$VELS" STEPS=1500 \
        bash /data/setup/10_eval_gait.sh > "/data/logs/eval_${tag}_sweep11.log" 2>&1

    cd "$LAB" || return 1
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
    touch /tmp/train56_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    for _ in $(seq 1 90); do
        sleep 4
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train56_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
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
# STAGE 1: Zero-Shot 6-Scenario Generalization Audit on Flat 3000-iter Models
# =============================================================================
if [ ! -f /data/progress/p56_stage1_done.txt ]; then
    log "========== STAGE 1: Zero-Shot Multi-Terrain & Push Baseline Audit =========="
    run_terrain_bench "2026-12-16_13-12-55" "model_2999.pt" "symcamp_3000_flat" "symcamp"
    run_terrain_bench "2026-12-16_15-08-37" "model_2999.pt" "cond82d_3000_flat" "cond82d"
    run_terrain_bench "2026-12-16_16-13-39" "model_2999.pt" "sym82d_3000_flat" "sym82d"
    echo "STAGE1_BENCH_DONE" > /data/progress/p56_stage1_done.txt
    log "========== STAGE 1 COMPLETE =========="
else
    log "========== STAGE 1 ALREADY DONE (skipping directly to Stage 2) =========="
fi

# =============================================================================
# STAGE 2: Flagship Adaptive Sym-VCAMP (Mixed Terrain + Perturbation Style Gate)
#          Resume 2026-12-08_16-26-23/model_1800.pt + 1200 -> 3000 iter
# =============================================================================
log "========== STAGE 2: Train Adaptive Sym-VCAMP (1800 -> 3000, PERTURB=1, TERRAIN=1) =========="
export AMP_SYMCAMP=1
export AMP_DISC_SYMMETRY=1
export AMP_OMNI_V1=0
export AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0
export AMP_ADAPTIVE_TERRAIN=1
export AMP_ADAPTIVE_PERTURB=1
export AMP_PERTURB_MAX_LERP=0.92
export LEG_ASYM_WEIGHT=0.0
export NO_HOP_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_adaptive_symvcamp_3000.log" "/data/progress/adaptive_symvcamp_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 42 \
    --resume --load_run "2026-12-08_16-26-23"

ADAPT_RUN=$(cat /data/progress/adaptive_symvcamp_run.txt)
if [ -n "$ADAPT_RUN" ] && [ -f "$ADAPT_RUN/model_2999.pt" ]; then
    ADAPT_BASE=$(basename "$ADAPT_RUN")
    run_terrain_bench "$ADAPT_BASE" "model_2999.pt" "adaptive_symvcamp_3000" "symcamp"
    [ -f "$ADAPT_RUN/model_2600.pt" ] && run_terrain_bench "$ADAPT_BASE" "model_2600.pt" "adaptive_symvcamp_2600" "symcamp"
    run_flat_preservation_evals "$ADAPT_BASE" "model_2999.pt" "adaptive_symvcamp_3000"

    # Record Before-vs-After Rough-Terrain + Strong-Push Showcase Videos!
    log "--- Recording Before-vs-After Terrain+Push Videos ---"
    export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1 AMP_ADAPTIVE_TERRAIN=0 AMP_ADAPTIVE_PERTURB=0
    cd "$LAB" || exit 1
    "$PYTHON" /data/setup/record_terrain_push_video.py \
        --checkpoint "$ADAPT_RUN/model_2999.pt" \
        --out_mp4 "/data/videos/adaptive_symvcamp_3000_terrain_push.mp4" --steps 1200 \
        > /data/logs/video_adaptive_terrain_push.log 2>&1
    "$PYTHON" /data/setup/record_terrain_push_video.py \
        --checkpoint "$RUNROOT/2026-12-16_13-12-55/model_2999.pt" \
        --out_mp4 "/data/videos/flat_symvcamp_3000_terrain_push.mp4" --steps 1200 \
        > /data/logs/video_flat_terrain_push.log 2>&1
    ls -lh /data/videos/*terrain_push.mp4 2>/dev/null
    echo "STAGE2_ADAPTIVE_DONE:$ADAPT_RUN" > /data/progress/p56_stage2_done.txt
fi

# =============================================================================
# STAGE 3: Strict Single-Variable Ablation: Fixed-lambda Terrain Sym-VCAMP
#          (TERRAIN=1, PERTURB=0, 1800 -> 2601 iter, matched against @2600!)
# =============================================================================
log "========== STAGE 3: Train Fixed-lambda Terrain Control (1800 -> 2601, PERTURB=0, TERRAIN=1) =========="
export AMP_SYMCAMP=1
export AMP_DISC_SYMMETRY=1
export AMP_OMNI_V1=0
export AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0
export AMP_ADAPTIVE_TERRAIN=1
export AMP_ADAPTIVE_PERTURB=0
export LEG_ASYM_WEIGHT=0.0
export NO_HOP_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

train_until_ckpt "/data/logs/train_fixedlam_terrain_2600.log" "/data/progress/fixedlam_terrain_run.txt" "model_2600.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 801 --seed 42 \
    --resume --load_run "2026-12-08_16-26-23"

FIX_RUN=$(cat /data/progress/fixedlam_terrain_run.txt)
if [ -n "$FIX_RUN" ] && [ -f "$FIX_RUN/model_2600.pt" ]; then
    FIX_BASE=$(basename "$FIX_RUN")
    run_terrain_bench "$FIX_BASE" "model_2600.pt" "fixedlam_terrain_2600" "symcamp"
    run_flat_preservation_evals "$FIX_BASE" "model_2600.pt" "fixedlam_terrain_2600"
    echo "STAGE3_FIXEDLAM_DONE:$FIX_RUN" > /data/progress/p56_stage3_done.txt
fi

log "========== ALL PIPELINE 56 TASKS COMPLETE =========="
