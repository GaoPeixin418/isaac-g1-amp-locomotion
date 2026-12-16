#!/usr/bin/env bash
# =============================================================================
# 53_train_cond82d_and_resume_symcamp.sh
#   Stage 1 (~98 min):
#     Train strict single-variable 2x2 ablation cell "Cond-82D" (SEED=42, 0 -> 1801 iter):
#       AMP_SYMCAMP=1 (82D velocity-conditioned discriminator D(x, c), zero leakage)
#       AMP_DISC_SYMMETRY=0 (NO discriminator mirror aug / NO mirror reward averaging)
#       All other knobs identical to Sym-CAMP-1800 (zero handcrafted penalties, style_scale=1.5).
#     Then immediately run 11-speed sweep + fixed 28-pt coverage + 16-pt switch evals!
#
#   Stage 2 (~67 min):
#     Resume Sym-CAMP (SEED=42, AMP_SYMCAMP=1, AMP_DISC_SYMMETRY=1) from
#     2026-12-08_16-26-23/model_1800.pt + 1200 iter -> model_2999.pt (3000 total),
#     then run 11-speed sweep + fixed 28-pt coverage + 16-pt switch evals + walk10 video!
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

run_three_evals() {
    local run_name="$1"
    local ckpt_name="$2"
    local tag="$3"
    local disc_sym="$4"
    local ckpt_full="$RUNROOT/$run_name/$ckpt_name"
    local stem="${ckpt_name%.pt}"

    log "--- Eval [$tag] ($run_name/$ckpt_name, AMP_DISC_SYMMETRY=$disc_sym) ---"
    export AMP_SYMCAMP=1
    export AMP_DISC_SYMMETRY="$disc_sym"
    export AMP_OMNI_V1=0
    export AMP_OMNI_V3=1
    export AMP_ADAPTIVE_LERP=0
    export LEG_ASYM_WEIGHT=0.0
    export NO_HOP_WEIGHT=0.0
    export AMP_STYLE_SCALE=1.5
    export LEG_ASYM_WARMUP_STEPS=0

    # 1) 11-speed gait sweep
    RUN="$run_name" CKPT="$ckpt_name" TAG="${tag}_sweep11" VELS="$VELS" STEPS=1500 \
        bash /data/setup/10_eval_gait.sh > "/data/logs/eval_${tag}_sweep11.log" 2>&1
    ls -lh "/data/eval_out/gait_${tag}_sweep11.npz" 2>/dev/null || log "!! WARN missing sweep11 npz for $tag"

    # 2) Fixed 28-pt command coverage
    rm -f "/data/eval_out/coverage_${stem}.npz"
    cd "$LAB" || return 1
    "$PYTHON" /data/setup/eval_coverage.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out --steps 300 \
        > "/data/logs/eval_${tag}_cov.log" 2>&1
    if [ -f "/data/eval_out/coverage_${stem}.npz" ]; then
        mv -f "/data/eval_out/coverage_${stem}.npz" "/data/eval_out/coverage_${tag}.npz"
        ls -lh "/data/eval_out/coverage_${tag}.npz"
    else
        log "!! WARN missing coverage npz for $tag"
    fi

    # 3) 16-pt constant-vs-switch coverage
    rm -f "/data/eval_out/coverage_switch_${stem}.npz"
    "$PYTHON" /data/setup/eval_coverage_switch.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out \
        > "/data/logs/eval_${tag}_switch.log" 2>&1
    if [ -f "/data/eval_out/coverage_switch_${stem}.npz" ]; then
        mv -f "/data/eval_out/coverage_switch_${stem}.npz" "/data/eval_out/coverage_switch_${tag}.npz"
        ls -lh "/data/eval_out/coverage_switch_${tag}.npz"
    else
        log "!! WARN missing coverage_switch npz for $tag"
    fi
}

# =============================================================================
# STAGE 0: Quick 90s re-run of fixed eval_coverage.py on Sym-CAMP-1800
#          (verifying the fwd 2.50 standing-env bug fix!)
# =============================================================================
log "========== STAGE 0: Fixed coverage check on Sym-CAMP-1800 =========="
export AMP_SYMCAMP=1 AMP_DISC_SYMMETRY=1 AMP_OMNI_V1=0 AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0 LEG_ASYM_WEIGHT=0.0 NO_HOP_WEIGHT=0.0 AMP_STYLE_SCALE=1.5
cd "$LAB" || exit 1
rm -f /data/eval_out/coverage_model_1800.npz
"$PYTHON" /data/setup/eval_coverage.py --task "$TASK" --headless \
    --checkpoint "$RUNROOT/2026-12-08_16-26-23/model_1800.pt" --out /data/eval_out --steps 300 \
    > /data/logs/eval_symcamp_1800_cov_fixed.log 2>&1
if [ -f /data/eval_out/coverage_model_1800.npz ]; then
    mv -f /data/eval_out/coverage_model_1800.npz /data/eval_out/coverage_symcamp_1800_fixed.npz
    log "STAGE 0 OK -> /data/eval_out/coverage_symcamp_1800_fixed.npz"
fi

# =============================================================================
# STAGE 1: Train Cond-82D (AMP_SYMCAMP=1, AMP_DISC_SYMMETRY=0, 0 -> 1801 iter)
# =============================================================================
log "========== STAGE 1: Train Cond-82D (0 -> 1801 iter, SEED=42) =========="
kill_train
sleep 2

export AMP_SYMCAMP=1
export AMP_DISC_SYMMETRY=0
export AMP_OMNI_V1=0
export AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0
export LEG_ASYM_WEIGHT=0.0
export NO_HOP_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

COND_LOG="/data/logs/train_cond82d_s42.log"
COND_RUN_FILE="/data/progress/cond82d_s42_run_dir.txt"
: > "$COND_LOG"
touch /tmp/cond82d_mark

cd "$LAB" || exit 1
nohup "$PYTHON" scripts/rsl_rl/train.py \
    --task "$TASK" --headless --num_envs 4096 \
    --max_iterations 1801 --seed 42 \
    >> "$COND_LOG" 2>&1 &
TPID=$!
disown $TPID 2>/dev/null
log "Cond-82D train pid=$TPID"

COND_RUN=""
for _ in $(seq 1 90); do
    sleep 5
    COND_RUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/cond82d_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
    [ -n "$COND_RUN" ] && break
done
echo "$COND_RUN" > "$COND_RUN_FILE"
log "Cond-82D run_dir=$COND_RUN"

last_n=0
stall=0
while kill -0 $TPID 2>/dev/null; do
    sleep 20
    n=$(grep -c "Learning iteration" "$COND_LOG" 2>/dev/null || echo 0)
    if [ "$n" = "$last_n" ]; then
        stall=$((stall + 20))
    else
        stall=0
        last_n=$n
    fi
    if [ -n "$COND_RUN" ] && [ -f "$COND_RUN/model_1800.pt" ]; then
        log "Detected $COND_RUN/model_1800.pt! Waiting 8s for clean flush..."
        sleep 8
        kill_train
        break
    fi
    if [ "$stall" -ge 420 ]; then
        log "!! Cond-82D stalled ${stall}s -> kill"
        kill_train
        break
    fi
done
sleep 5

if [ -n "$COND_RUN" ] && [ -f "$COND_RUN/model_1800.pt" ]; then
    log "STAGE 1 TRAIN DONE: $COND_RUN/model_1800.pt"
    run_three_evals "$(basename "$COND_RUN")" "model_1800.pt" "cond82d_1800" "0"
    echo "STAGE1_COND82D_DONE" > /data/progress/stage1_cond82d_done.txt
else
    log "!! STAGE 1 FAILED to produce model_1800.pt"
fi

# =============================================================================
# STAGE 2: Resume Sym-CAMP (2026-12-08_16-26-23/model_1800.pt + 1200 -> 3000)
# =============================================================================
log "========== STAGE 2: Resume Sym-CAMP (1800 -> 3000 iter, SEED=42) =========="
kill_train
sleep 3

export AMP_SYMCAMP=1
export AMP_DISC_SYMMETRY=1
export AMP_OMNI_V1=0
export AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0
export LEG_ASYM_WEIGHT=0.0
export NO_HOP_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

SYM3K_LOG="/data/logs/train_symcamp_3000_s42.log"
SYM3K_RUN_FILE="/data/progress/symcamp_3000_s42_run_dir.txt"
: > "$SYM3K_LOG"
touch /tmp/symcamp3k_mark

cd "$LAB" || exit 1
nohup "$PYTHON" scripts/rsl_rl/train.py \
    --task "$TASK" --headless --num_envs 4096 \
    --max_iterations 1200 --seed 42 \
    --resume --load_run "2026-12-08_16-26-23" \
    >> "$SYM3K_LOG" 2>&1 &
TPID=$!
disown $TPID 2>/dev/null
log "Sym-CAMP-3000 train pid=$TPID"

SYM3K_RUN=""
for _ in $(seq 1 90); do
    sleep 5
    SYM3K_RUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/symcamp3k_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
    [ -n "$SYM3K_RUN" ] && break
done
echo "$SYM3K_RUN" > "$SYM3K_RUN_FILE"
log "Sym-CAMP-3000 run_dir=$SYM3K_RUN"

last_n=0
stall=0
while kill -0 $TPID 2>/dev/null; do
    sleep 20
    n=$(grep -c "Learning iteration" "$SYM3K_LOG" 2>/dev/null || echo 0)
    if [ "$n" = "$last_n" ]; then
        stall=$((stall + 20))
    else
        stall=0
        last_n=$n
    fi
    if [ -n "$SYM3K_RUN" ] && [ -f "$SYM3K_RUN/model_2999.pt" ]; then
        log "Detected $SYM3K_RUN/model_2999.pt! Waiting 8s for clean flush..."
        sleep 8
        kill_train
        break
    fi
    if [ "$stall" -ge 420 ]; then
        log "!! Sym-CAMP-3000 stalled ${stall}s -> kill"
        kill_train
        break
    fi
done
sleep 5

if [ -n "$SYM3K_RUN" ]; then
    BEST_CKPT=$(ls -1 "$SYM3K_RUN"/model_*.pt 2>/dev/null | sort -V | tail -1)
    if [ -n "$BEST_CKPT" ]; then
        BEST_NAME=$(basename "$BEST_CKPT")
        log "STAGE 2 TRAIN DONE: $SYM3K_RUN/$BEST_NAME"
        run_three_evals "$(basename "$SYM3K_RUN")" "$BEST_NAME" "symcamp_3000" "1"
        RUN="$(basename "$SYM3K_RUN")" CKPT="$BEST_NAME" TAG="symcamp_3000" VIDEO_LEN=600 \
            bash /data/setup/40_video_v23.sh > /data/logs/video_symcamp_3000_walk10.log 2>&1
        echo "STAGE2_SYMCAMP3000_DONE:$BEST_NAME" > /data/progress/stage2_symcamp3000_done.txt
    fi
fi

log "========== ALL PIPELINE 53 TASKS COMPLETE =========="
