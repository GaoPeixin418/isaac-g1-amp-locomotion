#!/usr/bin/env bash
# =============================================================================
# 54_rtx4090_full_paper_pipeline.sh  (RTX 4090 3-hour master pipeline)
#
#   Stage 1 (~5 min):
#     - Record 36s 360-degree Figure-8 steering video (symcamp_3000_turn360_fig8.mp4)
#     - Run 5-suite clean eval on Sym-VCAMP-3000 (s42):
#         11-speed clean sweep, 28-pt coverage, 16-pt switch, 360-traj, push/ramp stress
#
#   Stage 2A (~27 min on 4090):
#     - Resume Cond-82D (2026-12-16_11-44-37/model_1800.pt + 1200 -> 3000, Sym=0, Cond=1)
#     - Run full 5-suite eval + record cond82d_3000_turn360_fig8.mp4 (visual A/B comparison!)
#
#   Stage 2B (~27 min on 4090):
#     - Resume Sym-82D (restored_b_omni_1800/model_1800.pt + 1200 -> 3000, Sym=1, Cond=0)
#     - Run full 5-suite eval
#
#   Stage 3 (~65 min on 4090):
#     - Train Sym-VCAMP SEED=43 from scratch (0 -> 3000 iter)
#     - Run full 5-suite eval on both model_1800.pt and model_2999.pt
#
#   Stage 4 (~38 min on 4090, remaining time bonus):
#     - Train Sym-VCAMP SEED=44 from scratch (0 -> 1801 iter)
#     - Run full 5-suite eval on model_1800.pt (completing 3 seeds: 42, 43, 44!)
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

set_mode_env() {
    local mode="$1"   # symcamp | cond82d | sym82d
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
}

record_fig8_video() {
    local run_name="$1"
    local ckpt_name="$2"
    local out_mp4="$3"
    local mode="$4"
    set_mode_env "$mode"

    "$PYTHON" /data/setup/patch_play_cmd.py /data/legged_lab/scripts/rsl_rl/play.py >/dev/null 2>&1
    "$PYTHON" /data/setup/patch_play_env.py >/dev/null 2>&1
    rm -f "$RUNROOT/$run_name/videos/play/rl-video-step-0.mp4"
    log "--- Recording 36s 360-Fig8 video -> /data/videos/$out_mp4 ---"
    PIN_MODE=omni OMNI_SCRIPT="$FIG8_SCRIPT" RAMP_RATE="1.0" \
    CAM_FOLLOW="1" CAM_EYE="3.2,3.2,2.3" CAM_LOOKAT="0.0,0.0,0.4" \
    TASK=LeggedLab-Isaac-AMP-G1-Play-v0 \
    RUN="$run_name" CKPT="$ckpt_name" NUM_ENVS=1 VIDEO_LEN=1800 \
        bash /data/setup/07_mid_eval.sh > "/data/logs/video_${out_mp4%.mp4}.log" 2>&1
    if cp -f "$RUNROOT/$run_name/videos/play/rl-video-step-0.mp4" "/data/videos/$out_mp4" 2>/dev/null; then
        ls -lh "/data/videos/$out_mp4"
    else
        log "!! WARN failed to record $out_mp4"
    fi
}

run_five_evals() {
    local run_name="$1"
    local ckpt_name="$2"
    local tag="$3"
    local mode="$4"
    local ckpt_full="$RUNROOT/$run_name/$ckpt_name"
    local stem="${ckpt_name%.pt}"
    set_mode_env "$mode"

    log "--- 5-Suite Eval [$tag] ($run_name/$ckpt_name, mode=$mode) ---"

    # 1) 11-speed clean sweep (using fixed eval_gait.py with is_standing_env=False)
    RUN="$run_name" CKPT="$ckpt_name" TAG="${tag}_sweep11" VELS="$VELS" STEPS=1500 \
        bash /data/setup/10_eval_gait.sh > "/data/logs/eval_${tag}_sweep11.log" 2>&1

    cd "$LAB" || return 1

    # 2) 28-pt command coverage
    rm -f "/data/eval_out/coverage_${stem}.npz"
    "$PYTHON" /data/setup/eval_coverage.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out --steps 300 \
        > "/data/logs/eval_${tag}_cov.log" 2>&1
    [ -f "/data/eval_out/coverage_${stem}.npz" ] && mv -f "/data/eval_out/coverage_${stem}.npz" "/data/eval_out/coverage_${tag}.npz"

    # 3) 16-pt switch coverage
    rm -f "/data/eval_out/coverage_switch_${stem}.npz"
    "$PYTHON" /data/setup/eval_coverage_switch.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out \
        > "/data/logs/eval_${tag}_switch.log" 2>&1
    [ -f "/data/eval_out/coverage_switch_${stem}.npz" ] && mv -f "/data/eval_out/coverage_switch_${stem}.npz" "/data/eval_out/coverage_switch_${tag}.npz"

    # 4) 360-degree planar steering & closed trajectories
    rm -f "/data/eval_out/traj360_${stem}.npz"
    "$PYTHON" /data/setup/eval_360_trajectories.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out --steps 1800 \
        > "/data/logs/eval_${tag}_traj360.log" 2>&1
    [ -f "/data/eval_out/traj360_${stem}.npz" ] && mv -f "/data/eval_out/traj360_${stem}.npz" "/data/eval_out/traj360_${tag}.npz"

    # 5) Continuous velocity ramp + lateral push disturbance robustness
    rm -f "/data/eval_out/stress_${stem}.npz"
    "$PYTHON" /data/setup/eval_stress.py --task "$TASK" --headless \
        --checkpoint "$ckpt_full" --out /data/eval_out --steps 1200 \
        > "/data/logs/eval_${tag}_stress.log" 2>&1
    [ -f "/data/eval_out/stress_${stem}.npz" ] && mv -f "/data/eval_out/stress_${stem}.npz" "/data/eval_out/stress_${tag}.npz"

    ls -lh /data/eval_out/*${tag}* 2>/dev/null
}

train_until_ckpt() {
    local train_log="$1"
    local run_file="$2"
    local target_ckpt="$3"   # e.g., model_2999.pt or model_1800.pt
    shift 3
    # Remaining "$@" are args passed to scripts/rsl_rl/train.py

    kill_train
    sleep 2
    : > "$train_log"
    touch /tmp/train54_mark

    cd "$LAB" || return 1
    nohup "$PYTHON" scripts/rsl_rl/train.py "$@" >> "$train_log" 2>&1 &
    local tpid=$!
    disown $tpid 2>/dev/null
    log "Started train pid=$tpid (waiting for $target_ckpt)"

    local newrun=""
    for _ in $(seq 1 90); do
        sleep 4
        newrun=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/train54_mark 2>/dev/null | grep -v "_FAKE_" | head -1)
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
# STAGE 1: Sym-VCAMP-3000 (s42) 360-Fig8 Video + Clean 11-Spd + Traj360 + Stress
# =============================================================================
log "========== STAGE 1: Sym-VCAMP-3000 360-Fig8 Video & Traj/Stress Evals =========="
record_fig8_video "2026-12-16_13-12-55" "model_2999.pt" "symcamp_3000_turn360_fig8.mp4" "symcamp"

set_mode_env "symcamp"
RUN="2026-12-16_13-12-55" CKPT="model_2999.pt" TAG="symcamp_3000_clean11" VELS="$VELS" STEPS=1500 \
    bash /data/setup/10_eval_gait.sh > /data/logs/eval_symcamp_3000_clean11.log 2>&1
cd "$LAB" || exit 1
rm -f /data/eval_out/traj360_model_2999.npz /data/eval_out/stress_model_2999.npz
"$PYTHON" /data/setup/eval_360_trajectories.py --task "$TASK" --headless \
    --checkpoint "$RUNROOT/2026-12-16_13-12-55/model_2999.pt" --out /data/eval_out --steps 1800 \
    > /data/logs/eval_symcamp_3000_traj360.log 2>&1
[ -f /data/eval_out/traj360_model_2999.npz ] && mv -f /data/eval_out/traj360_model_2999.npz /data/eval_out/traj360_symcamp_3000.npz
"$PYTHON" /data/setup/eval_stress.py --task "$TASK" --headless \
    --checkpoint "$RUNROOT/2026-12-16_13-12-55/model_2999.pt" --out /data/eval_out --steps 1200 \
    > /data/logs/eval_symcamp_3000_stress.log 2>&1
[ -f /data/eval_out/stress_model_2999.npz ] && mv -f /data/eval_out/stress_model_2999.npz /data/eval_out/stress_symcamp_3000.npz
echo "STAGE1_DONE" > /data/progress/p54_stage1_done.txt
log "========== STAGE 1 COMPLETE =========="

# =============================================================================
# STAGE 2A: Resume Cond-82D (1800 -> 3000, SEED=42) + 5 Evals + 360-Fig8 Video
# =============================================================================
log "========== STAGE 2A: Resume Cond-82D (1800 -> 3000, SEED=42) =========="
set_mode_env "cond82d"
train_until_ckpt "/data/logs/train_cond82d_3000_s42.log" "/data/progress/cond82d_3000_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 42 \
    --resume --load_run "2026-12-16_11-44-37"
COND3K_RUN=$(cat /data/progress/cond82d_3000_run.txt)
if [ -n "$COND3K_RUN" ] && [ -f "$COND3K_RUN/model_2999.pt" ]; then
    run_five_evals "$(basename "$COND3K_RUN")" "model_2999.pt" "cond82d_3000" "cond82d"
    record_fig8_video "$(basename "$COND3K_RUN")" "model_2999.pt" "cond82d_3000_turn360_fig8.mp4" "cond82d"
    echo "STAGE2A_DONE:$COND3K_RUN" > /data/progress/p54_stage2a_done.txt
fi

# =============================================================================
# STAGE 2B: Resume Sym-82D (restored_b_omni_1800 -> 3000, SEED=42) + 5 Evals
# =============================================================================
log "========== STAGE 2B: Resume Sym-82D (1800 -> 3000, SEED=42) =========="
set_mode_env "sym82d"
train_until_ckpt "/data/logs/train_sym82d_3000_s42.log" "/data/progress/sym82d_3000_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1200 --seed 42 \
    --resume --load_run "restored_b_omni_1800"
SYM82D3K_RUN=$(cat /data/progress/sym82d_3000_run.txt)
if [ -n "$SYM82D3K_RUN" ] && [ -f "$SYM82D3K_RUN/model_2999.pt" ]; then
    run_five_evals "$(basename "$SYM82D3K_RUN")" "model_2999.pt" "sym82d_3000" "sym82d"
    record_fig8_video "$(basename "$SYM82D3K_RUN")" "model_2999.pt" "sym82d_3000_turn360_fig8.mp4" "sym82d"
    echo "STAGE2B_DONE:$SYM82D3K_RUN" > /data/progress/p54_stage2b_done.txt
fi

# =============================================================================
# STAGE 3: Multi-Seed Sym-VCAMP SEED=43 (0 -> 3000 iter) + Evals @1800 & @3000
# =============================================================================
log "========== STAGE 3: Train Sym-VCAMP SEED=43 (0 -> 3000 iter) =========="
set_mode_env "symcamp"
train_until_ckpt "/data/logs/train_symcamp_3000_s43.log" "/data/progress/symcamp_s43_run.txt" "model_2999.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 3000 --seed 43
S43_RUN=$(cat /data/progress/symcamp_s43_run.txt)
if [ -n "$S43_RUN" ]; then
    [ -f "$S43_RUN/model_1800.pt" ] && run_five_evals "$(basename "$S43_RUN")" "model_1800.pt" "symcamp_s43_1800" "symcamp"
    [ -f "$S43_RUN/model_2999.pt" ] && run_five_evals "$(basename "$S43_RUN")" "model_2999.pt" "symcamp_s43_3000" "symcamp"
    echo "STAGE3_DONE:$S43_RUN" > /data/progress/p54_stage3_done.txt
fi

# =============================================================================
# STAGE 4: Bonus 3rd Seed Sym-VCAMP SEED=44 (0 -> 1801 iter, or 3000 if time)
# =============================================================================
log "========== STAGE 4: Train Sym-VCAMP SEED=44 (0 -> 1801 iter) =========="
set_mode_env "symcamp"
train_until_ckpt "/data/logs/train_symcamp_1800_s44.log" "/data/progress/symcamp_s44_run.txt" "model_1800.pt" \
    --task "$TASK" --headless --num_envs 4096 --max_iterations 1801 --seed 44
S44_RUN=$(cat /data/progress/symcamp_s44_run.txt)
if [ -n "$S44_RUN" ] && [ -f "$S44_RUN/model_1800.pt" ]; then
    run_five_evals "$(basename "$S44_RUN")" "model_1800.pt" "symcamp_s44_1800" "symcamp"
    echo "STAGE4_DONE:$S44_RUN" > /data/progress/p54_stage4_done.txt
fi

log "========== ALL PIPELINE 54 TASKS COMPLETE =========="
