#!/usr/bin/env bash
# =============================================================================
# 46_resume_a3_to3000.sh —— 续训 A3：model_1800.pt -> 3000 iter（增量 1200）
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"

export AMP_DISC_SYMMETRY=1
export LEG_ASYM_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

LAB=/data/legged_lab
cd "$LAB" || exit 1

TASK="${TASK:-LeggedLab-Isaac-AMP-G1-v0}"
NUM_ENVS="${NUM_ENVS:-4096}"
SRC_RUN="${SRC_RUN:-2026-12-04_10-23-16}"
START_ITER=1800
TARGET_TOTAL="${TARGET_TOTAL:-3000}"
MAX_ITER=$((TARGET_TOTAL - START_ITER))   # = 1200
SEED="${SEED:-42}"
STALL_SEC="${STALL_SEC:-360}"
MAX_RESTART="${MAX_RESTART:-3}"

TRAIN_LOG="${TRAIN_LOG:-/data/logs/train_a3_resume.log}"
RUN_DIR_FILE="/data/progress/a3_resume_run_dir.txt"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

fail() { echo "!! $1"; exit 1; }

if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    fail "已有训练进程，先清场"
fi
[ -f "$RUNROOT/$SRC_RUN/model_1800.pt" ] || fail "缺起点 model_1800.pt"
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " A3 Resume: $SRC_RUN/model_1800.pt -> $TARGET_TOTAL (inc=$MAX_ITER)"
echo " AMP_DISC_SYMMETRY=$AMP_DISC_SYMMETRY  LEG_ASYM_WEIGHT=$LEG_ASYM_WEIGHT  AMP_STYLE_SCALE=$AMP_STYLE_SCALE"
echo "=================================================================="

last_iter() {
    grep -o "Learning iteration [0-9]*" "$TRAIN_LOG" 2>/dev/null | tail -1 | grep -o "[0-9]*$"
}
kill_train() {
    pgrep -f "rsl_rl/[t]rain.py" | xargs -r kill -9 2>/dev/null
}

attempt=0
while [ "$attempt" -le "$MAX_RESTART" ]; do
    attempt=$((attempt + 1))
    touch /tmp/a3res_mark

    echo "[$(date '+%H:%M:%S')] === attempt $attempt: RESUME $SRC_RUN (inc=$MAX_ITER) ==="
    nohup "$PYTHON" scripts/rsl_rl/train.py \
        --task "$TASK" --headless --num_envs "$NUM_ENVS" \
        --max_iterations "$MAX_ITER" --seed "$SEED" \
        --resume --load_run "$SRC_RUN" \
        >> "$TRAIN_LOG" 2>&1 &
    TPID=$!
    disown $TPID 2>/dev/null
    echo "[$(date '+%H:%M:%S')] train pid=$TPID"

    NEWRUN=""
    for _ in $(seq 1 90); do
        sleep 5
        NEWRUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/a3res_mark 2>/dev/null \
            | grep -v "_FAKE_" | head -1)
        [ -n "$NEWRUN" ] && break
    done
    [ -n "$NEWRUN" ] || { echo "!! 未等到新 run 目录"; tail -25 "$TRAIN_LOG"; break; }
    echo "$NEWRUN" > "$RUN_DIR_FILE"
    echo "[$(date '+%H:%M:%S')] 新 run 目录 = $NEWRUN"

    last_n=$(grep -c "Learning iteration" "$TRAIN_LOG" 2>/dev/null || echo 0)
    stall=0
    while kill -0 $TPID 2>/dev/null; do
        sleep 20
        n=$(grep -c "Learning iteration" "$TRAIN_LOG" 2>/dev/null || echo 0)
        if [ "$n" = "$last_n" ]; then
            stall=$((stall + 20))
        else
            stall=0
            last_n=$n
        fi
        if [ "$stall" -ge "$STALL_SEC" ]; then
            echo "[$(date '+%H:%M:%S')] !! 卡死 ${stall}s 无新 iter -> kill -9"
            kill_train
            sleep 5
            break
        fi
        li=$(last_iter)
        if [ -n "$li" ] && [ "$li" -ge "$((TARGET_TOTAL - 1))" ]; then
            sleep 5
            break
        fi
    done

    li=$(last_iter)
    echo "[$(date '+%H:%M:%S')] attempt $attempt 结束，最后 iter=${li:-?}/$TARGET_TOTAL"
    if [ -n "$li" ] && [ "$li" -ge "$((TARGET_TOTAL - 1))" ]; then
        kill_train
        echo "[$(date '+%H:%M:%S')] 已达目标 $TARGET_TOTAL，退出守护"
        break
    fi
    sleep 5
done

echo "=== A3 RESUME DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$(cat "$RUN_DIR_FILE" 2>/dev/null) ==="
