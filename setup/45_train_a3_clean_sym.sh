#!/usr/bin/env bash
# =============================================================================
# 45_train_a3_clean_sym.sh —— A3 从零训：去手写对称惩罚 + 对称判别器 + style_scale 校准
#
# 目标：
#   1. LEG_ASYM_WEIGHT=0.0：消除「站立=0惩罚」零点陷阱，验证纯靠对称判别器从零起飞
#   2. AMP_DISC_SYMMETRY=1：从 iter 0 起就保持判别器零偏见，避免陷入 hipAI=67% 跛行极限环
#   3. AMP_STYLE_SCALE=1.5：补偿对称判别器风格分抬高，保持高速段速度跟踪精度
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"

export AMP_DISC_SYMMETRY=1
export LEG_ASYM_WEIGHT="${LEG_ASYM_WEIGHT:-0.0}"
export AMP_STYLE_SCALE="${AMP_STYLE_SCALE:-1.5}"
export LEG_ASYM_WARMUP_STEPS=0

LAB=/data/legged_lab
cd "$LAB" || exit 1

TASK="${TASK:-LeggedLab-Isaac-AMP-G1-v0}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-3000}"
SEED="${SEED:-42}"
STALL_SEC="${STALL_SEC:-360}"
MAX_RESTART="${MAX_RESTART:-4}"

TRAIN_LOG="${TRAIN_LOG:-/data/logs/train_a3_clean_sym.log}"
RUN_DIR_FILE="/data/progress/a3_clean_sym_run_dir.txt"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

fail() { echo "!! $1"; exit 1; }

if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    fail "已有训练进程，先清场"
fi
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " A3 Clean Symmetry-Aware AMP (Fresh 3000 iter)"
echo " AMP_DISC_SYMMETRY=$AMP_DISC_SYMMETRY  LEG_ASYM_WEIGHT=$LEG_ASYM_WEIGHT  AMP_STYLE_SCALE=$AMP_STYLE_SCALE"
echo " MAX_ITER=$MAX_ITER  ENVS=$NUM_ENVS  SEED=$SEED"
echo "=================================================================="

last_iter() {
    grep -o "Learning iteration [0-9]*" "$TRAIN_LOG" 2>/dev/null | tail -1 | grep -o "[0-9]*$"
}
kill_train() {
    pgrep -f "rsl_rl/[t]rain.py" | xargs -r kill -9 2>/dev/null
}

CURRENT_RUN=""
attempt=0
while [ "$attempt" -le "$MAX_RESTART" ]; do
    attempt=$((attempt + 1))
    touch /tmp/a3_clean_mark

    if [ "$attempt" -eq 1 ]; then
        echo "[$(date '+%H:%M:%S')] === attempt $attempt: FRESH ==="
        nohup "$PYTHON" scripts/rsl_rl/train.py \
            --task "$TASK" --headless --num_envs "$NUM_ENVS" \
            --max_iterations "$MAX_ITER" --seed "$SEED" \
            >> "$TRAIN_LOG" 2>&1 &
    else
        [ -n "$CURRENT_RUN" ] || fail "没有可 resume 的 run 目录"
        li=$(last_iter); li=${li:-0}
        rem=$((MAX_ITER - li))
        [ "$rem" -le 0 ] && break
        echo "[$(date '+%H:%M:%S')] === attempt $attempt: RESUME from $CURRENT_RUN (rem=$rem) ==="
        nohup "$PYTHON" scripts/rsl_rl/train.py \
            --task "$TASK" --headless --num_envs "$NUM_ENVS" \
            --max_iterations "$rem" \
            --resume --load_run "$(basename "$CURRENT_RUN")" \
            >> "$TRAIN_LOG" 2>&1 &
    fi
    TPID=$!
    disown $TPID 2>/dev/null
    echo "[$(date '+%H:%M:%S')] train pid=$TPID"

    NEWRUN=""
    for _ in $(seq 1 90); do
        sleep 5
        NEWRUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/a3_clean_mark 2>/dev/null \
            | grep -v "_FAKE_" | head -1)
        [ -n "$NEWRUN" ] && break
    done
    [ -n "$NEWRUN" ] || { echo "!! 未等到 run 目录"; tail -25 "$TRAIN_LOG"; break; }
    CURRENT_RUN="$NEWRUN"
    echo "$CURRENT_RUN" > "$RUN_DIR_FILE"
    echo "[$(date '+%H:%M:%S')] run 目录 = $CURRENT_RUN"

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
        if [ -n "$li" ] && [ "$li" -ge "$((MAX_ITER - 1))" ]; then
            sleep 5
            break
        fi
    done

    li=$(last_iter)
    echo "[$(date '+%H:%M:%S')] attempt $attempt 结束，最后 iter=${li:-?}/$MAX_ITER"
    if [ -n "$li" ] && [ "$li" -ge "$((MAX_ITER - 1))" ]; then
        kill_train
        echo "[$(date '+%H:%M:%S')] 已达目标 $MAX_ITER，退出守护"
        break
    fi
    sleep 5
done

echo "=== A3 CLEAN SYM DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$CURRENT_RUN ==="
