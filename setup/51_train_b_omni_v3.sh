#!/usr/bin/env bash
# =============================================================================
# 51_train_b_omni_v3.sh —— B-Omni V3：拟人全向治本版（从零训 2000 iter，彻底洗掉双脚跳习惯）
#
# 四项治本改动：
#   1. NO_HOP_WEIGHT=-2.5 : 低中速（含全部倒走/侧移/原地转）禁止双脚同时离地
#   2. stand_still 修复    : 原地转 (|wz|>=0.1) 不再锁死髋/腰
#   3. 侧移对齐            : 速度 0.2~0.5 m/s + lambda=0.55（恢复 45% 拟人风格监督）
#   4. 参考加权            : Walk_Back=3.0 / run_backwards=0.5 / side_step=2.5
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"

export AMP_OMNI_V1=1
export AMP_OMNI_V3=1
export AMP_DISC_SYMMETRY=1
export AMP_ADAPTIVE_LERP=1
export AMP_SIDE_LERP=0.55
export AMP_OOD_LERP=0.85
export NO_HOP_WEIGHT=-2.5
export LEG_ASYM_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

LAB=/data/legged_lab
cd "$LAB" || exit 1

TASK="${TASK:-LeggedLab-Isaac-AMP-G1-v0}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-2000}"
SEED="${SEED:-42}"
STALL_SEC="${STALL_SEC:-360}"
MAX_RESTART="${MAX_RESTART:-3}"

TRAIN_LOG="/data/logs/train_b_omni_v3.log"
RUN_DIR_FILE="/data/progress/b_omni_v3_run_dir.txt"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

fail() { echo "!! $1"; exit 1; }

if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    fail "已有训练进程，先清场"
fi
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " B-Omni V3 (Human-like Omni: No-Hop + Yaw-Fix + Side-Style)"
echo " NO_HOP_WEIGHT=$NO_HOP_WEIGHT  SIDE_LERP=$AMP_SIDE_LERP  OOD_LERP=$AMP_OOD_LERP  STYLE_SCALE=$AMP_STYLE_SCALE"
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
    touch /tmp/b_omni_v3_mark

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
        NEWRUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/b_omni_v3_mark 2>/dev/null \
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

echo "=== B-OMNI V3 DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$CURRENT_RUN ==="
