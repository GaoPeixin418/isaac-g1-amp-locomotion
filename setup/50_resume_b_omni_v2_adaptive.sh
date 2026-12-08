#!/usr/bin/env bash
# =============================================================================
# 50_resume_b_omni_v2_adaptive.sh —— B-Omni V2：自适应 lambda(c) 续训 1800 -> 3000
#
# 配置：
#   AMP_OMNI_V1=1         : 82 维判别器 (base_lin_vel + key_body_pos_b) + OmniVelocityCommand + 2.5x 侧移/后退
#   AMP_DISC_SYMMETRY=1   : 判别器 2x 左右镜像增强 + 风格奖励严格对称
#   AMP_ADAPTIVE_LERP=1   : 分布感知自适应 lambda(c)（数据覆盖 0.5，OOD vx=0 提至 0.85）
#   LEG_ASYM_WEIGHT=0.0   : 零手写对称惩罚
#   AMP_STYLE_SCALE=1.5   : 校准风格权重
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"

export AMP_OMNI_V1=1
export AMP_DISC_SYMMETRY=1
export AMP_ADAPTIVE_LERP=1
export AMP_OOD_LERP=0.85
export LEG_ASYM_WEIGHT=0.0
export AMP_STYLE_SCALE=1.5
export LEG_ASYM_WARMUP_STEPS=0

LAB=/data/legged_lab
cd "$LAB" || exit 1

TASK="${TASK:-LeggedLab-Isaac-AMP-G1-v0}"
NUM_ENVS="${NUM_ENVS:-4096}"
SRC_RUN="${SRC_RUN:-restored_b_omni_1800}"
MAX_ITER="${MAX_ITER:-1200}"      # 1800 + 1200 = 3000
TARGET_TOTAL=3000
SEED="${SEED:-42}"
STALL_SEC="${STALL_SEC:-360}"
MAX_RESTART="${MAX_RESTART:-3}"

TRAIN_LOG="/data/logs/train_b_omni_v2.log"
RUN_DIR_FILE="/data/progress/b_omni_v2_run_dir.txt"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

fail() { echo "!! $1"; exit 1; }

if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    fail "已有训练进程，先清场"
fi
[ -f "$RUNROOT/$SRC_RUN/model_1800.pt" ] || fail "缺起点 $RUNROOT/$SRC_RUN/model_1800.pt"
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " B-Omni V2: Adaptive lambda(c) (in=0.5, ood_vx0=$AMP_OOD_LERP)"
echo " Resume $SRC_RUN/model_1800.pt -> 3000 (inc=$MAX_ITER)"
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
    touch /tmp/b_omni_v2_mark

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
        NEWRUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/b_omni_v2_mark 2>/dev/null \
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

echo "=== B-OMNI V2 DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$(cat "$RUN_DIR_FILE" 2>/dev/null) ==="
