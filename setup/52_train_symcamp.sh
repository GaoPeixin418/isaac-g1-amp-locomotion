#!/usr/bin/env bash
# =============================================================================
# 52_train_symcamp.sh —— Sym-CAMP 主方法首轮训练（seed=42, 2000 iter）
#
# 纯净配置（零手写对称/反跳跃/自适应权重补丁）：
#   AMP_SYMCAMP=1         : 82D 条件判别器 D(x, c)（策略侧 c=cmd，参考侧 c=ref_vel）
#   AMP_DISC_SYMMETRY=1   : 联合群等变镜像增强 g.(x, c) + 严格镜像平均风格奖励
#   AMP_OMNI_V3=1         : 仅用于保持 OmniVelocityCommand 纯侧移 0.2~0.5 m/s
#   AMP_OMNI_V1=0         : 关闭旧 B-Omni 观测覆盖（避免覆盖 Sym-CAMP 观测）
#   AMP_ADAPTIVE_LERP=0   : 关闭人工自适应阈值，全程标准 lambda=0.5
#   LEG_ASYM_WEIGHT=0.0   : 零手写对称惩罚
#   NO_HOP_WEIGHT=0.0     : 零手写反跳跃惩罚
#   AMP_STYLE_SCALE=1.5   : 校准风格尺度
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"

export AMP_SYMCAMP=1
export AMP_DISC_SYMMETRY=1
export AMP_OMNI_V1=0
export AMP_OMNI_V3=1
export AMP_ADAPTIVE_LERP=0
export LEG_ASYM_WEIGHT=0.0
export NO_HOP_WEIGHT=0.0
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

TRAIN_LOG="/data/logs/train_symcamp_s${SEED}.log"
RUN_DIR_FILE="/data/progress/symcamp_s${SEED}_run_dir.txt"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

fail() { echo "!! $1"; exit 1; }

if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    fail "已有训练进程，先清场"
fi
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " Sym-CAMP (Joint-Equivariant Command-Conditioned AMP)  SEED=$SEED"
echo " AMP_SYMCAMP=$AMP_SYMCAMP  AMP_DISC_SYMMETRY=$AMP_DISC_SYMMETRY  STYLE_SCALE=$AMP_STYLE_SCALE"
echo " NO handcrafted sym/hop/adaptive-lerp patches!  MAX_ITER=$MAX_ITER"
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
    touch /tmp/symcamp_mark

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
        NEWRUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/symcamp_mark 2>/dev/null \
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

echo "=== SYM-CAMP DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$CURRENT_RUN ==="
