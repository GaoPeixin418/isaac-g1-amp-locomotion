#!/usr/bin/env bash
# =============================================================================
# 44_resume_a2_disc_sym.sh —— A2-resume 严格同起点因果对照
#
# 起点：2026-11-16_16-49-16/model_1599.pt（与 v2.3-2999 100% 相同）
# 增量：--max_iterations 1401 -> 目标总 3000 iter（产出 model_2999.pt）
# 唯一变量：AMP_DISC_SYMMETRY=1
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"
export AMP_DISC_SYMMETRY=1
export LEG_ASYM_WARMUP_STEPS=0

LAB=/data/legged_lab
cd "$LAB" || exit 1

TASK="${TASK:-LeggedLab-Isaac-AMP-G1-v0}"
NUM_ENVS="${NUM_ENVS:-4096}"
SRC_RUN="${SRC_RUN:-2026-11-16_16-49-16}"
SRC_CKPT="${SRC_CKPT:-model_1599.pt}"
START_ITER=1599
TARGET_TOTAL="${TARGET_TOTAL:-3000}"
MAX_ITER=$((TARGET_TOTAL - START_ITER))
SEED="${SEED:-42}"
STALL_SEC="${STALL_SEC:-300}"
MAX_RESTART="${MAX_RESTART:-3}"

TRAIN_LOG="${TRAIN_LOG:-/data/logs/train_a2_resume.log}"
RUN_DIR_FILE="/data/progress/a2_resume_run_dir.txt"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

fail() { echo "!! $1"; exit 1; }

if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    fail "已有训练进程，先清场"
fi
[ -f "$RUNROOT/$SRC_RUN/$SRC_CKPT" ] || fail "缺起点 $RUNROOT/$SRC_RUN/$SRC_CKPT"
"$PYTHON" -c "import rsl_rl.modules.amp as a; assert hasattr(a, 'mirror_g1_disc_obs'), a.__file__" || fail "rsl_rl 补丁未生效"
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " A2-resume 同起点因果对照  $SRC_RUN/$SRC_CKPT (1599 -> 3000)"
echo " AMP_DISC_SYMMETRY=$AMP_DISC_SYMMETRY  WARMUP=0  MAX_ITER=$MAX_ITER  SEED=$SEED"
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
    touch /tmp/a2res_mark

    export LEG_ASYM_WARMUP_STEPS=0
    export AMP_DISC_SYMMETRY=1
    echo "[$(date '+%H:%M:%S')] === attempt $attempt: RESUME $SRC_RUN/$SRC_CKPT (AMP_DISC_SYMMETRY=1) ==="
    nohup "$PYTHON" scripts/rsl_rl/train.py \
        --task "$TASK" --headless --num_envs "$NUM_ENVS" \
        --max_iterations "$MAX_ITER" --seed "$SEED" \
        --resume --load_run "$SRC_RUN" \
        >> "$TRAIN_LOG" 2>&1 &
    TPID=$!
    disown $TPID 2>/dev/null
    echo "[$(date '+%H:%M:%S')] train pid=$TPID"

    NEWRUN=""
    for _ in $(seq 1 60); do
        sleep 5
        NEWRUN=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer /tmp/a2res_mark 2>/dev/null \
            | grep -v "_FAKE_" | head -1)
        [ -n "$NEWRUN" ] && break
    done
    [ -n "$NEWRUN" ] || { echo "!! 5min 内没等到新 run 目录"; tail -25 "$TRAIN_LOG"; break; }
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

echo "=== A2-RESUME DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$(cat "$RUN_DIR_FILE" 2>/dev/null) ==="
