#!/usr/bin/env bash
# =============================================================================
# 43_train_a2_disc_sym.sh —— A2 严格单变量对照：v2.3 + Symmetry-Aware AMP Discriminator
#
# 唯一变量：AMP_DISC_SYMMETRY=1（判别器训练 2x 镜像增强 + 风格奖励严格镜像平均）
# 其余全部与 v2.3 对齐：seed=42, num_envs=4096, max_iter=3000, WARMUP=12000,
# leg_work_asymmetry=-1.0, ang_vel_xy_l2=-0.05, task_style_lerp=0.5
# =============================================================================
set -u

CONDA_PREFIX=/data/envs/isaaclab
PYTHON=/data/envs/isaaclab/bin/python
export PYTHON CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_CACHE_DIR=/data/pip_cache
export PATH="$CONDA_PREFIX/bin:$PATH"
export AMP_DISC_SYMMETRY=1

LAB=/data/legged_lab
cd "$LAB" || exit 1

TASK="${TASK:-LeggedLab-Isaac-AMP-G1-v0}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-3000}"
SEED="${SEED:-42}"
WARMUP="${WARMUP:-12000}"
STALL_SEC="${STALL_SEC:-360}"
MAX_RESTART="${MAX_RESTART:-4}"

TRAIN_LOG="${TRAIN_LOG:-/data/logs/train_a2_disc_sym.log}"
WD_LOG="${WD_LOG:-/data/logs/wd_a2_disc_sym.log}"
RUNROOT=$LAB/logs/rsl_rl/g1_amp

ENV_CFG="$LAB/source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/g1_amp_env_cfg.py"
AGENT_CFG="$LAB/source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/agents/rsl_rl_ppo_cfg.py"
REWARDS="$LAB/source/legged_lab/legged_lab/tasks/locomotion/amp/mdp/rewards.py"

fail() { echo "!! $1"; exit 1; }

# ---- 前置检查 ----
if ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep >/dev/null; then
    ps aux | grep -E "rsl_rl/[t]rain\.py" | grep -v grep
    fail "已有训练进程，先清场"
fi
[ -f "$ENV_CFG" ] || fail "cfg 不存在"
grep -q "PATCHED-SYM-V23-WARMUP" "$REWARDS" || fail "warmup 补丁不在位"
"$PYTHON" -c "import rsl_rl.modules.amp as a; assert hasattr(a, 'mirror_g1_disc_obs'), a.__file__; print('rsl_rl ok:', a.__file__)" || fail "rsl_rl 补丁未生效"
nvidia-smi -L >/dev/null 2>&1 || fail "GPU 不可见"

mkdir -p /data/logs /data/progress
: > "$TRAIN_LOG"

echo "=================================================================="
echo " A2 Symmetry-Aware AMP Discriminator (Strict Single-Variable vs v2.3)"
echo " AMP_DISC_SYMMETRY=$AMP_DISC_SYMMETRY  WARMUP=$WARMUP  MAX_ITER=$MAX_ITER  ENVS=$NUM_ENVS  SEED=$SEED"
echo " TRAIN_LOG=$TRAIN_LOG"
echo "=================================================================="

last_iter() {
    grep -o "Learning iteration [0-9]*" "$TRAIN_LOG" 2>/dev/null | tail -1 | grep -o "[0-9]*$"
}

wait_run_dir() {
    local mark="$1" d=""
    for _ in $(seq 1 90); do
        sleep 5
        d=$(find "$RUNROOT" -maxdepth 1 -mindepth 1 -type d -newer "$mark" 2>/dev/null \
            | grep -v "_FAKE_" | head -1)
        [ -n "$d" ] && { echo "$d"; return 0; }
    done
    return 1
}

CURRENT_RUN=""
attempt=0

while [ "$attempt" -le "$MAX_RESTART" ]; do
    attempt=$((attempt + 1))
    touch /tmp/a2_disc_sym_mark

    if [ "$attempt" -eq 1 ]; then
        export LEG_ASYM_WARMUP_STEPS="$WARMUP"
        echo "[$(date '+%H:%M:%S')] === attempt $attempt: FRESH  WARMUP=$WARMUP  AMP_DISC_SYMMETRY=1 ==="
        nohup "$PYTHON" scripts/rsl_rl/train.py \
            --task "$TASK" --headless --num_envs "$NUM_ENVS" \
            --max_iterations "$MAX_ITER" --seed "$SEED" \
            >> "$TRAIN_LOG" 2>&1 &
    else
        [ -n "$CURRENT_RUN" ] || fail "没有可 resume 的 run 目录"
        li=$(last_iter)
        li=${li:-0}
        rem=$((MAX_ITER - li))
        if [ "$rem" -le 0 ]; then
            echo "[$(date '+%H:%M:%S')] 已达目标 $li/$MAX_ITER"
            break
        fi
        export LEG_ASYM_WARMUP_STEPS=0
        echo "[$(date '+%H:%M:%S')] === attempt $attempt: RESUME from $CURRENT_RUN (rem=$rem, WARMUP=0) ==="
        nohup "$PYTHON" scripts/rsl_rl/train.py \
            --task "$TASK" --headless --num_envs "$NUM_ENVS" \
            --max_iterations "$rem" \
            --resume --load_run "$(basename "$CURRENT_RUN")" \
            >> "$TRAIN_LOG" 2>&1 &
    fi
    TPID=$!
    disown $TPID 2>/dev/null
    echo "[$(date '+%H:%M:%S')] train pid=$TPID"

    NEWRUN=$(wait_run_dir /tmp/a2_disc_sym_mark) || {
        echo "!! 未等到 run 目录，训练可能启动失败"
        tail -30 "$TRAIN_LOG"
        break
    }
    CURRENT_RUN="$NEWRUN"
    echo "[$(date '+%H:%M:%S')] run 目录 = $CURRENT_RUN"
    echo "$CURRENT_RUN" > /data/logs/a2_current_run.txt

    last_n=$(grep -c "Learning iteration" "$TRAIN_LOG" 2>/dev/null || echo 0)
    stall=0
    while kill -0 $TPID 2>/dev/null; do
        sleep 30
        n=$(grep -c "Learning iteration" "$TRAIN_LOG" 2>/dev/null || echo 0)
        if [ "$n" = "$last_n" ]; then
            stall=$((stall + 30))
        else
            stall=0
            last_n=$n
        fi
        if [ "$stall" -ge "$STALL_SEC" ]; then
            echo "[$(date '+%H:%M:%S')] !! 卡死 ${stall}s 无新 iter -> kill -9"
            for p in $TPID $(ps aux | grep "rsl_rl/[t]rain\.py" | grep -v grep | awk '{print $2}'); do
                kill -9 "$p" 2>/dev/null
            done
            sleep 5
            break
        fi
        li=$(last_iter)
        if [ -n "$li" ] && [ "$li" -ge "$((MAX_ITER - 1))" ]; then
            sleep 5
            if ! kill -0 $TPID 2>/dev/null; then break; fi
        fi
    done

    li=$(last_iter)
    echo "[$(date '+%H:%M:%S')] attempt $attempt 结束，最后 iter=${li:-?}/$MAX_ITER"
    if [ -n "$li" ] && [ "$li" -ge "$((MAX_ITER - 1))" ]; then
        echo "[$(date '+%H:%M:%S')] 已达目标 $MAX_ITER，退出守护"
        break
    fi
    sleep 5
done

echo "=== A2 DISC SYM DONE $(date '+%m-%d %H:%M:%S')  last_iter=$(last_iter)  run=$CURRENT_RUN ==="
