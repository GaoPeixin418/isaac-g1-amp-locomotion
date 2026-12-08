#!/usr/bin/env bash
# =============================================================================
# 49_full_rebuild_new_machine.sh —— 全自动零坑重建（合并 01+04+05+02+48 全部经验）
# =============================================================================
set -uo pipefail

CONDA=/miniconda3/bin/conda
ENV_PREFIX=/data/envs/isaaclab
WORK=/data
PY=$ENV_PREFIX/bin/python
PIP=$ENV_PREFIX/bin/pip
ISAACLAB_DIR=$WORK/IsaacLab
REPO_DIR=$WORK/isaac-g1-amp-locomotion

export CONDA_PREFIX=$ENV_PREFIX
export ISAACLAB_PATH=$ISAACLAB_DIR
export PATH=$ENV_PREFIX/bin:$PATH
export PIP_CACHE_DIR=$WORK/pip_cache
export HF_HOME=$WORK/hf_cache
export OMNI_KIT_ACCEPT_EULA=YES

mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$WORK/logs" "$WORK/setup" "$WORK/eval_out" "$WORK/videos" "$WORK/progress" /root/.config/pip

cat > /root/.config/pip/pip.conf <<'EOF'
[global]
index-url = https://mirrors.cloud.tencent.com/pypi/simple/
EOF

cat > /data/constraints.txt <<'EOF'
torch==2.7.0+cu128
torchvision==0.22.0+cu128
EOF

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
die() { log "!! $*"; exit 1; }

log "=== [1/7] Clone project repo & install git-lfs ==="
git lfs version >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git-lfs >/dev/null 2>&1) || log "git-lfs apt skipped"
if [ ! -d "$REPO_DIR" ]; then
    git clone --depth 1 https://github.com/GaoPeixin418/isaac-g1-amp-locomotion.git "$REPO_DIR" || die "clone project repo failed"
fi

log "=== [2/7] Conda py3.11 env in /data/envs/isaaclab ==="
"$CONDA" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
"$CONDA" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true
if [ ! -x "$PY" ]; then
    "$CONDA" create -y -q -p "$ENV_PREFIX" python=3.11 \
        || "$CONDA" create -y -q -p "$ENV_PREFIX" --override-channels -c conda-forge python=3.11 \
        || die "conda create failed"
fi
"$PY" -V || die "python missing"

log "=== [3/7] Torch 2.7.0+cu128 & setuptools/flatdict fix ==="
"$PIP" install -q -U pip
"$PIP" install "setuptools==80.9.0" || die "setuptools failed"
"$PIP" install "torch==2.7.0" "torchvision==0.22.0" \
    --index-url https://download.pytorch.org/whl/cu128 || die "torch failed"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())" || die "torch import failed"

export PIP_CONSTRAINT=/data/constraints.txt
"$PIP" install flatdict==4.0.1 --no-build-isolation || die "flatdict failed"

log "=== [4/7] Isaac Sim 5.1.0 (~20GB, slowest step) ==="
"$PIP" install "isaacsim[all,extscache]==5.1.0" \
    --extra-index-url https://pypi.nvidia.com || die "isaacsim failed"
yes Yes | timeout 300 "$PY" -c "import isaacsim; print('isaacsim OK')" || die "isaacsim import failed"

log "=== [5/7] IsaacLab v2.3.2 ==="
if [ ! -d "$ISAACLAB_DIR" ]; then
    git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR" || die "clone IsaacLab failed"
fi
cd "$ISAACLAB_DIR"
yes Yes | ./isaaclab.sh --install rsl_rl || log "isaaclab.sh returned non-zero, verifying packages..."
"$PIP" install -e source/isaaclab || die "isaaclab main pkg failed"
yes Yes | timeout 300 "$PY" -c "import isaaclab; print('isaaclab OK')" || die "isaaclab import failed"

log "=== [6/7] rsl_rl (feature/amp) + legged_lab + git lfs pull ==="
if [ ! -d "$WORK/rsl_rl" ]; then
    git clone -b feature/amp https://github.com/zitongbai/rsl_rl.git "$WORK/rsl_rl" || die "rsl_rl clone failed"
fi
cd "$WORK/rsl_rl"
git checkout -f 6ddda9b || true
"$PIP" install -e . || die "rsl_rl install failed"

if [ ! -d "$WORK/legged_lab" ]; then
    git clone https://github.com/zitongbai/legged_lab "$WORK/legged_lab" || die "legged_lab clone failed"
fi
cd "$WORK/legged_lab"
git checkout -f 69b7f73 || true
git lfs install
git lfs pull || log "git lfs pull partial warning"
"$PIP" install -e source/legged_lab || die "legged_lab install failed"

log "=== [7/7] Run 48_restore_new_machine.sh (apply v23 diff + A2/A3/B-Omni patches + unit tests) ==="
chmod +x "$REPO_DIR/setup/48_restore_new_machine.sh"
bash "$REPO_DIR/setup/48_restore_new_machine.sh" || die "48 restore failed"

log "=== FULL REBUILD & RESTORE ALL DONE! ==="
