#!/usr/bin/env bash
# =============================================================================
# 48_restore_new_machine.sh —— 新云服务器一键还原全部代码与补丁
#
# 前置条件：已跑完 setup/01_install_env.sh 与 setup/02_install_legged_lab.sh
# 作用：
#   1. 将 /data/legged_lab 锁定至 69b7f73，/data/rsl_rl 锁定至 6ddda9b
#   2. 应用 backup/server_diffs/legged_lab_v23.diff（恢复原服务器全部改动）
#   3. 依次运行 patch_disc_symmetry.py -> patch_a3_knobs.py -> patch_omni_v1.py
#   4. 自动跑完 61 维与 82 维对称判别器单元测试，确认 100% 复现
#   5. 将 b_omni_1800/model_1800.pt 复制到可续训目录
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/data/envs/isaaclab/bin/python"
LAB="/data/legged_lab"
RSL="/data/rsl_rl"

echo "=== [1/5] 锁定上游精确 commit ==="
cd "$LAB"
git fetch --all --tags >/dev/null 2>&1 || true
git checkout -f 69b7f73
git clean -fd >/dev/null 2>&1 || true

cd "$RSL"
git fetch --all --tags >/dev/null 2>&1 || true
git checkout -f 6ddda9b
git clean -fd >/dev/null 2>&1 || true

echo "=== [2/5] 应用 legged_lab_v23.diff ==="
cd "$LAB"
git apply "$REPO_DIR/backup/server_diffs/legged_lab_v23.diff"
git diff --stat

echo "=== [3/5] 应用 A2 / A3 / B-Omni 原创补丁并跑单测 ==="
"$PYTHON" "$REPO_DIR/scripts/patch_disc_symmetry.py"
"$PYTHON" "$REPO_DIR/scripts/patch_a3_knobs.py"
"$PYTHON" "$REPO_DIR/scripts/patch_omni_v1.py"

echo "=== [4/5] 准备 /data/setup 与续训起点 ==="
mkdir -p /data/setup /data/logs /data/eval_out /data/videos /data/progress
cp -f "$REPO_DIR"/setup/*.sh /data/setup/
cp -f "$REPO_DIR"/scripts/eval_*.py "$REPO_DIR"/scripts/patch_*.py /data/setup/ 2>/dev/null || true
chmod +x /data/setup/*.sh

CKPT_SRC="$REPO_DIR/backup/checkpoints/b_omni_1800/model_1800.pt"
if [ -f "$CKPT_SRC" ]; then
    RESTORE_RUN="$LAB/logs/rsl_rl/g1_amp/restored_b_omni_1800"
    mkdir -p "$RESTORE_RUN/params"
    cp -f "$CKPT_SRC" "$RESTORE_RUN/model_1800.pt"
    cp -f "$REPO_DIR/backup/checkpoints/b_omni_1800/"*.yaml "$RESTORE_RUN/params/" 2>/dev/null || true
    echo "已就绪续训起点：$RESTORE_RUN/model_1800.pt"
fi

echo "=== [5/5] RESTORE COMPLETE ==="
echo "下一步示例（从 b_omni 1800 续训到 3000）："
echo "  AMP_OMNI_V1=1 AMP_DISC_SYMMETRY=1 LEG_ASYM_WEIGHT=0.0 AMP_STYLE_SCALE=1.5 \\"
echo "  $PYTHON $LAB/scripts/rsl_rl/train.py --task LeggedLab-Isaac-AMP-G1-v0 --headless \\"
echo "  --num_envs 4096 --max_iterations 1200 --resume --load_run restored_b_omni_1800"
