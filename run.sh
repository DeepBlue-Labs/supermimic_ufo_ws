#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$root/supermimic"
mode="${1:-help}"
if (( $# )); then shift; fi
case "$mode" in
  help|-h|--help)
    echo 'G1 出拳 · SuperMimic + UFO-Robust'
    echo '  ./run.sh setup                    安装锁定的训练依赖'
    echo '  ./run.sh preview                  核对动作和抗扰计划'
    echo '  ./run.sh smoke                    16 轮小网络自检'
    echo '  ./run.sh train                    从零训练，默认 128 个环境，20000 轮'
    echo '  ./run.sh preview --auto-pad --pad-kgf K    按目标力度估计手别、接触时间和靶位'
    echo '  ./run.sh train --auto-pad --pad-kgf K --init-dir 第一阶段权重目录   软靶训练'
    echo '  ./run.sh evaluate --auto-pad --checkpoint 策略路径      沿用训练目标检查拳路和逐拳峰值'
    echo '  ./run.sh export --latest          导出最近完成的出拳训练策略'
    echo '  ./run.sh export --checkpoint 文件路径'
    echo '  ./run.sh evaluate --checkpoint 文件路径'
    echo '  ./run.sh transfer-check --pad-kgf K   在固定部署场景复测示例策略'
    echo '  ./run.sh transfer-demo            CPU 微调自检，默认 3 轮，写入临时目录'
    echo '  ./run.sh transfer --pad-kgf K     固定场景部署微调，默认 80 轮'
    echo '  K 为正数，单位 kgf。自动靶示例可写 --pad-kgf 2.5。'
    echo '  ./run.sh train --help             显示参数'
    exit 0 ;;
  setup)
    if [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]]; then
      echo '锁文件适用于 Linux x86_64。' >&2
      exit 1
    fi
    # Allow slow wheel downloads on a fresh machine. Respect explicit overrides.
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-3}"
    uv_bin="$root/.tools/bin/uv"
    if [[ ! -x "$uv_bin" ]]; then
      if command -v uv >/dev/null; then
        uv_bin="$(command -v uv)"
      else
        echo '正在项目内安装 uv，不修改系统 Python。'
        python3 -m pip install --disable-pip-version-check --no-cache-dir --timeout 120 \
          --target "$root/.tools" --no-deps 'uv==0.13.17'
      fi
    fi
    export UV_PROJECT_ENVIRONMENT="$project/.venv"
    exec "$uv_bin" sync --project "$project" --locked --no-dev --python "${UV_PYTHON:-3.11}" "$@" ;;
  smoke|preview|train|evaluate|export|transfer|transfer-demo|transfer-check) ;;
  *) echo "未知模式 $mode，运行 ./run.sh --help 查看用法。" >&2; exit 2 ;;
esac
python_bin="${PYTHON_BIN:-$project/.venv/bin/python}"
# Deployment checks can also use an explicitly activated environment.
if [[ "$mode" == transfer* && -z "${PYTHON_BIN:-}" && ! -x "$python_bin" ]]; then
  python_bin="$(command -v python3 || true)"
fi
if [[ ! -x "$python_bin" ]]; then
  echo '未找到训练环境。请先执行 ./run.sh setup 或设置 PYTHON_BIN 指向现有解释器。' >&2
  exit 1
fi
export PYTHONPATH="$project/src:$root/mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export WANDB_MODE=disabled WANDB_SILENT=true
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" MJLAB_WARP_QUIET="${MJLAB_WARP_QUIET:-1}"
if [[ "$mode" == transfer* ]]; then
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  case "$mode" in
    transfer-check) set -- --check --device cpu "$@" ;;
    transfer-demo) set -- --output "${TMPDIR:-/tmp}" --device cpu --generations 3 --pairs 3 --check-every 1 --concise "$@" ;;
  esac
  exec "$python_bin" -m supermimic.scripts.train_transfer --output "$root/runs" "$@"
fi
exec "$python_bin" -m supermimic.scripts.train "$mode" --output "$root/runs" "$@"
