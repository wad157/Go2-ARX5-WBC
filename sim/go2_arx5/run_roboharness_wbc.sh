#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
sm_dir="${GO2_SUPERMIMIC_DIR:-$repo_dir}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export EGL_PLATFORM="${EGL_PLATFORM:-surfaceless}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
# The preload is needed by the training venv for torch/mujoco imports, but it
# breaks `python3 -m venv` / ensurepip in the setup and probe paths.
needs_preload=1
for arg in "$@"; do
  case "$arg" in
    --setup-v1|--probe) needs_preload=0 ;;
  esac
done
expat=/opt/anaconda3/pkgs/libexpat-2.7.3-h7354ed3_4/lib/libexpat.so.1
if [[ "$needs_preload" -eq 1 && -f "$expat" ]]; then
  export LD_PRELOAD="$expat${LD_PRELOAD:+:$LD_PRELOAD}"
fi
cd "$repo_dir"
exec "$sm_dir/.venv/bin/python" -m sim.go2_arx5.roboharness_wbc.agent "$@"
