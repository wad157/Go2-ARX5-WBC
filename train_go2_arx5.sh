#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$repo_dir"

# The locked Python environment on this machine needs this libexpat.
compat_expat=/opt/anaconda3/pkgs/libexpat-2.7.3-h7354ed3_4/lib/libexpat.so.1
if [[ -f "$compat_expat" ]]; then
  export LD_PRELOAD="${compat_expat}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
export WANDB_MODE="${WANDB_MODE:-offline}"

exec .venv/bin/python -u -m supermimic.go2_arx5.train \
  --urdf "${GO2_ARX5_URDF:-$repo_dir/sim/go2_arx5/assets/robot/go2_arx5_wbc.urdf}" \
  --device cuda:0 \
  --num-envs 256 \
  --seed 42 \
  "$@"
