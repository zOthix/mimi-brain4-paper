#!/usr/bin/env bash
# RL^2 baseline for rule xland-1: the official XLand-MiniGrid training/train_meta_task.py (GitHub main, 2026-11-22) with three marked
# changes only (held-out split as xland_b4.py, evaluation on the held-out rulesets, each meta update's evaluation printed; and the
# random-bits flag that makes the draw the same as ours). Its own defaults otherwise (GRU 1024, 8192 envs, 4096 steps a task).
# usage: run_rl2.sh NAME TOTAL_STEPS [ENV] [BENCH]
set -euo pipefail
NAME=${1:?name}; TOTAL=${2:?steps}; ENVID=${3:-XLand-MiniGrid-R1-9x9}; BENCH=${4:-trivial-21k}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../../.." && pwd); OUT=$ROOT/native/results/xland/$NAME; mkdir -p "$OUT"
VENV=${RL2_VENV:-$HOME/rl2-venv}; JAXPKG=${RL2_JAX:-"jax[cuda12]==0.4.30"}
# paper-e9c fix (2026-11-27, smoke 2726): jaxlib 0.4.30 has wheels for Python 3.9-3.12 only; the laptop's python3 is 3.14, so the venv
# install failed and left a venv without jax. Use the first python <= 3.12 found (RL2_PY, then python3.12..3.10 on PATH, then pyenv), and
# rebuild a venv that cannot import jax. The packages and the training script are unchanged.
okpy() { "$1" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; }
PY=${RL2_PY:-}
if [ -z "$PY" ]; then
  for c in python3 python3.12 python3.11 python3.10 $HOME/.pyenv/versions/3.1[0-2]*/bin/python; do
    c=$(command -v "$c" 2>/dev/null || true); [ -n "$c" ] && okpy "$c" && { PY=$c; break; }
  done
fi
[ -n "$PY" ] || { echo "run_rl2.sh: no python 3.9-3.12 on this machine (jaxlib 0.4.30 needs one)"; exit 1; }
if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c 'import jax, xminigrid' 2>/dev/null; then echo "rebuilding broken $VENV"; rm -rf "$VENV"; fi
if [ ! -x "$VENV/bin/python" ]; then
  SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
  "$PY" -c 'import ensurepip' 2>/dev/null || { $SUDO apt-get update -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv >/dev/null; }
  "$PY" -m venv "$VENV"
  "$VENV/bin/pip" install -q "$JAXPKG" "flax==0.8.5" "optax==0.2.3" "distrax==0.1.5" "orbax-checkpoint==0.5.20" "chex==0.1.86" pyrallis wandb "xminigrid==0.9.3" "numpy<2"
fi
export WANDB_MODE=disabled XL_SPLIT=${XL_SPLIT:-0.2}
cd "$HERE"
"$VENV/bin/python" -c "import jax; print('devices', jax.devices())"
"$VENV/bin/python" train_meta_task.py --env_id "$ENVID" --benchmark_id "$BENCH" --total_timesteps "$TOTAL" ${RL2_ARGS:-} 2>&1 | tee "$OUT/rl2.log" | grep -E "EVAL|Final|Num devices|Done|Error|error" || true
grep EVAL "$OUT/rl2.log" | sed 's/^EVAL //' > "$OUT/rl2_eval.jsonl"
echo "DONE $NAME"
