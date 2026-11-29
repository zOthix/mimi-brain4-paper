#!/usr/bin/env bash
# XLand-MiniGrid with brain v4: one arm = raise on the training rulesets, then the published evaluation (512 rulesets, 10 episodes,
# eval_seed 42) on the held-out rulesets AND on the benchmark as the official script draws it. Runs anywhere jobq places it
# (lab-server, AWS Debian 12, Google): makes its own venv if it has none, builds libbrain4, prints VERDICT-ready numbers.
# usage: run_xland.sh ARM_NAME "SETTINGS" STEPS [ENV] [BENCH]      (STEPS: raising env steps over all lives)
set -euo pipefail
ARM=${1:?arm}; SET=${2:?settings}; STEPS=${3:?steps}; ENVID=${4:-XLand-MiniGrid-R1-9x9}; BENCH=${5:-trivial-21k}
N=${XL_N:-64}; STRETCH=${XL_STRETCH:-4096}; SPLIT=${XL_SPLIT:-0.2}; SEED=${XL_SEED:-1}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); OUT=$ROOT/native/results/xland/$ARM; mkdir -p "$OUT"
export THREADS=${THREADS:-8} OMP_NUM_THREADS=${THREADS:-8} JAX_PLATFORMS=cpu
VENV=${XL_VENV:-$HOME/bench-venv}
if [ ! -x "$VENV/bin/python" ]; then
  SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
  { command -v cmake >/dev/null && python3 -c 'import ensurepip' 2>/dev/null; } || { $SUDO apt-get update -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake build-essential python3-venv python3-dev >/dev/null; }
  python3 -m venv "$VENV"; "$VENV/bin/pip" install -q "jax[cpu]==0.4.30" xminigrid==0.9.3 numpy
fi
cmake -S "$ROOT/native" -B "$ROOT/native/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/native/build" --target brain4_shared -j "$THREADS" >/dev/null
export BRAIN4_LIB=$ROOT/native/build/libbrain4.so
PY="$VENV/bin/python $ROOT/native/bench/xland/xland_b4.py"
STRETCHES=$(( (STEPS + N * STRETCH - 1) / (N * STRETCH) ))
echo "arm $ARM set '$SET' env $ENVID bench $BENCH n $N stretch $STRETCH stretches $STRETCHES split $SPLIT seed $SEED threads $THREADS"
$PY raise --env "$ENVID" --bench "$BENCH" --split "$SPLIT" --n "$N" --stretch "$STRETCH" --stretches "$STRETCHES" --seed "$SEED" \
  --set "$SET" --save "$OUT/mind.b4" --save-every 10 2>&1 | tee "$OUT/raise.jsonl"
# the evaluations (rule xland-1): held-out rulesets (split), slow weights frozen as RL^2's are; then slow learning left on; then the
# official script's own draw (same benchmark, no split)
$PY eval --env "$ENVID" --bench "$BENCH" --split "$SPLIT" --load "$OUT/mind.b4" --set "$SET" --frozen --out "$OUT/eval_held_frozen.json" | tail -1
$PY eval --env "$ENVID" --bench "$BENCH" --split "$SPLIT" --load "$OUT/mind.b4" --set "$SET" --out "$OUT/eval_held_live.json" | tail -1
$PY eval --env "$ENVID" --bench "$BENCH" --split 0 --load "$OUT/mind.b4" --set "$SET" --frozen --out "$OUT/eval_official_frozen.json" | tail -1
echo "DONE arm $ARM"
