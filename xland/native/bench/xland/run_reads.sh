#!/usr/bin/env bash
# Reads of a raised XLand mind (no raising): the same evaluation as run_xland.sh's primary (held-out, frozen), with the fast links
# kept (control: must give the arm's own number), emptied at each episode end, or emptied after every thought (xland_b4.py --clear).
# usage: run_reads.sh ARM MIND "SETTINGS" [ENV] [BENCH]     (writes native/results/xland/ARM/eval_held_frozen_clear{none,episode,step}.json)
set -euo pipefail
ARM=${1:?arm}; MIND=${2:?mind}; SET=${3:?settings}; ENVID=${4:-XLand-MiniGrid-R1-9x9}; BENCH=${5:-trivial-21k}; SPLIT=${XL_SPLIT:-0.2}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); OUT=$ROOT/native/results/xland/$ARM; mkdir -p "$OUT"
export THREADS=${THREADS:-8} OMP_NUM_THREADS=${THREADS:-8} JAX_PLATFORMS=cpu
VENV=${XL_VENV:-$HOME/bench-venv}
cmake -S "$ROOT/native" -B "$ROOT/native/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/native/build" --target brain4_shared -j "$THREADS" >/dev/null
export BRAIN4_LIB=$ROOT/native/build/libbrain4.so
for C in ${XL_CLEARS:-none episode step}; do
  "$VENV/bin/python" "$ROOT/native/bench/xland/xland_b4.py" eval --env "$ENVID" --bench "$BENCH" --split "$SPLIT" --load "$MIND" --set "$SET" \
    --frozen --clear "$C" --out "$OUT/eval_held_frozen_clear$C.json" | tail -1
done
echo "DONE reads $ARM"
