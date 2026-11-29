#!/bin/bash
# brain_fightingice.md, "four rewards side by side": one seed, the four arms at once. usage: run_reward.sh SEED [ROUNDS] [BATCH]
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=${2:-300}; B=${3:-fight5}
N="$HERE/.."; cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1; bash "$HERE/setup_fice.sh" > /dev/null 2>&1 # (built and set up once, before the arms start side by side)
for r in base hit guard credit; do FICE_ARGS="--set cat=1,catX=2 --reward $r" FICE_TAG=$r bash "$HERE/run_batch.sh" $B PyRandom $S $R fresh:a > /dev/null 2>&1 & sleep 5; done; wait
grep -h LIFE "$HERE/../results/fight/$B"/*-s$S.log
