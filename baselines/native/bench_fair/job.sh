#!/bin/bash
# job.sh BENCH SHARD NSHARDS NPROC [STEPS]  -- one tuning shard, run from the worktree root (what the job-runner wrappers do).
# BENCH: ho (Brain Gym held-out families, tuned on the 3 validation families) | ma:breakout. 30 configs x seeds 1,2,3 x {ppo,rppo}.
# Results: native/results/bench_fair/... (one json per run), picked up by the wrappers.
set -u
BENCH=$1; SHARD=$2; NSH=$3; NPROC=$4; STEPS=${5:-}
[ -z "$STEPS" ] && { [ "$BENCH" = ho ] && STEPS=10000000 || STEPS=200000; }
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so
[ -n "${TODO:-}" ] && echo "todo file: $TODO ($(wc -l < $TODO) jobs)"
echo "== $(date) bench=$BENCH shard=$SHARD/$NSH nproc=$NPROC steps=$STEPS host=$(uname -n)"
$V/bin/python native/bench_fair/sweep.py "$BENCH" ${ALGS:-ppo,rppo} ${NCFG:-30} 1,2,3 "$STEPS" "$SHARD" "$NSH" "$NPROC"
echo "== done $(date): $(find native/results/bench_fair -name '*.json' | wc -l) result files"
