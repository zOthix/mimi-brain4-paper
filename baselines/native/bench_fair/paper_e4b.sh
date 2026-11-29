#!/bin/bash
# paper_e4b.sh STEPS SEEDS... -- paper E4(b): our RL2 on Duan et al.'s bandit n=100 k=5, three configs (rl2 c16, rl2na c16, Duan-style), one
# process a (config, seed) side by side, one thread each; scored on 1000 fresh lives (det and sampled). Results native/results/bench_fair/paper/e4b/.
set -u
STEPS=$1; shift
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DUAN_OUT=native/results/bench_fair/paper/e4b
mkdir -p $DUAN_OUT/logs; $V/bin/python native/bench_fair/duan.py check 2000 | tail -1
echo "== $(date) e4b steps=$STEPS seeds $* host=$(uname -n) nproc=$(nproc) commit=$(git rev-parse --short HEAD 2>/dev/null || echo ${PAPER_COMMIT:-unknown})"
pids=(); for c in 16 16na duan; do for s in "$@"; do $V/bin/python native/bench_fair/duan.py rl2 bandit 100 5 $STEPS $s $c > $DUAN_OUT/logs/c${c}_s$s.log 2>&1 & pids+=($!); done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; tail -q -n 1 $DUAN_OUT/logs/*.log; echo "== done $(date) rc=$rc"; exit $rc
