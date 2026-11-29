#!/bin/bash
# duan_job.sh TASK N K STEPS CID SEED... -- our RL^2 meta-trained on the Duan et al. task (bandit|mdp), one process a seed in parallel, scored on 1000 fresh lives
# against the published RL^2 number. Results: native/results/bench_fair/duan/rl2_<task>_n<N>_k<K>_c<CID>_s<seed>.json. Run from the worktree root.
set -u
TASK=$1; N=$2; K=$3; STEPS=$4; CID=$5; shift 5
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$V/bin/python native/bench_fair/duan.py check 2000 | tail -1
pids=(); for s in "$@"; do $V/bin/python native/bench_fair/duan.py rl2 $TASK $N $K $STEPS $s $CID & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; echo "== done $(date) rc=$rc"; exit $rc
