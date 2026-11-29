#!/bin/bash
# rl2abl_job.sh -- DIAGNOSTIC (not the entry, no rule): RL^2 config 0 (= tuned RecurrentPPO c14 + RL^2 inputs) in tune mode with the previous-act input
# zeroed (alg rl2na; CID env, default 0), seeds 1-3, 5M thoughts; plus RL^2 c0 seed 3 if missing. Asks: is the RL^2 deficit against RecurrentPPO c14 at equal
# settings (0.07 vs 0.33 on the validation families) caused by feeding back the previous act? Results: native/results/bench_fair/ho_rl2abl/tune/.
set -u
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=(); for s in 1 2 3; do $V/bin/python native/bench_fair/ho_run.py rl2na ${CID:-0} $s tune 5e6 --out native/results/bench_fair/ho_rl2abl & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; echo "== done $(date) rc=$rc"; exit $rc
