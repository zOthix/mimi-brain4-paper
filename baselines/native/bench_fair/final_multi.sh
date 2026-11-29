#!/bin/bash
# final_multi.sh ALG CID SEED... -- several FINAL runs of one tuned baseline in parallel on one machine (one thread each), same as final_job.sh per seed.
# OUT (default native/results/bench_fair/ho) as in final_job.sh; OUT=native/results/bench_fair/ho_dup for duplicates of seeds running elsewhere.
# setup_env.sh runs once first (parallel runs would rebuild libgymenv.so under each other). Exit 1 if any run fails.
set -u
ALG=$1; CID=$2; shift 2; STEPS=${STEPS:-300000000}; OUT=${OUT:-native/results/bench_fair/ho}
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(date) final-multi $ALG c$CID seeds $* steps=$STEPS out=$OUT host=$(uname -n) nproc=$(nproc)"
pids=(); for s in "$@"; do $V/bin/python native/bench_fair/ho_run.py $ALG $CID $s final $STEPS --out $OUT --ckpt 10e6,30e6,77e6,100e6,300e6 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "== done $(date) rc=$rc"; exit $rc
