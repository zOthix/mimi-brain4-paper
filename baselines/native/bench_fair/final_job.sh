#!/bin/bash
# final_job.sh ALG CID SEED -- one FINAL run: tuned baseline ALG/CID trained on the ten training families + pairs*3 (meta4 gym), checkpoints, scored on the held-out ten.
# Run from the worktree root. Results: native/results/bench_fair/ho/final/<alg>_c<cid>_s<seed>.json (OUT=native/results/bench_fair/ho_dup: a duplicate of the same seed on another machine, final_verdict.py uses it only for checkpoints the primary lacks)
set -u
ALG=$1; CID=$2; SEED=$3; STEPS=${STEPS:-300000000}
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(date) final $ALG c$CID s$SEED steps=$STEPS host=$(uname -n)"
$V/bin/python native/bench_fair/ho_run.py $ALG $CID $SEED final $STEPS --out ${OUT:-native/results/bench_fair/ho} --ckpt 10e6,30e6,77e6,100e6,300e6 || { echo "ho_run failed"; exit 1; }
echo "== done $(date)"
