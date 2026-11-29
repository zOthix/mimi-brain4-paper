#!/bin/bash
# paper_job.sh OUT MODE STEPS CKPTS "EXTRA FLAGS" ALG:CID:SEED ...  -- paper E3/E4 runs (branch paper-e34), one ho_run.py process a run, one thread
# each, side by side on one machine. Run from the worktree root. OUT: results dir (ho_run --out); MODE tune|final; CKPTS e.g. 10e6,30e6,77e6;
# EXTRA: ho_run.py paper flags, e.g. "--blocks 8710000,8720000,8730000 --save_model 1" or "--fmem k=0.5" or "" (none). Exit 1 if any run fails.
set -u
OUTD=$1; MODE=$2; STEPS=$3; CK=$4; EXTRA=$5; shift 5
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== $(date) paper_job out=$OUTD mode=$MODE steps=$STEPS ckpt=$CK extra='$EXTRA' runs: $* host=$(uname -n) nproc=$(nproc) commit=$(git rev-parse --short HEAD 2>/dev/null || echo ${PAPER_COMMIT:-unknown})"
mkdir -p $OUTD/logs; pids=()
for r in "$@"; do IFS=: read ALG CID SEED <<< "$r"
  $V/bin/python native/bench_fair/ho_run.py $ALG $CID $SEED $MODE $STEPS --out $OUTD ${CK:+--ckpt $CK} $EXTRA > $OUTD/logs/${ALG}_c${CID}_s${SEED}.log 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for r in "$@"; do IFS=: read ALG CID SEED <<< "$r"; tail -n 1 $OUTD/logs/${ALG}_c${CID}_s${SEED}.log; done
echo "== done $(date) rc=$rc"; exit $rc
