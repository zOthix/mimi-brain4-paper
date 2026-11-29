#!/bin/bash
# Paper E2 baselines: score one seed's three saved E4a finals (ppo c14, rppo c14, rl2na c0, 77M, deterministic acts, no memory) on the 8 blind families,
# fresh blocks 8710000 8720000 8730000, 32 lives a family, 12,000 thoughts. usage (worktree root): paper_e2score.sh SEED   (101..110)
set -u
S=$1
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=native/results/bench_fair/paper/e4a/final/final/models
F=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule
echo "== $(date) paper_e2score seed=$S commit=$(git rev-parse --short HEAD 2>/dev/null || echo ${PAPER_COMMIT:-unknown}) host=$(uname -n)"
pids=()
for r in ppo:14 rppo:14 rl2na:0; do IFS=: read ALG CID <<< "$r"
  mkdir -p native/results/paper/e2/base/$ALG/logs
  $V/bin/python native/bench_fair/ho_run.py $ALG $CID $S final 1 --score_model $M/${ALG}_c${CID}_s${S}_77M.zip --fams $F --blocks 8710000,8720000,8730000 --out native/results/paper/e2/base/$ALG > native/results/paper/e2/base/$ALG/logs/s$S.log 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for ALG in ppo rppo rl2na; do tail -1 native/results/paper/e2/base/$ALG/logs/s$S.log; done
echo "== done $(date) rc=$rc"; exit $rc
