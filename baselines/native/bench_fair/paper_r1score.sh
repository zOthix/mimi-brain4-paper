#!/bin/bash
# Paper advised run R1 (paper worker #11, 2026-11-28; rule paper-r1 in native/findings/paper_r1.md, written before any job):
# re-score one seed's three saved 77M finals with DETERMINISTIC and SAMPLED acts (ho_run.py --sample 1; no training, no tuning).
# usage (worktree root): paper_r1score.sh SEED SET     SEED 101..110
#   SET e4a-held  : E4a finals (ppo c14, rppo c14, rl2na c0, no memory) on the 10 held-out families
#   SET e4a-blind : the same models on the 8 blind families
#   SET e3-held   : E3 finals (the same learners + failure memory, ppo k=3, rppo k=3, rl2na k=1.5 = paper/e3/pick.json) on the held-out ten
#   SET e3-blind  : the E3 finals on the 8 blind families (never scored there before)
# Fresh blocks 8710000 8720000 8730000, 32 lives a family, 12,000 thoughts, as E2/E3/E4a. One process a model, 3 threads.
# The det read must equal, life for life, the stored one (E4a / E3 ckpt 77M blocks; E2 score files): checked by paper_r1_verdict.py.
set -u
S=$1; SET=$2
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
HELD=harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context
BLIND=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule
case $SET in
  e4a-held)  M=native/results/bench_fair/paper/e4a/final/final/models; F=$HELD;  K="ppo: rppo: rl2na:";;
  e4a-blind) M=native/results/bench_fair/paper/e4a/final/final/models; F=$BLIND; K="ppo: rppo: rl2na:";;
  e3-held)   M=native/results/bench_fair/paper/e3/final/final/models;  F=$HELD;  K="ppo:3 rppo:3 rl2na:1.5";;
  e3-blind)  M=native/results/bench_fair/paper/e3/final/final/models;  F=$BLIND; K="ppo:3 rppo:3 rl2na:1.5";;
  *) echo "bad SET $SET"; exit 2;;
esac
O=native/results/paper/r1/$SET
echo "== $(date) paper_r1score seed=$S set=$SET commit=$(git rev-parse --short HEAD 2>/dev/null || echo ${PAPER_COMMIT:-unknown}) host=$(uname -n) nproc=$(nproc)"
pids=()
for r in $K; do IFS=: read ALG FK <<< "$r"; CID=14; [ $ALG = rl2na ] && CID=0
  mkdir -p $O/$ALG/logs
  $V/bin/python native/bench_fair/ho_run.py $ALG $CID $S final 1 --score_model $M/${ALG}_c${CID}_s${S}_77M.zip --fams $F --blocks 8710000,8720000,8730000 \
    --sample 1 ${FK:+--fmem k=$FK} --out $O/$ALG > $O/$ALG/logs/s$S.log 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for r in $K; do IFS=: read ALG FK <<< "$r"; tail -1 $O/$ALG/logs/s$S.log; done
echo "== done $(date) rc=$rc"; exit $rc
