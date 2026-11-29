#!/bin/bash
# Paper R2 (rule paper-r2): score one seed's two plastic-pathway finals (ppo c14, rppo c14 + fastmap at the picked eta/sig, paper/r2/pick.json)
# det + sampled acts (--sample 1) on the held-out ten and the blind 8, fresh blocks, 32 lives x 12,000 thoughts. usage: paper_r2_score.sh SEED
set -u; S=$1
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V; native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R2=native/results/bench_fair/paper/r2; M=$R2/final/final/models; B=8710000,8720000,8730000
HELD=harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context; BLIND=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule
echo "== $(date) paper_r2_score seed=$S commit=$(git rev-parse --short HEAD 2>/dev/null || echo ${PAPER_COMMIT:-unknown}) host=$(uname -n)"
pids=()
for suite in held blind; do F=$HELD; [ $suite = blind ] && F=$BLIND
  for ALG in ppo rppo; do FS=$($V/bin/python -c "import json;p=json.load(open('$R2/pick.json'))['$ALG'];print('eta=%g,sig=%g'%(p['eta'],p['sig']))") || exit 1
    O=$R2/score/$suite/$ALG; mkdir -p $O/logs
    $V/bin/python native/bench_fair/ho_run.py $ALG 14 $S final 1 --score_model $M/${ALG}_c14_s${S}_77M.zip --fams $F --blocks $B --sample 1 --fast $FS --out $O > $O/logs/s$S.log 2>&1 & pids+=($!); done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 1 $R2/score/*/*/logs/s$S.log; echo "== done $(date) rc=$rc"; exit $rc
