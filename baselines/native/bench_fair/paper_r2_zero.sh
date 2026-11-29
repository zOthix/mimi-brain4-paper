#!/bin/bash
# Paper R2 (rule paper-r2): the plastic pathway ALONE (a learner that always sends 0; no training), 32 lives x 12,000 thoughts.
# usage: paper_r2_zero.sh val ETA:SIG ...   each setting on the 3 validation families, block 500000 -> paper/r2/zero/<tag>/tune/zero_s1.json
#        paper_r2_zero.sh final               the picked setting (pick.json 'zero') on the held-out ten and the blind 8, fresh blocks
set -u; W=$1; shift
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V; native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R2=native/results/bench_fair/paper/r2; H=native/bench_fair/ho_run.py
HELD=harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context; BLIND=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule
echo "== $(date) paper_r2_zero $W $* commit=$(git rev-parse --short HEAD 2>/dev/null || echo ${PAPER_COMMIT:-unknown}) host=$(uname -n)"
pids=(); mkdir -p $R2/zero/logs
if [ $W = val ]; then for es in "$@"; do IFS=: read E G <<< "$es"; T=eta${E}_sig${G}
    $V/bin/python $H ppo 14 1 tune 1 --zero_learner 1 --fast eta=$E,sig=$G --fams cuereward,match,gonogo --out $R2/zero/$T > $R2/zero/logs/$T.log 2>&1 & pids+=($!); done
else FS=$($V/bin/python -c "import json;p=json.load(open('$R2/pick.json'))['zero'];print('eta=%g,sig=%g'%(p['eta'],p['sig']))") || exit 1
  for suite in held blind; do F=$HELD; [ $suite = blind ] && F=$BLIND; O=$R2/score/$suite/zero; mkdir -p $O/logs
    $V/bin/python $H ppo 14 1 final 1 --zero_learner 1 --fast $FS --fams $F --blocks 8710000,8720000,8730000 --out $O > $O/logs/zero.log 2>&1 & pids+=($!); done; fi
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
tail -n 1 $R2/zero/logs/*.log $R2/score/*/zero/logs/zero.log 2>/dev/null; echo "== done $(date) rc=$rc"; exit $rc
