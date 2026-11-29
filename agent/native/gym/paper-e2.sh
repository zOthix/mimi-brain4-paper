#!/bin/bash
# Paper E2 lives (rule paper-e2: native/gym/paper-e2-verdict.py, written before any E2 life). E1's ten raisings live the 8 sealed blind
# families (native/gym/blind/SEAL.txt) with and without the failure memory (fm / nofm), ways d and dbe, on E1's three fresh blocks,
# 32 lives a family, 12,000 thoughts, exactly as native/gym/paper-e1.sh live NAME fresh (only FAMS and the output folder differ).
# usage: native/gym/paper-e2.sh live NAME      (CPU; fm then nofm in one job)     NAME: m3 born0 m3s2 m3s3 r1..r6
#        native/gym/paper-e2.sh verdict
# E2R overrides the output folder (smokes only).
E1=native/results/paper/e1; R=${E2R:-native/results/paper/e2}; mkdir -p $R/fm $R/nofm; W=$1; shift
export FAMS=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule
case $W in
  live) M=$1
    case $M in r*) [ -s $E1/$M.b4 ] || { echo "missing $E1/$M.b4"; exit 66; }; cp -n $E1/$M.b4 $R/fm/$M.b4; cp -n $E1/$M.b4 $R/nofm/$M.b4;; esac
    for FW in nofm fm; do FMWAY=$FW TB="8710000 8720000 8730000" OUT=$R/$FW bash native/gym/meta5-hold.sh live $M | grep -E "^== |^GYM " || exit 2; done
    python3 native/gym/paper-e2-verdict.py interim ;;
  verdict) exec python3 native/gym/paper-e2-verdict.py ;;
  *) echo "usage: $0 live NAME | verdict"; exit 2;;
esac
