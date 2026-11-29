#!/bin/bash
# native/findings/brain_v4_stack.md, the rule skill-fight-stack: LIVES lives of ROUNDS rounds against one bot, arms side by side on one machine:
#   tsW     the version before (the mind kept from fight to fight, the library new each fight: run_series.sh as in 23.6)
#   stackW  nothing reset between fights: the mind and the library both go on from the fight's end
#   sleepW  stackW that sleeps by pressure (slpN=256, slp=20: b4s_sleep, imitation of the sure skills into the mind's weights; rule skill-fight-sleep)
#   needW   stackW whose library grows by need (need=1, kinds=64; rule skill-fight-need)
#   growW   stackW with a library that grows by need (kinds=256, a new kind inheriting the nearest's records: inh=8)
# usage: run_stack.sh SEED LIVES ROUNDS BATCH OPP [ARMS...]
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; L=$2; R=$3; B=$4; OPP=$5; shift 5; ARMS="${*:-tsW stackW growW}"
KEEPLIB="stackW growW sleepW needW" bash "$HERE/run_series.sh" $S $L $R $B $OPP $ARMS || exit $?
python3 "$HERE/fice_stack_verdict.py" "$HERE/../results/fight/$B" $OPP $L $S $ARMS
