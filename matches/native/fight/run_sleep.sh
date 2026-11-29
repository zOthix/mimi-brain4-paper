#!/bin/bash
# native/findings/brain_v4_stack.md, the rule skill-fight-sleep: LIVES fights of ROUNDS rounds against one bot, nothing of the brain reset between
# fights, two arms side by side on one machine: stackW (no sleep) and sleepW (the same, sleeping by pressure: slpN=256, slp=20). After the last
# fight each arm's MIND ALONE (its kept mind, no library) fights ALONE_ROUNDS rounds more (game seed SEED + 900): what of the library the sleep
# wrote into the weights. EXTRA arms (as needW, the rule skill-fight-need) fight beside them, each read as a pair against stackW.
# usage: run_sleep.sh SEED LIVES ROUNDS BATCH OPP [ALONE_ROUNDS] [EXTRA ARMS...]
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; L=$2; R=$3; B=$4; OPP=$5; AR=${6:-30}; shift 6 2>/dev/null || shift $#; EXTRA="$*"; OUT="$HERE/../results/fight/$B"
bash "$HERE/run_stack.sh" $S $L $R $B $OPP stackW sleepW $EXTRA || exit $?
[ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g
for a in stackW sleepW; do cp "$OUT/keep-s$S.$a.b4" "$OUT/alone-s$S.$a.b4" || exit 3
  FICE_ARGS="--set cat=1,catX=2 --moves wide --keep-mind $OUT/alone-s$S.$a.b4" FICE_TAG=alone_$a bash "$HERE/run_batch.sh" $B $OPP $((S + 900)) $AR fresh:a > /dev/null 2>&1 & sleep 5; done; wait
python3 "$HERE/fice_sleep_verdict.py" "$OUT" $OPP $L $S
for a in $EXTRA; do python3 "$HERE/fice_sleep_verdict.py" "$OUT" $OPP $L $S stackW $a; done
