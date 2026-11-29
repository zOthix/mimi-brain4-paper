#!/bin/bash
# native/findings/brain_v4_skill.md, section 23: stronger bots. One seed, the bots one after another; against each, two lives side by side on one
# machine (tsW: the generic rule, every command of the game): kept (the mind carried from the fight before; it begins from MIND0, a mind that
# lived one life against MctsAiZoning; the library begins anew, rule skill-fight-keep) and newborn. usage: run_bots.sh SEED ROUNDS BATCH MIND0 OPP...
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=$2; B=$3; M0=$4; shift 4; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"
[ -s "$M0" ] || { echo "missing input $M0"; exit 66; }
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi # (a fresh cloud machine: what the setup needs)
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_bots: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; }
bash "$HERE/setup_bots.sh"; G="${FICE_HOME:-$HOME/fightingice}/game/FightingICE7.1"
[ -f "$N/build/libbrain4.so" ] || { echo "run_bots: libbrain4.so was not built"; exit 2; }
W="--set cat=1,catX=2 --moves wide --skill sel=1"; C="$OUT/chain-s$S.b4"; [ -s "$C" ] || cp "$M0" "$C"; fail=0
for OPP in "$@"; do
  case $OPP in PyRandom|PyKick|PyStill) ;; Py*|ManaRope25) [ -f "${FICE_HOME:-$HOME/fightingice}/bots/py/$OPP.py" ] || { echo "missing input bots/py/$OPP.py"; exit 66; };; *) [ -f "$G/data/ai/$OPP.jar" ] || { echo "missing input $G/data/ai/$OPP.jar"; exit 66; };; esac
  if [ -s "$OUT/fresh-a-kept-$OPP-s$S.done" ]; then continue; fi
  unset FICE_CP FICE_MEM; [ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g   # (its deep-learning library must be seen by the game's own loader)   # (a job begun again goes on where the chain stood)
  FICE_ARGS="$W --keep-mind $C --save $C.next $FICE_MORE" FICE_TAG=kept bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & sleep 5
  FICE_ARGS="$W $FICE_MORE" FICE_TAG=newborn bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & wait
  for t in kept newborn; do [ -s "$OUT/fresh-a-$t-$OPP-s$S.jsonl" ] || { echo "run_bots: the life $t against $OPP left no rounds"; tail -3 "$OUT/fresh-a-$t-$OPP-s$S.log"; fail=1; }; done
  [ -s "$C.next" ] && { cp "$C.next" "$OUT/chain-s$S-after-$OPP.b4"; mv "$C.next" "$C"; date > "$OUT/fresh-a-kept-$OPP-s$S.done"; } || { echo "run_bots: no mind was saved after $OPP; the chain stops"; exit 3; }
done
python3 "$HERE/fice_bots_table.py" "$OUT" $S "$@"; exit $fail
