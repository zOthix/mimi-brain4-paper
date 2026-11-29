#!/bin/bash
# native/findings/brain_v4_skill.md, section 23.3, the rule skill-fight-bot: one seed against one strong bot (tsW throughout; the library new each life).
# Life 1, side by side: newborn (its mind saved after the life) and kept (begins from MIND0, a mind that lived one life against MctsAiZoning).
# Life 2 (game seed + 100), side by side: second (the newborn's mind after life 1 against this bot) and newborn2.
# usage: run_botrule.sh SEED ROUNDS BATCH MIND0 OPP
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=$2; B=$3; M0=$4; OPP=$5; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"; S2=$((S + 100))
[ -s "$M0" ] || { echo "missing input $M0"; exit 66; }
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi # (a fresh cloud machine: what the setup needs)
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_botrule: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; }
bash "$HERE/setup_bots.sh"; G="${FICE_HOME:-$HOME/fightingice}/game/FightingICE7.1"
[ -f "$N/build/libbrain4.so" ] || { echo "run_botrule: libbrain4.so was not built"; exit 2; }
[ -f "$G/data/ai/$OPP.jar" ] || [ -f "${FICE_HOME:-$HOME/fightingice}/bots/py/$OPP.py" ] || { echo "missing input the bot $OPP"; exit 66; }
[ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g
W="--set cat=1,catX=2 --moves wide --skill sel=1"; M1="$OUT/newborn-s$S.b4"
FICE_ARGS="$W --save $M1" FICE_TAG=newborn bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & sleep 5
FICE_ARGS="$W --keep-mind $M0" FICE_TAG=kept bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & wait
[ -s "$M1" ] || { echo "run_botrule: the first life left no mind"; exit 3; }
FICE_ARGS="$W --keep-mind $M1" FICE_TAG=second bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & sleep 5
FICE_ARGS="$W" FICE_TAG=newborn2 bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & wait
for t in newborn-$OPP-s$S kept-$OPP-s$S second-$OPP-s$S2 newborn2-$OPP-s$S2; do [ -s "$OUT/fresh-a-$t.jsonl" ] || { echo "run_botrule: the life $t left no rounds"; exit 3; }; done
python3 "$HERE/fice_botrule_verdict.py" "$OUT" $OPP $S
