#!/bin/bash
# native/findings/brain_v4_skill.md, section 23.9, the rule skill-fight-continue: the kept mind lives one fight against a bot, its END state
# (mind and skill library, all of it) is saved, and a NEW fight (game seed + 100) begins from that exact state; side by side the control: a newborn.
# usage: run_continue.sh SEED ROUNDS BATCH MIND0 OPP
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=$2; B=$3; M0=$4; OPP=$5; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"; S2=$((S + 100))
[ -s "$M0" ] || { echo "missing input $M0"; exit 66; }
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi # (a fresh cloud machine: what the setup needs)
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_continue: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; }
bash "$HERE/setup_bots.sh"; G="${FICE_HOME:-$HOME/fightingice}/game/FightingICE7.1"
[ -f "$N/build/libbrain4.so" ] || { echo "run_continue: libbrain4.so was not built"; exit 2; }
[ -f "$G/data/ai/$OPP.jar" ] || [ -f "${FICE_HOME:-$HOME/fightingice}/bots/py/$OPP.py" ] || { echo "missing input the bot $OPP"; exit 66; }
[ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g
W="--set cat=1,catX=2 --moves wide --skill sel=1"; E1="$OUT/end-s$S.b4"; L1="$OUT/end-s$S.lib"
# life 1: the kept mind (as in 23.5), its end state saved; the same fight's game seed as the rule skill-fight-winner
FICE_ARGS="$W --keep-mind $M0 --save $E1 --skill-save $L1" FICE_TAG=kept bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1
[ -s "$E1" ] && [ -s "$L1" ] || { echo "run_continue: life 1 left no end state"; exit 3; }
# life 2 (game seed + 100): from that exact state (cont) beside a newborn (the control)
FICE_ARGS="$W --keep-mind $E1 --keep-skill $L1" FICE_TAG=cont bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & sleep 5
FICE_ARGS="$W" FICE_TAG=newb bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & wait
for t in kept-$OPP-s$S cont-$OPP-s$S2 newb-$OPP-s$S2; do [ -s "$OUT/fresh-a-$t.jsonl" ] || { echo "run_continue: the life $t left no rounds"; exit 3; }; done
python3 "$HERE/fice_continue_verdict.py" "$OUT" $OPP $S
