#!/bin/bash
# native/findings/brain_v4_skill.md, section 23.10, the rule skill-fight-realtime: the fight on the game's own clock (no --input-sync, 16.67 ms a frame),
# both players' time per frame counted (rt-p1.json ours, rt-p2.json the bot's; late = over 16.67 ms), 100 rounds a fight.
# Life 1 `newborn` (seed S) and then life 2 `second` (seed S + 100) from life 1's end mind AND library (all learned state carried), one after the other, one game at a time.
# usage: run_realtime.sh SEED ROUNDS BATCH OPP
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=$2; B=$3; OPP=$4; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"; S2=$((S + 100)); H="${FICE_HOME:-$HOME/fightingice}"
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi # (a fresh cloud machine: what the setup needs)
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_realtime: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; }
bash "$HERE/setup_bots.sh"; G="$H/game/FightingICE7.1"
[ -f "$N/build/libbrain4.so" ] || { echo "run_realtime: libbrain4.so was not built"; exit 2; }
[ -f "$G/data/ai/$OPP.jar" ] || [ -f "$H/bots/py/$OPP.py" ] || { echo "missing input the bot $OPP"; exit 66; }
[ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g
export FICE_REALTIME=1; W="--set cat=1,catX=2 --moves wide --skill sel=1"; E1="$OUT/end-s$S.b4"; L1="$OUT/end-s$S.lib"
nproc | sed 's/^/run_realtime: cores /'
FICE_ARGS="$W --save $E1 --skill-save $L1" FICE_TAG=newborn bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1
cp "$H"/run/$B-fresh-a-newborn-$OPP-s$S/rt-p*.json "$OUT/" 2>/dev/null; for p in 1 2; do mv "$OUT/rt-p$p.json" "$OUT/rt-newborn-s$S-p$p.json" 2>/dev/null; done
[ -s "$E1" ] && [ -s "$L1" ] || { echo "run_realtime: life 1 left no end state"; exit 3; }
FICE_ARGS="$W --keep-mind $E1 --keep-skill $L1" FICE_TAG=second bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1
cp "$H"/run/$B-fresh-a-second-$OPP-s$S2/rt-p*.json "$OUT/" 2>/dev/null; for p in 1 2; do mv "$OUT/rt-p$p.json" "$OUT/rt-second-s$S2-p$p.json" 2>/dev/null; done
for t in newborn-$OPP-s$S second-$OPP-s$S2; do [ -s "$OUT/fresh-a-$t.jsonl" ] || { echo "run_realtime: the life $t left no rounds"; exit 3; }; done
python3 "$HERE/fice_realtime_verdict.py" "$OUT" $OPP $S
