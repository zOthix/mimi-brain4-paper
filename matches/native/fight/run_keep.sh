#!/bin/bash
# native/findings/brain_v4_skill.md, the rule skill-fight-keep (section 22): does what a life learned carry to the next fight.
# One seed: a first life (a fresh brain, tsW: the generic rule, every command of the game) whose mind and skill library are saved;
# then three second lives side by side against the same bot (seed + 100): both (mind and library kept), mind (the mind kept, a new
# library), fresh (a newborn, tsW). usage: run_keep.sh SEED [ROUNDS] [BATCH] [OPP]
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=${2:-100}; B=${3:-skillk}; OPP=${4:-MctsAiZoning}; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"; S2=$((S + 100))
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_keep: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; }
[ -f "$N/build/libbrain4.so" ] || { echo "run_keep: libbrain4.so was not built"; exit 2; }
W="--set cat=1,catX=2 --moves wide"; M="$OUT/life1-s$S.b4"; L="$OUT/life1-s$S.b4s"
FICE_ARGS="$W --skill sel=1 --save $M --skill-save $L" FICE_TAG=life1 bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1
[ -s "$M" ] && [ -s "$L" ] || { echo "run_keep: the first life left no mind or library"; exit 3; }
FICE_ARGS="$W --keep-mind $M --keep-skill $L" FICE_TAG=both bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & sleep 5
FICE_ARGS="$W --keep-mind $M --skill sel=1" FICE_TAG=mind bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & sleep 5
FICE_ARGS="$W --skill sel=1" FICE_TAG=fresh bash "$HERE/run_batch.sh" $B $OPP $S2 $R fresh:a > /dev/null 2>&1 & wait
grep -h LIFE "$OUT"/*-${OPP}-s$S.log "$OUT"/*-${OPP}-s$S2.log || { echo "run_keep: no life was lived"; exit 3; }
for t in life1-$OPP-s$S both-$OPP-s$S2 mind-$OPP-s$S2 fresh-$OPP-s$S2; do [ -s "$OUT/fresh-a-$t.jsonl" ] || { echo "run_keep: the life $t left no rounds"; exit 3; }; done
