#!/bin/bash
# Rule paper-e6, cell b (native/findings/paper_e6.md): the skill library off against on in one newborn fight, side by side on one machine and one
# game seed, on Table 3's core and harness (95bb84d0): libon = tsW (--set cat=1,catX=2 --moves wide --skill sel=1, Table 3's newborn), liboff = the
# same without --skill (catW of run_skill.sh). Bots ERHEA_PI then TeraThunder. usage: paper_e6_lib.sh SEED ROUNDS BATCH [BOTS...]
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=$2; B=$3; shift 3; BOTS="${*:-ERHEA_PI TeraThunder}"; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"
bash "$HERE/paper_e6_machine.sh" "$OUT/machine-s$S.txt"
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi
bash "$HERE/setup_fice.sh" > /tmp/setup_fice_$$.log 2>&1 || { echo "paper_e6_lib: the game's setup failed:"; tail -5 /tmp/setup_fice_$$.log; exit 3; }
bash "$HERE/setup_bots.sh"; G="${FICE_HOME:-$HOME/fightingice}/game/FightingICE7.1"; fail=0
for OPP in $BOTS; do [ -f "$G/data/ai/$OPP.jar" ] || { echo "missing input the bot $OPP"; exit 66; }
  ( [ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g; T0=$(date +%s)
    FICE_ARGS="--set cat=1,catX=2 --moves wide --skill sel=1" FICE_TAG=libon bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & sleep 5
    FICE_ARGS="--set cat=1,catX=2 --moves wide" FICE_TAG=liboff bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & wait
    echo "paper_e6_lib: $OPP in $(( $(date +%s) - T0 )) s" )
  for t in libon liboff; do f="$OUT/fresh-a-$t-$OPP-s$S.jsonl"; n=$(wc -l < "$f" 2>/dev/null || echo 0); echo "paper_e6_lib: $t $OPP $n rounds"; [ "$n" = "$R" ] || fail=1; grep LIFE "$OUT/fresh-a-$t-$OPP-s$S.log"; done
done
exit $fail
