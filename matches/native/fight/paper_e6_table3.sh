#!/bin/bash
# Rule paper-e6, cell a (native/findings/paper_e6.md): Table 3's cells on one fresh seed, on Table 3's own core and scripts (95bb84d0, the commit
# rule skill-fight-winner was sent at; skill-fight-bot's e5050f31 differs only in a verdict script), one machine for the whole seed:
#   1. the kept mind: one 100-round life of tsW against MctsAiZoning at game seed K, mind saved (life 1 of run_keep.sh, as skillk/life1-s14..16);
#   2. run_botrule.sh S ROUNDS BATCH that-mind BOT for BOT = EmcmAi, PyThunder, ERHEA_PI (newborn and kept side by side at S, then second and
#      newborn2 at S+100), unchanged. usage: paper_e6_table3.sh SEED KSEED ROUNDS BATCH
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; K=$2; R=$3; B=$4; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"
bash "$HERE/paper_e6_machine.sh" "$OUT/machine-s$S.txt"
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi
bash "$HERE/setup_fice.sh" > /tmp/setup_fice_$$.log 2>&1 || { echo "paper_e6_table3: the game's setup failed:"; tail -5 /tmp/setup_fice_$$.log; exit 3; }
bash "$HERE/setup_bots.sh"; G="${FICE_HOME:-$HOME/fightingice}/game/FightingICE7.1"
[ -f "$G/data/ai/MctsAiZoning.jar" ] || { echo "missing input the bot MctsAiZoning"; exit 66; }
M="$OUT/kept-k$K.b4"; L="$OUT/kept-k$K.b4s"; T0=$(date +%s)
if [ ! -s "$M" ]; then FICE_ARGS="--set cat=1,catX=2 --moves wide --skill sel=1 --save $M --skill-save $L" FICE_TAG=life1 bash "$HERE/run_batch.sh" $B MctsAiZoning $K $R fresh:a > /dev/null 2>&1; fi
[ -s "$M" ] || { echo "paper_e6_table3: the kept mind's life left no mind:"; tail -5 "$OUT"/fresh-a-life1-MctsAiZoning-s$K.log; exit 3; }
echo "paper_e6_table3: kept mind (MctsAiZoning, seed $K) in $(( $(date +%s) - T0 )) s"; fail=0
for BOT in EmcmAi PyThunder ERHEA_PI; do T0=$(date +%s)
  bash "$HERE/run_botrule.sh" $S $R $B "$M" $BOT || { echo "paper_e6_table3: run_botrule $BOT failed"; fail=1; }
  echo "paper_e6_table3: $BOT in $(( $(date +%s) - T0 )) s"; done
exit $fail
