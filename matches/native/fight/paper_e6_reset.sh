#!/bin/bash
# Rule paper-e6, cell c (native/findings/paper_e6.md): the reset-library arm tsW (mind kept, library new each fight) over 8 fights of 100 rounds
# against ERHEA_PI on seeds 31-33, alone on the machine as stackW's seeds 31-33 were (jobs 1403-1405), on their core 04aa8bb3: run_stack.sh
# unchanged with the one arm tsW. usage: paper_e6_reset.sh SEED LIVES ROUNDS BATCH
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; L=$2; R=$3; B=$4; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"
bash "$HERE/paper_e6_machine.sh" "$OUT/machine-s$S.txt"
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
[ -f "$N/build/libbrain4.so" ] || { echo "paper_e6_reset: libbrain4.so was not built"; exit 2; }
bash "$HERE/run_stack.sh" $S $L $R $B ERHEA_PI tsW; e=$?
for l in $(seq 1 $L); do s=$((S + 100 * (l - 1))); echo "paper_e6_reset: fight $l $(wc -l < "$OUT/fresh-a-tsW-ERHEA_PI-s$s.jsonl" 2>/dev/null || echo 0) rounds"; done
exit $e
