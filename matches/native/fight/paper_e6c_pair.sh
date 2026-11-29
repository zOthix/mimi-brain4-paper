#!/bin/bash
# Paper advised run R3 (rule paper-e6c, paper-e34 native/findings/paper_advised_runs.md; paper worker #11, 2026-11-28, written before any life):
# stack (stackW: mind AND library go on from fight to fight) vs reset (tsW: mind kept, library new each fight), BOTH arms lived fresh NOW,
# side by side on ONE machine and the same game seeds (run_stack.sh unchanged, its own design: "arms side by side on one machine"),
# 8 fights of 100 rounds against ERHEA_PI, on stackW 31-33's core 04aa8bb3 (this worktree, paper-e6-stack). Fight l has game seed S + 100 (l - 1).
# Ask 16 threads (c6a.4xlarge): each arm then has about the 8 vCPU it had alone in E6 (cell c, c6a.2xlarge); ERHEA_PI thinks by the wall clock.
# usage: paper_e6c_pair.sh SEED LIVES ROUNDS BATCH
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; L=$2; R=$3; B=$4; N="$HERE/.."; OUT="$N/results/fight/$B"; mkdir -p "$OUT"
bash "$HERE/paper_e6_machine.sh" "$OUT/machine-s$S.txt"
cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1
[ -f "$N/build/libbrain4.so" ] || { echo "paper_e6c_pair: libbrain4.so was not built"; exit 2; }
bash "$HERE/run_stack.sh" $S $L $R $B ERHEA_PI tsW stackW; e=$?
for a in tsW stackW; do for l in $(seq 1 $L); do s=$((S + 100 * (l - 1))); echo "paper_e6c_pair: $a fight $l $(wc -l < "$OUT/fresh-a-$a-ERHEA_PI-s$s.jsonl" 2>/dev/null || echo 0) rounds"; done; done
exit $e
