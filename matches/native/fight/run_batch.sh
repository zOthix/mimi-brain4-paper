#!/bin/bash
# One job of the FightingICE comparison (native/findings/brain_fightingice.md): every arm against one opponent with one seed, side by
# side on one machine (so the arms meet the same opponent strength: the MCTS bots think by the clock).
# usage: run_batch.sh BATCH OPP SEED [ROUNDS] [ARMS...]   an arm is agent:obs[:nodelay]   (default: the seven of the first table)
#   FICE_ARGS: more arguments for every arm's fice.py (as --set "lr=0.001"); FICE_TAG: a mark on the arms' file names
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; N="$HERE/.."; BATCH="$1"; OPP="$2"; SEED="$3"; ROUNDS="${4:-24}"; shift 4 2>/dev/null || shift $#
ARMS="${*:-rand:a mind:a mind:b mind:c fresh:a fresh:b fresh:c}"
for f in "$N/minds/v4_meta3.b4" "$HERE/fice_enc.npz"; do [ -f "$f" ] || { echo "missing input $f"; exit 66; }; done
bash "$HERE/setup_fice.sh"
[ -f "$N/build/libbrain4.so" ] || { cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release >/dev/null; cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1; }
OUT="$N/results/fight/$BATCH"; mkdir -p "$OUT"; H="${FICE_HOME:-$HOME/fightingice}"; i=0; pids=""
for arm in $ARMS; do
  IFS=: read -r agent obs extra <<<"$arm"; i=$((i + 1)); port=$((33000 + (RANDOM % 20000))); tag="${agent}-${obs}${extra:+-$extra}${FICE_TAG:+-$FICE_TAG}-${OPP}-s${SEED}"
  rm -f "$OUT/$tag.jsonl"
  "$H/venv/bin/python" "$HERE/fice.py" --agent "$agent" --obs "$obs" ${extra:+--$extra} --opp "$OPP" --seed "$SEED" --rounds "$ROUNDS" --port "$port" \
      --rundir "$H/run/$BATCH-$tag" --out "$OUT/$tag.jsonl" --quiet $FICE_ARGS > "$OUT/$tag.log" 2>&1 &
  pids="$pids $!"; sleep 2
done
fail=0; for p in $pids; do wait "$p" || fail=1; done
cat "$OUT"/*-"${OPP}-s${SEED}".log | grep LIFE || true
[ $fail = 0 ] || { echo "run_batch: an arm failed (see $OUT/*.log)"; exit 1; }
