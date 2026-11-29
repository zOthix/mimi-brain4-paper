#!/bin/bash
# native/findings/brain_v4_skill.md, section 23.6: a series of lives against one bot with the mind kept from life to life (KEEP of run_skill.sh; the
# library new each life), the arms side by side on one machine: tsW (the generic rule) and tsoW (the same, and the other fighter's acts and what
# they brought it told to the library: learning from the other, section 15). Life l has game seed SEED + 100 (l - 1).
# usage: run_series.sh SEED LIVES ROUNDS BATCH OPP [ARMS...]
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; L=$2; R=$3; B=$4; OPP=$5; shift 5; ARMS="${*:-tsW tsoW}"; OUT="$HERE/../results/fight/$B"; mkdir -p "$OUT"
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_series: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; }
bash "$HERE/setup_bots.sh"; [ $OPP = ERHEA_PI ] && export FICE_CP='data/ai/erhea_lib/*' FICE_MEM=3g
for l in $(seq 1 $L); do s=$((S + 100 * (l - 1)))
  [ -s "$OUT/life$l-s$S.done" ] || { KEEP="$OUT/keep-s$S" bash "$HERE/run_skill.sh" $s $R $B $OPP $ARMS > "$OUT/life$l-s$S.out" 2>&1 
    for a in $ARMS; do for try in 1 2; do [ -s "$OUT/fresh-a-$a-$OPP-s$s.jsonl" ] && break; echo "run_series: life $l of $a did not start (the game did not answer); lived again alone"; KEEP="$OUT/keep-s$S" bash "$HERE/run_skill.sh" $s $R $B $OPP $a >> "$OUT/life$l-s$S.out" 2>&1; done
      [ -s "$OUT/fresh-a-$a-$OPP-s$s.jsonl" ] || { echo "run_series: life $l of $a left no rounds"; exit 3; }; done
    date > "$OUT/life$l-s$S.done"; }
done
python3 - "$OUT" $OPP $S $L $ARMS <<'PY'
import json, os, sys
D, opp, S, L = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); arms = sys.argv[5:]
print("| seed | arm | " + " | ".join("life %d" % l for l in range(1, L + 1)) + " |   (rounds won of the life's rounds, health a round)")
for a in arms:
    c = []
    for l in range(1, L + 1):
        p = f"{D}/fresh-a-{a}-{opp}-s{S + 100 * (l - 1)}.jsonl"
        r = [json.loads(x) for x in open(p)] if os.path.exists(p) else []
        c.append("%d of %d, %+.0f" % (sum(v["win"] > 0 for v in r), len(r), sum(v["diff"] for v in r) / len(r)) if r else "missing")
    print(f"| {S} | {a} | " + " | ".join(c) + " |")
PY
