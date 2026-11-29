#!/bin/bash
# native/findings/brain_v4_stack.md, probe 2: what of a fight's end state carries. From one saved end (mind END.b4, library END.lib) the next fight
# against the same bot begins four ways, one game at a time (a small laptop): both (mind and library), mind (a new library), lib (a newborn mind,
# the old library), newb (nothing). usage: run_stackprobe.sh END_PREFIX SEED ROUNDS BATCH OPP [ARMS...]
HERE="$(cd "$(dirname "$0")" && pwd)"; E=$1; S=$2; R=$3; B=$4; OPP=$5; shift 5; ARMS="${*:-both mind lib newb}"
W="--set cat=1,catX=2 --moves wide"
for a in $ARMS; do case $a in both) x="--keep-mind $E.b4 --keep-skill $E.lib";; mind) x="--keep-mind $E.b4 --skill sel=1";; lib) x="--keep-skill $E.lib";; newb) x="--skill sel=1";; esac
  FICE_ARGS="$W $x" FICE_TAG=$a bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1; done
python3 - "$HERE/../results/fight/$B" $OPP $S $ARMS <<'PY'
import json, os, sys
D, opp, S = sys.argv[1:4]
for a in sys.argv[4:]:
    p = f"{D}/fresh-a-{a}-{opp}-s{S}.jsonl"; r = [json.loads(x) for x in open(p)] if os.path.exists(p) else []
    m = lambda q: sum(v["diff"] for v in q) / max(1, len(q))
    print(f"STACKPROBE {opp} s{S} {a}: rounds {len(r)} first10 {m(r[:10]):+.0f} all {m(r):+.0f} won {sum(v['win'] > 0 for v in r)}")
PY
