#!/bin/bash
# Paper E1 (rule paper-e1, ~/brain-grants/paper/review-2026-11-25/p0-runplan.md, written before any run): ten raisings of v4_meta3's recipe,
# each lived with and without the failure memory (fm / nofm), both ways (dbe, d), on three FRESH blocks of the held-out ten
# (8710000 8720000 8730000) and, for the new raisings, also on the benchmark's blocks (700000 710000 720000).
# Core: this branch = playmix-brain4-meta4 e002b2bc (the commit of meta5 s.22, the headline) + scripts only; native/src unchanged.
# usage: native/gym/paper-e1.sh raise NAME SEED0       (GPU; native/gym/meta5-hold.sh raise into $R/NAME.b4)
#        native/gym/paper-e1.sh live NAME [blocks]      (CPU; fm then nofm IN ONE JOB on one machine; blocks: fresh (default) | bench | both)
#        native/gym/paper-e1.sh verdict                 (native/gym/paper-e1-verdict.py)
# NAME m3, born0, m3s2, m3s3 = the four raisings on record (native/minds); r1..r6 = the new raisings in $R.
R=native/results/paper/e1; mkdir -p $R/fm $R/nofm; W=$1; shift
FRESH="8710000 8720000 8730000"; BENCH="700000 710000 720000"
case $W in
  raise) OUT=$R bash native/gym/meta5-hold.sh raise "$1" "$2" | grep -vE "^VERDICT|^INTERIM" ; [ -s $R/$1.b4 ] || exit 3; sha256sum $R/$1.b4 | tee $R/$1.b4.sha256 ;;
  live) M=$1; case ${2:-fresh} in fresh) TBX=$FRESH;; bench) TBX=$BENCH;; both) TBX="$FRESH $BENCH";; esac
    case $M in r*) cp -n $R/$M.b4 $R/fm/$M.b4 2>/dev/null; cp -n $R/$M.b4 $R/nofm/$M.b4 2>/dev/null;; esac
    for FW in nofm fm; do FMWAY=$FW TB="$TBX" OUT=$R/$FW bash native/gym/meta5-hold.sh live $M | grep -vE "^VERDICT|^INTERIM|^TABLE|^MEAN" || exit 2; done
    python3 native/gym/paper-e1-verdict.py interim ;;
  repro) # E15: one block (700000, m3, fm) relived into a fresh folder on this machine from this checkout; must equal meta5 s.22 (dbe 0.5135, d 0.4934) to the 4th digit
    E=native/results/paper/e15/cpu-$(hostname); mkdir -p $E; FMWAY=fm TB=700000 OUT=$E bash native/gym/meta5-hold.sh live m3 | grep -E "^== |^GYM " | tail -3
    for w in dbe d; do grep -h "^GYMSCORE" $E/m3_${w}_700000.txt; done | tee $E/score.txt
    python3 -c "import re,sys;s=open('$E/score.txt').read().split(chr(10));g=[float(re.search(r'heldout (\S+)',l).group(1)) for l in s if l];ok=abs(g[0]-0.5135)<5e-5 and abs(g[1]-0.4934)<5e-5;print('E15-CPU',('SAME' if ok else 'DIFFERS'),g,'vs 0.5135 0.4934')" | tee -a $E/score.txt ;;
  verdict) exec python3 native/gym/paper-e1-verdict.py ;;
  *) echo "usage: $0 raise NAME SEED0 | live NAME [fresh|bench|both] | verdict"; exit 2;;
esac
