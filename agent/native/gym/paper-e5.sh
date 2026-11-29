#!/bin/bash
# Paper E5 pathway ablation (rule paper-e5: native/findings/paper_e5.md, written before any E5 life; verdict native/gym/paper-e5-verdict.py).
# E1's ten raisings, failure memory OFF, way D only (no EVO arbiter), self-imitation off unless named, E1's ten held-out families,
# E1's three fresh blocks, 32 lives a family, 12,000 thoughts: exactly E1's "d" lives (native/gym/meta5-hold.sh live) with one factor changed.
#   a0 recurrent state only: lr=0 (no weight moves), no unfreezing        a1 fast maps only (no unfreezing)
#   a2 input unfreezing only: fastF=0, thaw=8,thawK=300                    a3 fast maps + unfreezing (the reference): thaw=8,thawK=300
#   a4 a3 + self-imitation = E1's nofm/<M>_d_<block> lives (reused, rule 14: same core, same settings, CPU lives repeat bit for bit)
#   a5 a3 with head switching off: exHold=1000000 (evidence accrues only after 2 x exHold steps, so no switch in a 12,000-thought life)
#   a6 a3 with all slow weights learning: frz=0
# usage: native/gym/paper-e5.sh live NAME      (CPU; the six new arms in one job)     NAME: m3 born0 m3s2 m3s3 r1..r6
#        native/gym/paper-e5.sh verdict
# Smokes only: E5R (output folder), E5ARMS (arm list), NT, LIFE, TB.
E1=native/results/paper/e1; R=${E5R:-native/results/paper/e5}; mkdir -p $R; W=$1; shift
T=${THREADS:-$(nproc)}; export B4BUILD=native/build/m9; B=$B4BUILD
case $W in
  live) M=$1
    case $M in m3) f=native/minds/v4_meta3.b4;; born0) f=native/results/meta5/bodyborn/born0.b4; [ -s $f ] || f=native/minds/v4_meta3_s1.b4;;
      m3s2|m3s3) f=native/minds/v4_meta3_s${M#m3s}.b4;; r*) f=$E1/$M.b4;; *) echo "unknown mind $M"; exit 2;; esac
    [ -s $f ] || { echo "missing $f"; exit 66; }
    ( flock 9; cmake -S native -B $B -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $B -j$T b4_gym_lib 2>&1 | tail -1 ) 9> $R/.build.lock
    [ -x $B/b4_gym_lib ] || { echo "build failed"; exit 2; }
    TH="thaw=8,thawK=300"
    A0="lr=0"; A1=""; A2="fastF=0,$TH"; A3="$TH"; A5="$TH,exHold=1000000"; A6="$TH,frz=0"
    ARMS=""; for a in ${E5ARMS:-a0 a1 a2 a3 a5 a6}; do case $a in a0) v=$A0;; a1) v=$A1;; a2) v=$A2;; a3) v=$A3;; a5) v=$A5;; a6) v=$A6;; a0chk) v="fastF=0";; esac
      ARMS="$ARMS ${M}_$a=$v"; export MIND_${M}_$a=$f; done
    export NT=${NT:-32} TB="${TB:-8710000 8720000 8730000}" FAMS=harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context
    FMWAY=nofm DWAY=nosil OUT=$R ARMS="$ARMS" bash native/gym/meta5-toolcause.sh $T | grep -E "^== |^GYMSCORE" || exit 2
    python3 native/gym/paper-e5-verdict.py interim ;;
  verdict) exec python3 native/gym/paper-e5-verdict.py ;;
  *) echo "usage: $0 live NAME | verdict"; exit 2;;
esac
