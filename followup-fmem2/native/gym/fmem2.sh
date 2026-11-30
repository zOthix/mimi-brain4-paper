#!/bin/bash
# Failure memory v2 (native/findings/brain_v4_failmem.md s.FM2; rule fmem2 written there before any life). Core: allround BATCH 4.9 365fe04f + the 8 sealed
# blind families (livelearn 291a7dfd) + brain4_fmem.h v2 switches sa / pc / ad (each 0 = the store as before, to the last bit).
# Minds: E1-CURRENT's CPU raisings c1..c10 (paper-e1-cur, native/results/paper/e1cur, copied with sha256 into native/results/fmem2/minds).
# Lives: as E1-CURRENT (meta5-hold.sh live): 32 lives a family, 12,000 thoughts, way dbe (D then EVO, thaw=8,thawK=300), self-imitation in life.
# usage: native/gym/fmem2.sh probe                                 the unit probe (native/tests/b4_fmem2_probe.c)
#        native/gym/fmem2.sh bits                                  off = same bits (see bits below)
#        native/gym/fmem2.sh live SUITE ARM "MINDS" ["BLOCKS"]     SUITE ho (held-out ten) | blind (the sealed 8); ARM fm nofm sa pc ad all off0; BLOCKS default the fresh three
#        native/gym/fmem2.sh smoke                                 bits + one mind, one block, every arm on the blind 8 and arm all on the held-out ten
#        native/gym/fmem2.sh verdict                               native/gym/fmem2-verdict.py
R=native/results/fmem2; T=${THREADS:-$(nproc)}; export B4BUILD=${B4BUILD:-native/build/m9}; B=$B4BUILD; mkdir -p $R
FRESH="8710000 8720000 8730000"
HO=harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context
BL=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule
export EVO="$(bash native/tools/b4-recommended.sh EVO)"; case "$EVO" in frz=1,lr=0.000265,*) ;; *) echo "VERDICT INCONCLUSIVE fmem2 EVO empty or changed"; exit 4;; esac
FMREC="$(bash native/tools/b4-recommended.sh FMEM)"; [ "$FMREC" = "pos=0,keep=1,slots=65536,k=1.5" ] || { echo "VERDICT INCONCLUSIVE fmem2 FMEM changed"; exit 4; }
build() { ( flock 9; cmake -S native -B $B -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $B -j$T b4_gym_lib 2>&1 | tail -1 ) 9> $R/.build.lock; [ -x $B/b4_gym_lib ] || { echo "VERDICT INCONCLUSIVE fmem2 build failed"; exit 2; }; }
armfm() { case $1 in fm) echo "$FMREC";; nofm) echo 0;; sa) echo "$FMREC,sa=1";; pc) echo "$FMREC,pc=1";; ad) echo "$FMREC,ad=1";; all) echo "$FMREC,sa=1,pc=1,ad=1";; saad) echo "$FMREC,sa=1,ad=1";; off0) echo "$FMREC,sa=0,pc=0,ad=0";; *) echo "VERDICT INCONCLUSIVE fmem2 unknown arm $1" >&2; exit 2;; esac; }
mindf() { echo $R/minds/$1.b4; }
# live SUITE ARM MINDS BLOCKS [OUTDIR]: one file per mind and block, $OUTDIR/<mind>_dbe_<block>.txt (as E1-CURRENT names them); kept if already complete
live() { S=$1; A=$2; MS=$3; BS=${4:-$FRESH}; O=${5:-$R/$S/$A}; mkdir -p $O; case $S in ho) F=$HO; NG=10;; blind) F=$BL; NG=8;; *) echo "VERDICT INCONCLUSIVE fmem2 suite $S"; exit 2;; esac
  FM="$(armfm $A)" || exit 2; RC=0
  for M in $MS; do f=$(mindf $M); [ -s $f ] || { echo "missing input $f"; exit 66; }
    export MIND_${M}_dbe=$f W2_${M}_dbe="$EVO,exWhole=1" FMEM_${M}_dbe="$FM"
    for b in $BS; do g=$O/${M}_dbe_$b.txt; [ -s $g ] && [ "$(grep -c '^GYM ' $g)" = $NG ] && continue; rm -f $g
      B4_FMEM_LOG=1 NT=32 TB=$b FAMS=$F OUT=$O ARMS="${M}_dbe=thaw=8,thawK=300" bash native/gym/meta5-toolcause.sh $T | grep -E "^GYM |^GYMSCORE" | sed "s#^#$S $A $M $b #"; RC=$((RC | PIPESTATUS[0]))
      [ -s $g ] && [ "$(grep -c '^GYM ' $g)" = $NG ] || { echo "MISSING-LIVE $g"; RC=$((RC | 8)); }; done; done
  return $RC; }
gym() { grep '^GYM ' $1; }
bits() { V=PASS; build
  # (1) the probe; (2) arm fm on this build = E1-CURRENT's own file (BATCH 4 4716503e build, AWS/lab-server Debian): the switches' code changes nothing when off, and E1-CURRENT's
  # fm/nofm files are valid baselines for this core (rule 14: reuse); (3) the switches given as 0 = arm fm; (4) the blind 8 with fm: this build = the build without v2 (git archive of
  # the blind-port commit, $REFC): the blind families' lives are the same with the v2 code compiled in and off
  bash native/gym/fmem2.sh probe | tail -1 | grep -q "^PASS" && echo "BITS probe PASS" || { echo "BITS probe FAIL"; V=FAIL; }
  E1=$R/e1cur; for A in fm nofm; do live ho $A c1 8710000 $R/bits/ho_$A > /dev/null; cmp -s <(gym $R/bits/ho_$A/c1_dbe_8710000.txt) <(gym $E1/$A/c1_dbe_8710000.txt) && echo "BITS ho $A c1 8710000 = E1-CURRENT SAME" || { echo "BITS ho $A = E1-CURRENT DIFFER"; V=FAIL; }; done
  live ho off0 c1 8710000 $R/bits/ho_off0 > /dev/null; cmp -s <(gym $R/bits/ho_off0/c1_dbe_8710000.txt) <(gym $R/bits/ho_fm/c1_dbe_8710000.txt) && echo "BITS ho off0 = fm SAME" || { echo "BITS ho off0 = fm DIFFER"; V=FAIL; }
  REFC=${REFC:?}; RS=$R/refsrc; [ -s $RS/native/src/brain4_fmem.h ] || { mkdir -p $RS; git archive $REFC native | tar -x -C $RS; }
  grep -q "int sa, pc, ad" $RS/native/src/brain4_fmem.h && { echo "BITS ref has v2: wrong ref"; V=FAIL; }
  ( flock 9; cmake -S $RS/native -B $R/bref -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $R/bref -j$T b4_gym_lib 2>&1 | tail -1 ) 9> $R/.build.lock
  live blind fm c1 8710000 $R/bits/bl_fm > /dev/null; B4BUILD=$R/bref live blind fm c1 8710000 $R/bits/bl_fm_ref > /dev/null
  cmp -s <(gym $R/bits/bl_fm/c1_dbe_8710000.txt) <(gym $R/bits/bl_fm_ref/c1_dbe_8710000.txt) && [ "$(gym $R/bits/bl_fm/c1_dbe_8710000.txt | wc -l)" = 8 ] && echo "BITS blind fm = build without v2 SAME" || { echo "BITS blind fm = build without v2 DIFFER"; V=FAIL; }
  echo "VERDICT $V fmem2-bits"; [ $V = PASS ]; }
case $1 in
  probe) cc -O2 -I native/src native/tests/b4_fmem2_probe.c -lm -o $R/b4_fmem2_probe && $R/b4_fmem2_probe ;;
  bits) bits ;;
  live) build; live "$2" "$3" "$4" "${5:-$FRESH}" ;;
  smoke) bits || exit 3; for A in nofm fm sa pc ad all; do live blind $A c1 8710000; done; live ho all c1 8710000
    python3 native/gym/fmem2-verdict.py smoke ;;
  diag) build; bash native/gym/fmem2.sh probe | tail -1; for A in sa pc ad; do live ho $A c1 8710000; done; for A in pc all; do live blind $A c1 8710000; done; live ho all c1 8710000   # smoke 1 read (findings s.17.1): which switch costs distract and context; pc v2 on the blind 8
    python3 native/gym/fmem2-verdict.py smoke ;;
  mind) build; M=$2; for A in nofm fm sa pc ad saad; do live blind $A $M "$FRESH"; done; for A in saad pc; do live ho $A $M "$FRESH"; done   # the full read, one mind a job (s.17.2)
    python3 native/gym/fmem2-verdict.py interim ;;
  verdict) exec python3 native/gym/fmem2-verdict.py ;;
  *) echo "usage: $0 probe | bits | live SUITE ARM MINDS [BLOCKS] | smoke | verdict"; exit 2;;
esac
