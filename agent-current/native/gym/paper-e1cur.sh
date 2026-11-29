#!/bin/bash
# Paper E1-CURRENT (rule paper-e1cur = rule paper-e1 unchanged; ~/brain-grants/paper/review-2026-11-25/p0-runplan.md + native/findings/paper_e1cur.md, written before any run).
# Core: allround BATCH 4 4716503e (current Mimi, no default changed). Ten raisings of v4_meta3's recipe (native/minds/README.md, = meta5-hold.sh raise) on the CPU (bit-exact; Debian), each lived fm and nofm,
# ways dbe and d, on the three fresh blocks 8710000 8720000 8730000 and the benchmark blocks 700000 710000 720000. Minds c1..c10: seeds 400000 410000 460000 480000 8100000 8200000 8300000 8400000 8500000 8800000.
# usage: native/gym/paper-e1cur.sh raise NAME SEED0     (CPU, --cpu: never the GPU)
#        native/gym/paper-e1cur.sh live NAME [fresh|bench|both]    (CPU; nofm then fm in one job; NAME c1..c10, or m3 = the old mind native/minds/v4_meta3.b4 for the smoke)
#        native/gym/paper-e1cur.sh one NAME SEED0     (raise then live both, one job: what jobq runs)
#        native/gym/paper-e1cur.sh smoke              (timing + sanity: 2-stretch CPU raising; old m3 lived on block 700000 fm: must be near 0.51 dbe / 0.49 d)
#        native/gym/paper-e1cur.sh verdict
R=${R:-native/results/paper/e1cur}; mkdir -p $R/fm $R/nofm; W=$1; shift
T=${THREADS:-$(nproc)}; export B4BUILD=native/build/m9; B=$B4BUILD
FRESH="8710000 8720000 8730000"; BENCH="700000 710000 720000"
# the cloud copy has native/ only (no tools/): EVO from the one copy in native/tools, stop if it is empty or changed (E1 incident: dbe lived as d)
export EVO="$(bash native/tools/b4-recommended.sh EVO)"; case "$EVO" in frz=1,lr=0.000265,*) ;; *) echo "VERDICT INCONCLUSIVE paper-e1cur EVO empty or changed"; exit 4;; esac
build() { ( flock 9; cmake -S native -B $B -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $B -j$T b4_gym_lib 2>&1 | tail -1 ) 9> $R/.build.lock; [ -x $B/b4_gym_lib ] || { echo "VERDICT INCONCLUSIVE paper-e1cur build failed"; exit 2; }; }
raise() { M=$1; S=$2; build; ALL="bandit,reversal,delay,memory,sequence,nav,forage,cuereward,match,gonogo,pairs*3"
  [ -s $R/$M.b4 ] || { T0=$SECONDS; env OMP_NUM_THREADS=$T $B/b4_gym_lib --arm v4 --cpu --fams "$ALL" --curric ${CUR:-200} --share 4 --life 3000 --n 128 --seed0 $S --quiet --set "fastF=0,slowK=0,lr=0.003,ex=4,rec=1,recMerge=1,recHys=1,recS=0,exShare=1" --save $R/$M.b4.tmp > $R/train_$M.txt 2> $R/train_$M.err && mv $R/$M.b4.tmp $R/$M.b4; echo "RAISE-WALL $M $((SECONDS-T0)) s on $T threads" > $R/wall_$M.txt; }
  [ -s $R/$M.b4 ] || { echo "VERDICT INCONCLUSIVE paper-e1cur $M not raised (see $R/train_$M.err)"; exit 3; }
  echo "== raised $M seed0 $S host $(hostname) $(ldd --version | head -1) kernel CPU (--cpu)"; grep "^ROUND" $R/train_$M.txt | tail -1; cat $R/wall_$M.txt; sha256sum $R/$M.b4 | tee $R/$M.b4.sha256; }
live() { M=$1; case ${2:-both} in fresh) TBX=$FRESH;; bench) TBX=$BENCH;; both) TBX="$FRESH $BENCH";; esac
  case $M in c*) cp -n $R/$M.b4 $R/fm/$M.b4; cp -n $R/$M.b4 $R/nofm/$M.b4;; esac
  for FW in nofm fm; do FMWAY=$FW TB="$TBX" OUT=$R/$FW THREADS=$T bash native/gym/meta5-hold.sh live $M | grep -vE "^VERDICT|^INTERIM|^TABLE|^MEAN" || exit 2; done
  for FW in fm nofm; do for b in $TBX; do cmp -s $R/$FW/${M}_d_$b.txt $R/$FW/${M}_dbe_$b.txt && { echo "VERDICT INCONCLUSIVE paper-e1cur $M $FW $b dbe == d (EVO not applied)"; exit 5; }; done; done
  case ${2:-both} in fresh) TBC=$FRESH;; bench) TBC=$BENCH;; *) TBC="$FRESH $BENCH";; esac; MISS=0   # B40 incident (28 Nov): a crashed life left no file and the job still exited 0; every expected file must exist, with 10 GYM lines and a GYMSCORE
  for FW in fm nofm; do for w in dbe d; do for b in $TBC; do f=$R/$FW/${M}_${w}_$b.txt; [ -s $f ] && [ "$(grep -c '^GYM ' $f)" = 10 ] && grep -q '^GYMSCORE' $f || { echo "MISSING-LIVE $f"; MISS=$((MISS+1)); }; done; done; done
  [ $MISS = 0 ] || { echo "VERDICT INCONCLUSIVE paper-e1cur $M: $MISS lives files missing or incomplete"; exit 6; }
  for FW in fm nofm; do echo "kernel-host $(hostname) $(ldd --version | head -1)" > $R/$FW/${M}.lives-host.txt; done; }
case $W in
  raise) raise "$1" "$2" ;;
  live) live "$1" "${2:-both}" ;;
  relive) build; for M in "$@"; do live $M both; done ;;   # only the missing files are lived again (existing ones are kept)
  one) raise "$1" "$2"; live "$1" both ;;
  smoke) CUR=2 R=native/results/paper/e1cur-smoke; mkdir -p $R/fm $R/nofm; export R
    bash native/gym/paper-e1cur.sh raise s0 5300000 2>&1 | tail -8
    FMWAY=fm TB=700000 OUT=$R/fm THREADS=$T bash native/gym/meta5-hold.sh live m3 | grep -E "^== |^GYM " | tail -3
    for w in dbe d; do grep -h "^GYMSCORE" $R/fm/m3_${w}_700000.txt; done | tee $R/score.txt ;;
  livesmoke) R=native/results/paper/e1cur-smoke3; mkdir -p $R/fm; FMWAY=fm TB=700000 OUT=$R/fm THREADS=$T bash native/gym/meta5-hold.sh live m3 | grep -E "^== |^GYM " | tail -2
    for w in dbe d; do grep -h "^GYMSCORE" $R/fm/m3_${w}_700000.txt; done; cmp -s $R/fm/m3_d_700000.txt $R/fm/m3_dbe_700000.txt && echo "VERDICT FAIL dbe == d" || echo "dbe differs from d: ok"; echo "host $(hostname) $(ldd --version | head -1)" ;;
  verdict) exec python3 native/gym/paper-e1cur-verdict.py ;;
  *) echo "usage: $0 raise NAME SEED0 | live NAME [fresh|bench|both] | one NAME SEED0 | smoke | verdict"; exit 2;;
esac
