#!/bin/bash
# Meta5, section 20: does v4_meta3's own recipe hold on other raisings? (the public number is ONE raised mind.)
# usage: native/gym/meta5-hold.sh raise NAME SEED0 [NAME SEED0 ...]   raise v4_meta3's exact recipe (native/minds/README.md) alone on SEED0 -> $OUT/NAME.b4 (the GPU when there is one)
#        native/gym/meta5-hold.sh live NAME [NAME ...]                the benchmark's lives (native/bench_fair/v4_final_job.sh in the bench-fair tree: held-out ten, 32 lives a family,
#                                                                     blocks 700000 710000 720000, 12,000 thoughts, the CPU) in both ways: NAME_d (D + thaw), NAME_dbe (D then EVO, thaw)
# OUT: another results folder (section 21: native/results/meta5/holdsil, the same lives with D carrying self-imitation in life, the default since 2026-11-17; DWAY=nosil: as in section 20)
#        native/gym/meta5-hold.sh verdict                             native/gym/hold-verdict.py
# NAME m3 = native/minds/v4_meta3.b4 (the control: must give the benchmark's own numbers), born0 = native/results/meta5/bodyborn/born0.b4 (the recipe on 410000, raised 2026-11-16)
T=${THREADS:-$(nproc)}; export B4BUILD=native/build/m9; B=$B4BUILD; export OUT=${OUT:-native/results/meta5/hold}; mkdir -p $OUT; W=$1; shift
[ "$W" = verdict ] && exec python3 native/gym/hold-verdict.py $OUT
[ "$W" = silverdict ] && exec python3 native/gym/holdsil-verdict.py $OUT native/results/meta5/hold
mind() { case $1 in m3) echo native/minds/v4_meta3.b4;; born0) f=native/results/meta5/bodyborn/born0.b4; [ -s $f ] || f=native/minds/v4_meta3_s1.b4; echo $f;; m3s2|m3s3) f=$OUT/$1.b4; [ -s $f ] || f=native/minds/v4_meta3_s${1#m3s}.b4; echo $f;; *) echo $OUT/$1.b4;; esac; } # (born0, m3s2, m3s3 are also kept in native/minds as v4_meta3_s1, _s2, _s3: the same bytes)
[ "$W" = live ] && for M in "$@"; do f=$(mind $M); [ -s $f ] || { echo "missing input $f"; echo "VERDICT INCONCLUSIVE recipe-holds missing input $f"; exit 66; }; done
( flock 9; cmake -S native -B $B -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $B -j$T b4_gym_lib 2>&1 | tail -1; [ "$W" = raise ] && make -C $B godb4cuda > /dev/null 2>&1 ) 9> $OUT/.build.lock
[ -x $B/b4_gym_lib ] || { echo "VERDICT INCONCLUSIVE recipe-holds the build failed"; exit 2; }
if [ "$W" = raise ]; then ALL="bandit,reversal,delay,memory,sequence,nav,forage,cuereward,match,gonogo,pairs*3"
  while [ $# -ge 2 ]; do M=$1; S=$2; shift 2
    [ -s $OUT/$M.b4 ] || { OMP_NUM_THREADS=$T $B/b4_gym_lib --arm v4 --fams "$ALL" --curric ${CUR:-200} --share 4 --life 3000 --n 128 --seed0 $S --quiet --set "fastF=0,slowK=0,lr=0.003,ex=4,rec=1,recMerge=1,recHys=1,recS=0,exShare=1" --save $OUT/$M.b4.tmp > $OUT/train_$M.txt 2> $OUT/train_$M.err && mv $OUT/$M.b4.tmp $OUT/$M.b4; }
    echo "== raised $M (seed0 $S)"; grep "^ROUND" $OUT/train_$M.txt | tail -1; tail -2 $OUT/train_$M.err; [ -s $OUT/$M.b4 ] || { echo "VERDICT INCONCLUSIVE recipe-holds $M was not raised (see $OUT/train_$M.err)"; exit 3; }; done
elif [ "$W" = live ]; then [ -f tools/meta4-ways.sh ] && . tools/meta4-ways.sh   # EVO
  # paper E1 fix 2026-11-26: a jobq cloud copy has native/ only, so tools/ was missing and EVO empty (dbe lived as d: jobs 2679-2683).
  # EVO written here (tools/meta4-ways.sh, the same text as native/gym/failmem.sh); stop if it is still empty.
  [ -n "${EVO:-}" ] || EVO="frz=1,lr=0.000265,fast=38.55,ent=0.008498,ext=3.575,cPred=0.7729,cVal=1.303,noise=4.594,ar=1.633,gamma=0.97931,lam=0.87150,every=4,clip=0.7084,fastF=1.718,slowK=0.361,cons=1.873,kap=0.001024"
  case "$EVO" in frz=1,lr=0.000265,*) ;; *) echo "VERDICT INCONCLUSIVE recipe-holds EVO empty or changed"; exit 4;; esac
  export NT=${NT:-32} TB="${TB:-700000 710000 720000}" FAMS=${FAMS:-harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context}; TH="thaw=8,thawK=300"; unset V4
  for M in "$@"; do export MIND_${M}_d=$(mind $M) MIND_${M}_dbe=$(mind $M) W2_${M}_dbe="$EVO,exWhole=1"
    ARMS="${M}_d=$TH ${M}_dbe=$TH" bash native/gym/meta5-toolcause.sh $T | grep -E "^== |^GYM "; done
  python3 native/gym/hold-verdict.py $OUT interim; [ "${OUT##*/}" = holdsil ] && python3 native/gym/holdsil-verdict.py $OUT native/results/meta5/hold interim
else echo "usage: $0 raise NAME SEED0 ... | live NAME ... | verdict"; exit 2; fi
