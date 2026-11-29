#!/bin/bash
# v4_final_job.sh ARM -- brain v4 lives on the held-out ten (12,000 thoughts, 32 lives a family, seeds 700000 (the baselines' lives), 710000, 720000).
# ARM: d (v4_meta3, D + thaw), dbe (v4_meta3, D then EVO, thaw; the best way of living; CONFIRMED entry) |
# A new brain (e.g. the router) is added as another case here with the same OUT, NT, TB, FAMS, TH, so it is scored on exactly these lives.
# Results: native/results/bench_fair/v4final/<arm>_<seed>.txt
T=${THREADS:-$(nproc)}; export B4BUILD=native/build/bf; ARM=$1
for f in native/minds/v4_meta3.b4; do [ -s $f ] || { echo "missing input $f"; exit 66; }; done
cmake -S native -B $B4BUILD -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $B4BUILD -j$T b4_gym_lib 2>&1 | tail -1
[ -x $B4BUILD/b4_gym_lib ] || { echo "build failed"; exit 2; }
. tools/meta4-ways.sh   # EVO (exWhole added below)
export OUT=${OUT:-native/results/bench_fair/v4final} NT=${NT:-32} TB="${TB:-700000 710000 720000}" FAMS=${FAMS:-harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context}
TH="thaw=8,thawK=300"
case $ARM in
  d) export ARMS="d=$TH";;
  dbe) export ARMS="dbe=$TH" W2_dbe="$EVO,exWhole=1";;
  *) echo "unknown arm $ARM"; exit 2;;
esac
bash native/gym/meta5-toolcause.sh $T | grep -E "^== |^GYM "
