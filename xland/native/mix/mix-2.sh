#!/bin/bash
# Probe mix-2 (native/findings/brain_v4_allround.md s.3): the gym twin, the binding twin, the mixed mind at the same compute, and
# the mixed mind at twice (D); then every mind read lived and still on fresh draws, a newborn beside them.
# usage: native/mix/mix-2.sh        ($O: results dir; S: stretches, 24; B4BUILD)
set -u; O=${O:-native/results/mix/mix2}; BLD=${B4BUILD:-native/build/mix}; S=${S:-24}; X=$BLD/b4_mix; mkdir -p $O
cmake -S native -B $BLD -DCMAKE_BUILD_TYPE=Release > $O/build.txt 2>&1 && cmake --build $BLD --target b4_mix -j6 >> $O/build.txt 2>&1 || { echo "build failed"; exit 1; }
r() { [ -s $O/$1.b4 ] || OMP_NUM_THREADS=4 $X --raise $3 --gym $2 --seed $4 --save $O/$1.b4 > $O/train_$1.txt 2>&1; }
for s in 1 2; do sd=510000$s
  r G$s 32 $S $sd & r I$s 0 $S $sd & wait
  r M$s 16 $S $sd & r D$s 16 $(( 2 * S )) $sd & wait; done
: > $O/read.txt
for how in "lived frz=1,lr=0.0003,fastF=3" "still frz=1,lr=0,fastF=0"; do set -- $how
  OMP_NUM_THREADS=8 $X --read 1 --lives 64 --seed 5900000 --live $2 | sed "s/^/$1 nb /" >> $O/read.txt
  for m in G1 G2 I1 I2 M1 M2 D1 D2; do OMP_NUM_THREADS=8 $X --read 1 --lives 64 --seed 5900000 --load $O/$m.b4 --live $2 | sed "s/^/$1 $m /" >> $O/read.txt; done; done
grep -E "gym_all|bind" $O/read.txt
