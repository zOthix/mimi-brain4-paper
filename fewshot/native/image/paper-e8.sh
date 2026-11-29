#!/bin/bash
# Rule paper-e8 (native/findings/paper_e8.md). One eye initialisation INIT (1, 2, 3) of the image line's w64 recipe: raise (exactly image-c5 / image-c4: eye of 64 and 32 filters,
# 14 x 14, failed recalls only, step 0.0003, 200 stretches of 3,000 thoughts, 32 lives one learner, background alphabets 0-24) with newborn seed 900000+INIT-1 and raising
# seed 46000+INIT (INIT 1 = image-c5's own seeds), then the reads: (a) Vinyals test classes (rotation classes, vinyals_test.bin), 5- and 20-way, 1 and 5 showings,
# LIVES problems a cell, seed 910000, the standard read (5 glances), the still mind; 5-way = the raised mind, 20-way = a newborn of that way carrying the eye (--eyefrom),
# as image-eval4; (b) Lake's 20 within-alphabet runs (lake_runs.bin, --runs 20), the 20-way mind, 1 showing, LIVES lives (LIVES / 20 a run).
# usage: INIT=1|2|3 STEP=all|raise|read native/image/paper-e8.sh   ($THREADS 32; LIVES 2000; S 200; N 32; O; B4BUILD; PAPER_COMMIT; READONLY_EYE=path to use an existing eye, smokes)
set -u; INIT=${INIT:?INIT=1|2|3}; T=${THREADS:-32}; STEP=${STEP:-all}; LIVES=${LIVES:-2000}; S=${S:-200}; N=${N:-32}; RS=${READSEED:-910000}
O=${O:-native/results/paper/e8/i$INIT}; BLD=${B4BUILD:-native/build/img}; X=$BLD/b4_omni; D=native/image/data; BIN=$D/background.bin; VT=$D/vinyals_test.bin; LR=$D/lake_runs.bin
NBSEED=$((900000 + INIT - 1)); RSEED=$((46000 + INIT)); EYE="eye=64,eye2=32"; EYEF="$EYE,eyeW=14,eyeH=14,eyeAt=1"; STILL="frz=1,lr=0,fastF=0"; M="mem=0,shw=64,shl=0"
export OMP_NUM_THREADS=$T; mkdir -p $O; echo "${PAPER_COMMIT:-$(git rev-parse HEAD 2>/dev/null)}" > $O/commit.txt
for f in $BIN $VT $LR; do [ -s $f ] || { echo "missing $f (native/image/paper-e8-prep.py)"; exit 66; }; done
if [ ! -x $X ]; then cmake -S native -B $BLD -DCMAKE_BUILD_TYPE=Release > $O/build.txt 2>&1 && cmake --build $BLD --target b4_omni -j$T >> $O/build.txt 2>&1 || { echo "build failed"; tail -5 $O/build.txt; exit 1; }; fi
ldd $X | grep -q gomp || { echo "no OpenMP in the build"; exit 1; }
sha256sum $BIN $VT $LR | cut -c1-16 > $O/data.sha
EYEFILE=${READONLY_EYE:-$O/w64.b4}
if [ $STEP != read ] && [ -z "${READONLY_EYE:-}" ]; then
  [ -s $O/w64.nb.b4 ] || $X $BIN --newborn $O/w64.nb.b4 --side 14 --seed $NBSEED --set "$EYEF" --live $STILL || exit 1
  [ -s $O/w64.b4 ] || $X $BIN --raise $S --side 14 --n $N --life 3000 --prob 50 --alo 0 --ahi 24 --seed $RSEED --load $O/w64.nb.b4 --set $STILL --mem $M --eyeteach 0.0003 --eyefail 1 --eyelive 3000 --save $O/w64.b4 >> $O/train.txt 2>> $O/train.err
  [ -s $O/w64.b4 ] || { echo "raising failed"; tail -3 $O/train.err; exit 1; }
  echo "init $INIT raised: $(grep -c ^RAISE $O/train.txt) stretch lines, $(grep -c ^RESUMED $O/train.txt) resumes; $(grep '^EYE ' $O/train.txt | tail -1 | cut -d' ' -f4-11)"; md5sum $O/w64.b4 > $O/eye.md5
fi
[ $STEP = raise ] && exit 0
[ -s $EYEFILE ] || { echo "no eye $EYEFILE"; exit 1; }
[ -s $O/read.txt ] && { echo "$O/read.txt exists: read once"; exit 1; }
$X $BIN --newborn $O/nb20.b4 --way 20 --seed $NBSEED --set "$EYEF" --live $STILL --eyefrom $EYEFILE || exit 1
for w in 5 20; do for k in 1 5; do if [ $w = 5 ]; then mind=$EYEFILE; shw=64; else mind=$O/nb20.b4; shw=128; fi
  $X $VT --fewshot $k --way $w --lives $LIVES --alo 0 --ahi 0 --seed $RS --load $mind --live $STILL --mem mem=0,shw=$shw,shl=0 | sed "s/^/vin_${w}_$k /" >> $O/read.txt; done; done
$X $LR --fewshot 1 --way 20 --pool 2 --runs 20 --lives $LIVES --alo 0 --ahi 19 --seed $RS --load $O/nb20.b4 --live $STILL --mem mem=0,shw=128,shl=0 | sed "s/^/lake_20_1 /" >> $O/read.txt
rm -f $O/nb20.b4; awk '{ for (i = 1; i <= NF; i++) if ($i == "right") print $1, "right", $(i + 1), "se", $(i + 3) }' $O/read.txt
