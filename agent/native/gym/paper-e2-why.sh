#!/bin/bash
# Paper E2 learn-why (paper worker #10, 2026-11-28). Diagnosis only: no paper number comes from here.
# Question: why does the failure memory (fm) hurt on the blind families, bandit3 most (fm 0.030 vs nofm 0.182)?
# Guess (brain4_fmem.h): its "failed" outcome counts every act of size > still (0.2) after which NOTHING sensed changed. In bandit3 the
# senses never change (slot 1 = 0.5, slots 6/7 are skipped), so EVERY act is stored as a failure in the one key of the life, for the whole
# life (keep=1), and the lean (k=1.5) pushes act[0], act[1] away from all arms it ever used. act[2] is not leaned; argmax reads all three.
# Arms (mind m3 = native/minds/v4_meta3.b4, way dbe exactly as paper-e2.sh / meta5-hold.sh live, block 8710000, 32 lives, 8 families):
#   fm      the E2 failure memory (must give the SAME GYM lines as native/results/paper/e2/fm/m3_dbe_8710000.txt)
#   nofm    none                  (must give the SAME GYM lines as native/results/paper/e2/nofm/m3_dbe_8710000.txt)
#   nostill fm without the "nothing changed" failure (still=100: no act is that big), felt losses only
#   nonr    fm with the "nothing changed" failure only (nr=0: felt losses not stored)
#   fade    fm forgetting (keep=0.9995 a thought, the store's default) instead of keeping the whole life
# B4_FMEM_LOG=1: per life, the store's counts (still, paid, failed, biased) on stderr.
# usage: bash native/gym/paper-e2-why.sh [threads]
T=${1:-16}; R=native/results/paper/e2/why; mkdir -p $R; E2=native/results/paper/e2
export B4BUILD=native/build/m9; B=$B4BUILD
( flock 9; cmake -S native -B $B -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C $B -j$T b4_gym_lib 2>&1 | tail -1 ) 9> $R/.build.lock
[ -x $B/b4_gym_lib ] || { echo "build failed"; exit 2; }
. tools/meta4-ways.sh 2>/dev/null; [ -n "${EVO:-}" ] || EVO="frz=1,lr=0.000265,fast=38.55,ent=0.008498,ext=3.575,cPred=0.7729,cVal=1.303,noise=4.594,ar=1.633,gamma=0.97931,lam=0.87150,every=4,clip=0.7084,fastF=1.718,slowK=0.361,cons=1.873,kap=0.001024"
case "$EVO" in frz=1,lr=0.000265,*) ;; *) echo "EVO changed"; exit 4;; esac
FMREC="pos=0,keep=1,slots=65536,k=1.5"
export NT=32 TB=8710000 FAMS=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule OUT=$R B4_FMEM_LOG=1
ARMS=""; for A in fm nofm nostill nonr fade; do export MIND_$A=native/minds/v4_meta3.b4 W2_$A="$EVO,exWhole=1"; ARMS="$ARMS $A=thaw=8,thawK=300"; done
export FMEM_fm="$FMREC" FMEM_nofm=0 FMEM_nostill="$FMREC,still=100" FMEM_nonr="$FMREC,nr=0" FMEM_fade="pos=0,keep=0.9995,slots=65536,k=1.5"
ARMS="${ARMS# }" bash native/gym/meta5-toolcause.sh $T | grep -E "^== |^GYM "
# same-bits check of the two E2 arms (GYM lines only; MODES carries wall-clock fields)
for W in fm nofm; do if cmp -s <(grep ^GYM $R/${W}_8710000.txt) <(grep ^GYM $E2/$W/m3_dbe_8710000.txt); then echo "SAMEBITS $W SAME"; else echo "SAMEBITS $W DIFFER"; fi; done
for A in fm nofm nostill nonr fade; do grep ^FMEMLIFE $R/${A}_8710000.txt.err | awk -v a=$A '{n[$2]++; st[$2]+=$5; pd[$2]+=$7; fl[$2]+=$9; bi[$2]+=$11} END {for (f in n) printf "FMEMSUM %s %s lives %d still %.0f paid %.0f failed %.0f biased %.0f (a life)\n", a, f, n[f], st[f]/n[f], pd[f]/n[f], fl[f]/n[f], bi[f]/n[f]}' | sort; done
