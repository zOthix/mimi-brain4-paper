#!/bin/bash
# same call as native/gym/meta5-toolcause.sh, arm 'learn' D+sil+fm + thaw, with EVO as the second way, 1 thread
W=/tmp/e11f; cd $W
GDB="frz=1,lr=0.000104,fast=32.11,ent=0.01268,ext=9.02,cPred=0.8655,cVal=3.296,noise=1.456,ar=1.671,gamma=0.98837,lam=0.92093,every=3,clip=1,fastF=2.235,slowK=0.9914,cons=2.71,kap=0.0006928,exWhole=1"
S="$GDB,sil=4,silP=0.025,silW=0.05,silV=0.01,thaw=8,thawK=300"
EVO="frz=1,lr=0.000265,fast=38.55,ent=0.008498,ext=3.575,cPred=0.7729,cVal=1.303,noise=4.594,ar=1.633,gamma=0.97931,lam=0.87150,every=4,clip=0.7084,fastF=1.718,slowK=0.361,cons=1.873,kap=0.001024"
FAMS=${FAMS:-harlow,maze,probreversal,distract,tool,detour,watermaze,observe,bandit4,context}
B4_FMEM_LOG=1 B4_FMEM="pos=0,keep=1,slots=65536,k=1.5" B4M_WAY2="$EVO,exWhole=1" native/build/b4_gym_lib --arm modes --mset force=1 --pset rh=1,K=8,depth=2,tK=4,tW=1 --load native/minds/v4_meta3.b4 --set "$S" --fams $FAMS --n ${NT:-2} --life ${LIFE:-12000} --seed0 800000 --threads 1 --quiet > /tmp/e11f/out.txt 2> /tmp/e11f/err.txt
grep B4CNT /tmp/e11f/err.txt; grep -c FMEMLIFE /tmp/e11f/err.txt; grep FMEMLIFE /tmp/e11f/err.txt | head -30; grep "^GYM" /tmp/e11f/out.txt | head
