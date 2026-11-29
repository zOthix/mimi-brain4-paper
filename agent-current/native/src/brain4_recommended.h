// The one copy of brain v4's recommended settings (2026-11-25 cleanup; native/findings/brain_v4_clean.md). C reads them through
// b4_recommended() and b4_recommended_steps() (brain4.h); shell and Python read this file (native/tools/b4-recommended.sh NAME, or the
// "#define B4_RECOMMENDED_NAME \"...\"" lines directly). Change a recommended setting here and nowhere else.
#ifndef BRAIN4_RECOMMENDED_H
#define BRAIN4_RECOMMENDED_H
// The D way's evolved steps (chain D, best on validation: GDB of native/findings/brain_v4_meta4.md), as found.
#define B4_RECOMMENDED_STEPS "frz=1,lr=0.000104,fast=32.11,ent=0.01268,ext=9.02,cPred=0.8655,cVal=3.296,noise=1.456,ar=1.671,gamma=0.98837,lam=0.92093,every=3,clip=1,fastF=2.235,slowK=0.9914,cons=2.71,kap=0.0006928"
// D: the steps with exWhole=1 (native/minds/README.md), the recommended way to read a raised mind (v4_meta3.b4).
#define B4_RECOMMENDED_D B4_RECOMMENDED_STEPS ",exWhole=1"
// Self-imitation in life (brain_think.md s.10) and new-sense thaw (meta5 s.13), on in the D reads since 2026-11-17 / 2026-11-19.
#define B4_RECOMMENDED_SIL "sil=4,silP=0.025,silW=0.05,silV=0.01"
#define B4_RECOMMENDED_THAW "thaw=8,thawK=300"
// The whole recommended kernel string: D + self-imitation + thaw (what b4_recommended() returns).
#define B4_RECOMMENDED B4_RECOMMENDED_D "," B4_RECOMMENDED_SIL "," B4_RECOMMENDED_THAW
// Beside the mind (not kernel settings): the whole-life failure memory (brain4_fmem.h, B4_FMEM text) and the second way EVO (b4m_ways).
#define B4_RECOMMENDED_FMEM "pos=0,keep=1,slots=65536,k=1.5"
#define B4_RECOMMENDED_EVO "frz=1,lr=0.000265,fast=38.55,ent=0.008498,ext=3.575,cPred=0.7729,cVal=1.303,noise=4.594,ar=1.633,gamma=0.97931,lam=0.87150,every=4,clip=0.7084,fastF=1.718,slowK=0.361,cons=1.873,kap=0.001024"
// The sense-making loop beside the mind (brain4_sense.h; brain_v4_sense.md s.22a, s.23), on by default since 2026-11-26 (user decision):
// the loop alone, no merge, residual, schemas or acting. A program that carries the loop (b4_gym, the word world) gives it to a newborn when
// its B4_SENSE is unset; B4_SENSE=0 (or sm=0) turns it off. A loaded mind keeps what its file says (B4Set sense).
// BATCH 2 (2026-11-26, rule b2-nul PASS, brain_v4_sense_cost.md s.7b): the loop looks back as far as it needs (deep=1: need-driven bands,
// no depth cap, a search that finds nothing hands off to exploration) and judges each guessed link against the right chance of a hit by
// luck in its own window (nul=1). B4_SENSE=sm=1 gives the BATCH 1 form.
#define B4_RECOMMENDED_SENSE "sm=1,deep=1,nul=1"
// The raising recipe (gym default, v4_meta3): newborn settings, blended every 4 thoughts (b4_gym --share 4).
#define B4_RECOMMENDED_RAISE "fastF=0,slowK=0,lr=0.003,ex=4,rec=1,recMerge=1,recHys=1,recS=0,exShare=1"
#endif
