# E2 blind families: integration into the two harnesses (2026-11-26)

The 8 sealed families (`families.c`, `blind_family.h`, `SPEC.md`, `README.md`, `check.c`, `SEAL.txt`, `BRIEF.md`) are not changed. Nothing was learned
with them: only a random policy and a constant-zero policy were run (below), never a mind or a learner.

## Files and functions
Both branches (`paper-e1-e2` off `paper-e1` 73596b6d, `paper-e34-e2` off `paper-e34` b088beb6; to be merged by the lead):
- `native/gym/gym_blind.c` (new): `gym_blind_init(Gym*, fam, seed)` and `gym_blind_step(Gym*, act)`. Included in the `gym` library (CMake), and in the
  `libgymenv.so` build line of `native/bench_fair/setup_env.sh` (paper-e34 side) together with `native/gym/blind/families.c`.
- `native/gym/gym.h`: the 8 enum values `GF_BANDIT3 .. GF_LINEARRULE` appended just before `GF_N`; a pointer `void *bst` (the family's state) at the end of `Gym`; the two prototypes.
- `native/gym/gym.c`: 8 table entries appended at the END of `GYM_FAMS` (heldout 2, cont 0, W/C/cap as sealed); a one-line early return in `gym_init_parts`
  (`fam >= GF_BANDIT3`), one in `gym_step`, and `free(g->bst)` in `gym_free`. `gym_blind_init` aborts if the table's name/W/C/cap or the 24/3 sizes differ from the sealed family.
- paper-e34 only: `native/bench_fair/ho_run.py` got a flag pair `--score_model ZIP --fams A,B,..` (see the commands).

## Names
Blind names are used as they are; none collides with a gym name (gym has `bandit`, `bandit4`, `sequence`, ...). So no `b_` prefix was needed. Mapping:
bandit3, cuemap5, relevantfeature, delaymatch, hiddengoal, cuecorner, sequence4, linearrule -> the same names. heldout=2: in no `train`/`heldout`/`all` set, lived only when named in `--fams` (e.g. `--fams bandit3,cuemap5`).

## Senses, acts, reward
- Senses: the gym's layout is already 24 floats with slot 0 = bias, slots 6/7 = RP/RN (`GO_BIAS`, `GO_RP`, `GO_RN`). Identical to SPEC. After each step the adapter sets slot 0 = 1, slot 6 = max(r,0), slot 7 = max(-r,0) of the reward felt that thought (this is `check.c`'s order); the family writes 0 there. The other 21 slots are the family's own, as written.
- Acts: 3 per thought, clamped to [-1,1] by the adapter (NaN taken as 0), then given to the family. Gym has 3 acts; no mapping needed.
- Reward: the family's `BFStep.reward`, clamped to [-1,1] (never needed; the check below saw all rewards inside), returned by `gym_step` as for every family. The gym's reward range is [-1,1]; same as SPEC. `GYM_VARY` never touches these families.
- Life: 12,000 thoughts is the drivers' `--life`/`life` default; the adapter does not fix it (the paper's lives use 12000).
- The life seed: `(gym seed << 8) | index of the family (0..7)`, so one gym seed gives the same life of a family in both harnesses.

## Scoring as implemented
Trials and problems follow SPEC exactly in the check.c order: after `step`, if `trial_end`, the trial is recorded; the problem is met at the first trial where C of the last W are right (trials to criterion = that trial's number in the problem); `next_problem` is called when the criterion was met and `extra` more trials have passed, or when the problem reaches `cap` trials. The record goes into the gym's own per-problem fields, and the gym's `gym_result` computes `eff`: per problem 1 - trials_to_criterion/cap (0 if never met, or met at the cap), then the MEAN over the life's problems; the drivers then average over lives (per life first, then over lives). A problem still open at the life's end (criterion not met, fewer than `cap` trials) is LEFT OUT when the life has an earlier problem (check.c leaves it out; SPEC is silent), and counts 0 only when it is the life's only problem. A met problem whose `extra` trials were not finished counts with its efficiency. Difference to check.c: check.c pools all problems of all lives; the gym averages per life, so numbers differ slightly. Per-trial storage keeps the first 8192 trials of a life (only `accLast`, not the efficiency, reads it).

## Bit identity of the existing families (before = origin heads, after = with the adapter)
- paper-e1: `b4_gym_lib --arm modes --mset force=1 --pset rh=1,K=8,depth=2,tK=4,tW=1 --load native/minds/v4_meta3.b4 --fams harlow,maze --n 4 --life 3000 --seed0 700000 --threads 4 --quiet`, stdout of before and after compared byte for byte after blanking the two wall-clock fields `habit_s` and `planner_s` (they differ between two runs of the same binary): **SAME** (checked twice, in the working tree and in the final worktree).
- paper-e34: 20 old families x {GymLife, RL2Life} x 2500 thoughts through the real python path (`gymbandit.py` on `libgymenv.so` built with the old and the new gym), a pseudo-random act stream, every observation, reward and `result()` hashed (sha256 151491fd...29a3 both): **SAME**.

## Random and constant policy through the adapter (no learner; 32 lives x 12,000 thoughts, built with ASan+UBSan, no error, all senses in [-1,1], slots 0/6/7 as required)
Mean per-life efficiency (our scoring), random act uniform in [-1,1] / all-zero act:
bandit3 0.0000 / 0.2764; cuemap5 0.0002 / 0.1267; relevantfeature 0.0004 / 0.0003; delaymatch 0.0000 / 0.0000; hiddengoal 0.0000 / 0.0000; cuecorner 0.0000 / 0.0000; sequence4 0.0000 / 0.0139; linearrule 0.0000 / 0.0000.
Random is about 0 everywhere, as in README. The constant-zero act is NOT near 0 on bandit3 (0.28: it always takes arm 0, which is the best arm in a third of the problems) and cuemap5 (0.13: all cues answered the same way is right in 1 of 16 problems): a learner that collapses onto a constant act can score like this by luck of the draw; it is a property of the families, not of the adapter, and nothing was changed. The driver's own random arm (`b4_gym_lib --arm rand`, 32 lives) gives `eff` 0.000 on all 8.

## Sealed files after the work (equal to SEAL.txt; both branches)
```
9d5db5af7bbc301eeec2b35afd254d598499b4193271aa96fbe12bcd7ee8c82f  families.c
54dc985c654ab7fdcbb7ed11ae941168269364dd4827551dd2834c6571daedbe  README.md
95de2b740eff22b7ca85a8e51c30a3549461ce1b1a44cd7ca5ebf329f91b444e  check.c
5b8a568d8d2556f4510c45befa3004c324893fa2d714583c94c9bbddeb7f645a  blind_family.h
71d9b521a9a290e09d981b6339da759420d1fac555c9822e1cddc55da8ba2fd0  SPEC.md
```
No crash or interface error was found in `families.c`; no adapter-side workaround was needed.

## Commands to live one mind on the 8 families on one block
Families: `bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule`.
- Our gym (paper-e1 line; run from the worktree root; `meta5-hold.sh live` reads `FAMS`, `TB` (block seed0), `FMWAY` fm|nofm, `OUT`):
  `FAMS=bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule FMWAY=fm TB=8740000 OUT=native/results/paper/e2/fm bash native/gym/meta5-hold.sh live m3`
  (the `paper-e1.sh live` wrapper has the blocks fixed in it; this is its inner call). 32 lives per family, 12,000 thoughts. Lines `GYM <name> ...` give the per-family efficiency; `GYMSCORE heldout` is -1 (the families are in no set), so read the per-family lines.
- Baselines (paper-e34 line): train/save as before with `--save_model 1`, then
  `python native/bench_fair/ho_run.py ALG CID SEED final 1 --score_model PATH/model.zip --fams bandit3,cuemap5,relevantfeature,delaymatch,hiddengoal,cuecorner,sequence4,linearrule --blocks 8740000 --out OUTDIR`
  (ALG ppo -> PPO; rppo, rl2, rl2na -> RecurrentPPO; add `--fmem 1` if the model was trained with the failure memory; needs `GYMENV_LIB` on a `libgymenv.so` built by the new `setup_env.sh`). Writes `OUTDIR/final/score_<zip name>.json` (per family, per life efficiency, deterministic and, for rl2, sampled acts), no training. Tested only with a 2048-step PPO on old families `bandit,sequence`. The committed `native/bench_fair/libgymenv.so` was NOT rebuilt; `setup_env.sh` rebuilds it.
