# Paper E2 learn-why (paper worker #10, 2026-11-28)

Questions (board todo LEARN-WHY E2): why does the failure memory hurt on the blind families (bandit3 most), and why are absolute
scores so low? Is the scoring right, and does a fixed act beating everyone mean a scoring or task-design problem?
Diagnosis only: no paper number changes. Files: native/results/paper/e2/why/ (job 3518, AWS on-demand, 58 s an arm) and why/const/.

## 1. Bug check first: no bug found in the scoring or the agent's read
- The E2 read is repeatable: job 3518 relived m3 / dbe / block 8710000 with and without the failure memory; the GYM lines are the
  SAME bits as native/results/paper/e2/{fm,nofm}/m3_dbe_8710000.txt (SUMMARY.txt, SAMEBITS fm SAME, nofm SAME).
- The scoring matches the sealed spec: `native/gym/e2_const.c` (new, no learner) lives fixed acts through the same gym_init/gym_step/
  gym_result path; all-zero act bandit3 0.278, cuemap5 0.125, sequence4 0.013, all others about 0 (INTEGRATION.md measured 0.276 / 0.127 /
  0.014 on another block). Seeds: the agent's life i is gym seed rng_mix(B + i, 0), the baselines' is B + i (ho_run.py / gymenv.c), so
  agent and baselines live different (same-distribution) lives; that is by design, not a bug, but worth one sentence in the methods.
- GYM_MAXP 1024 problems and GYM_MAXTR 8192 trials: no family exceeds the problem cap (oracle max 400 a life); the trial cap only
  affects accLast (the "right at end" column), never eff.

## 2. Why a fixed act scores 0.28 on bandit3 (task design, not a bug)
bandit3: 3 arms, the best one pays 0.8; `next_problem` always draws a DIFFERENT best arm. A fixed arm is the best arm in about a third of
the problems, meets 17 of 20 at trial 17 (eff 1 - 17/120 = 0.86) and scores 0 in the others: 0.86 / 3 = 0.28. A learner that explores
pays trials in every problem; with C=17 of W=20 it must also exploit at 85% inside the window. Likewise cuemap5: one fixed side is right
for all 5 cues in about 1 of 16 problems. So on these two families "no learning" has a floor of 0.28 / 0.13 and a real learner must beat it.

## 3. The best baseline's bandit3 score is a fixed act
Matching every baseline life list to the fixed-act life lists (same seeds, 4 decimals; why/const/MATCH.txt):
PPO bandit3: 27 of 30 (model x block) reads are, life for life, IDENTICAL to a fixed act (mean 0.262); the other 3 average 0.100.
PPO sequence4 18 of 30 fixed; RL2-no-action bandit3 6 of 30; recurrent PPO 0 of 30 (0.198, still a near-fixed act level).
So PPO's pooled 0.057 carries 0.262 / 8 = 0.033 from a fixed act on bandit3. Without bandit3 (report only, not a rule): agent fm 0.072
over the other 7 families vs PPO 0.028. RL2-no-action sampled acts (already in the E2 files) equal its det read (0.0435 vs 0.0438).

## 4. Why the failure memory hurts: its "nothing changed" failure fires on every thought when the senses stand still
brain4_fmem.h counts an act of size > 0.2 as a FAILURE when nothing sensed changed after it (meant for a body against a wall). The blind
families with one-thought trials and repeated cues have senses that do not change between thoughts (bandit3: slot 1 = 0.5 always; the
felt reward slots are skipped). Store counts a life (job 3518, FMEMSUM):
| family | "nothing changed" failures | felt-loss failures | acts leaned |
|---|---|---|---|
| bandit3 | 11,473 of 12,000 thoughts | 6,926 | 11,999 |
| cuemap5 | 2,277 | 4,221 | 11,994 |
| sequence4 | 3,169 | 6,323 | 11,996 |
| linearrule / relevantfeature (fresh inputs every trial) | 0 | 4,863 / 5,119 | 46 / 89 |
Effect of switching that failure off (still=100), same mind, block and lives (eff):
| arm | bandit3 | cuemap5 | relfeat | delaymatch | hiddengoal | cuecorner | seq4 | linrule | mean |
|---|---|---|---|---|---|---|---|---|---|
| fm (E2) | 0.028 | 0.151 | 0.087 | 0 | 0.056 | 0.005 | 0.013 | 0.150 | 0.061 |
| nofm | 0.184 | 0.120 | 0.084 | 0 | 0.060 | 0.004 | 0.016 | 0.164 | 0.079 |
| fm without "nothing changed" | 0.094 | **0.565** | 0.087 | 0 | 0.101 | 0.004 | 0.015 | 0.150 | **0.127** |
| fm "nothing changed" only (nr=0) | 0.030 | 0.030 | 0.084 | 0 | 0.039 | 0.007 | 0.031 | 0.164 | 0.048 |
| fm fading (keep 0.9995) | 0.030 | 0.164 | 0.084 | 0 | 0.068 | 0.001 | 0.010 | 0.155 | 0.064 |
One mind (m3), one block: a diagnosis, not a result. Paid vs failed situations: the memory pays where the "where" key changes with the
problem's cue and a wrong act brings a felt loss (cuemap5, and with the false failure removed it pays 4.7x nofm there); it fails where the
key never changes (bandit3: one key for the whole life, every act stored as failed, and the 20% unpaid pulls of the best arm add felt
losses to the right arm too, with pos=0 nothing ever counts it as paid), and it leans only act[0..1] while bandit3/delaymatch/sequence4
read the argmax of all three. Fading does not help (problems switch every 27-120 thoughts; 0.9995 is a half-life of ~1,400).
Remaining bandit3 harm without the false failure (0.094 vs 0.184): felt-loss failures on a stochastic arm, failures only (pos=0).

## 5. Why absolute scores are low for everyone
- The criteria are near-deterministic windows (17/20, 22/24, 19/20, 14/15, 27/30); score 0 unless met. The agent's last-quarter
  accuracy is well above chance but below the window: cuemap5 0.65, relevantfeature 0.59, linearrule 0.61 (chance 0.5), so most
  problems never meet the criterion. Its act noise in life (EVO way, noise 4.6) is high for 1-thought trials.
- Memory families (delaymatch, sequence4) are ~0 for every method, agent included: nothing tested learns a 1-3 thought delay here.
- cuecorner (7x7 field, 12 moves, a named corner) ~0 for all.
Not a scoring bug; a property of strict criteria plus within-life exploration. The reader should see the fixed-act floor beside each family.

## 6. Generic brain fixes proposed (for the Mimi lines, NOT paper-only; board todos)
1. "Nothing changed" is a failure only where acts are known to change the senses: gate it by the body map's learned act effect
   (native/src brain4_body.h: "how my acts change my senses"), or by this key's own history (senses changed after acts here before).
   No task names, one rule. Predicted: removes the bandit3/cuemap5 harm and keeps the wall/edge use on maze/detour (where E1's gain is).
2. Lean all act dimensions the task uses, not only the first two (sector over act[0..1] misses argmax reads of act[2]).
3. In places with stochastic outcomes, store paid as well as failed (pos > 0) so a mostly-paying act is not pushed away by its losses.
Each needs the held-out ten (E1's gain lives on maze/detour) AND the blind 8, paired, on the current BATCH core before it is adopted.
