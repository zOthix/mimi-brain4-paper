# Paper advised runs R1 / R3 / R2: rules, predictions, verdicts (paper worker #11, from 2026-11-28)

Plan and cost: paper-e1 `native/findings/paper_advised_runs_plan.md` (worker #10). Coordinator OK 2026-11-28: order R1, R3, R2; AWS free
credits only; max_usd from `jobq plan`. Rules and predictions below are written and committed BEFORE the jobs of that run are sent.
Paper claims are not changed here; wording needs go to RESULTS-FEED (paper-rewrite `docs/paper/rewrite/RESULTS-FEED.md`).

## R1. Baselines re-scored with sampled acts (rule paper-r1, written 2026-11-28 before any R1 job)

Code (branch paper-e34): `ho_run.py --sample 1` gives ppo/rppo the sampled-act read ('sto') that rl2/rl2na already had (torch seeded
seed*7+1 AFTER the deterministic read, as for rl2; default 0 = old bits). Job script `native/bench_fair/paper_r1score.sh SEED SET`,
verdict `native/bench_fair/paper_r1_verdict.py`. No training, no tuning: the saved 77M finals of E4a and E3 (seeds 101-110).
Sets: e4a-held (E4a finals on the held-out ten), e4a-blind (the same on the 8 blind families), e3-held (E3 finals = the same learners
with the failure memory, ppo k=3, rppo k=3, rl2na k=1.5 from paper/e3/pick.json, on the held-out ten), e3-blind (E3 finals on the
blind 8, never scored there before). Fresh blocks 8710000 8720000 8730000, 32 lives a family, 12,000 thoughts; 40 jobs (10 seeds x 4 sets).

Rule paper-r1:
1. Bits check first. The deterministic read of every model must equal, life for life, the stored one: e4a-held vs the E4a final JSON
   (ckpt 77M, blocks), e4a-blind vs the E2 score files (paper/e2/base), e3-held vs the E3 final JSON (ckpt 77M, blocks). e3-blind has no
   stored read. Any difference: VERDICT INCONCLUSIVE paper-r1 (bits), no further read.
2. A seed's score per mode = mean over the 3 blocks of the block score (det = 'score', sampled = 'sto.score'); a baseline's mean = mean
   over its 10 seeds (se beside). Each baseline's ENTRY on a suite = max(det mean, sampled mean). This max is taken on the test blocks, in
   the baselines' favour (it is generous, not a tuning step), and the paper's best baseline on a suite becomes the highest entry.
3. Held-out ten (E1): the E1 rule re-applied with the new best entry over the E4a finals: PASS if the lower end of the ten raisings'
   t_9 95% CI (fm/dbe fresh, E1 VERDICT.txt TABLE line: CI 0.480-0.515, lowest 0.447) is above it and every raising is above it; FAIL if
   the lower end is at or below; INCONCLUSIVE otherwise. E1-CURRENT is reported beside, not tested here.
4. Blind 8 (E2): the E2 rule re-applied with the new best entry over the E4a finals (raisings fm/dbe: CI 0.065-0.070, lowest 0.063):
   PASS / FAIL / INCONCLUSIVE exactly as E2.
5. With the failure memory (E3): the same two tests with the E3 finals' best entry, reported as secondary lines (E3's own rule compared
   memory-on vs memory-off per algorithm; the det-vs-sampled table for E3 is reported whatever happens).
6. Reported whatever the verdict: per baseline, suite and mode the mean, se and per-family means; the change det -> sampled.

Prediction (worker #11, before any R1 job): bits check PASS; rl2na sampled = det within 0.002 on every suite (known on the blind 8);
ppo/rppo sampled within 0.01 of det on the held-out ten; on the blind 8 sampled at or below det for ppo (its bandit3/cuemap5 scores come
from a fixed act, which noise can only spoil); held-out (3) PASS and blind (4) PASS. No prediction for the E3 sampled reads beyond
"within 0.03 of det". These are predictions, not claims.

## R3. E6 stack vs reset library, 10 fresh seeds, both arms fresh on one machine (rule paper-e6c, written 2026-11-28 before any R3 life)

Checks first (no run):
- Jobs 1403-1405 (stackW 31-33, the stack side of E6's C) ran on AWS c6a.2xlarge (aws-spend.txt: job=fightseeds/stack-ERHEA_PI-3x,
  us-east-2), submitted from the laptop's brain4-stack worktree; so not laptop-libm bits (B22), but a different job, day and VM from the
  reset side (2744-2746). ERHEA_PI thinks by the wall clock, so cross-job pairs are not clean. R3 lives both arms fresh.
- Fresh seeds: every fight result path in every worktree and every branch tree, on the laptop (6,073 paths) and on lab-server (19,442 paths),
  searched for a seed token s<N> with N mod 100 in 51..60 (N < 1000): none. Seeds 51-60 (fights at 51..60 + 100 (l-1), l = 1..8) are unused.

Design: paper-e6-stack (core 04aa8bb3 = stackW 31-33's core; native/src unchanged since), script `native/fight/paper_e6c_pair.sh S 8 100
e6c2` = `run_stack.sh S 8 100 e6c2 ERHEA_PI tsW stackW` unchanged: the two arms side by side on ONE machine on the same game seeds (the rule
skill-fight-stack's own design, as seeds 26-28 were). One job a seed, 16 threads (each arm has about the 8 vCPU it had alone in E6),
--exact, AWS. Seeds 51-60. 100 rounds a fight, input-sync (the game waits for both), ZEN v ZEN, as E6.

Rule paper-e6c: per seed W = mean over fights 2-8 of the rounds won in the fight's last third (rounds 67-100, of 34; a draw is not won),
H the same for the mean health difference; d = stackW - tsW per seed; over the 10 seeds the mean of d and its 95% t interval (t_9 = 2.262).
PASS if W's interval is above 0, FAIL if below 0, INCONCLUSIVE otherwise or if any of the 10 seeds is missing a whole fight. H gets its own
word beside it (secondary, never changes the word). Read with paper-e6's own verdict script, unchanged:
`python3 native/fight/paper_e6_verdict.py --c results/fight/e6c2 --cref results/fight/e6c2 --seeds-c 51,52,...,60` (cell c code: both arms
from the one dir). Machine: every seed's machine file must say the same instance type; a seed on another type is reported, and the read is
also given without it (secondary). E6's C (3 seeds, cross-job) stays as it was; R3 is reported beside it, not pooled with it.

Prediction (worker #11, before any R3 life): PASS, mean d about +3 to +6 rounds of 34 (E6 C: +3.3 [-7.9, +14.5] on 3 seeds; seeds 26-28
side by side: stackW about 93 vs tsW about 70 whole-fight rounds won of 100 in fights 2-8). A prediction, not a claim.

## R2. Baselines with a matched plastic pathway (rule paper-r2, written 2026-11-28 before any R2 run)

Why: our agent adapts in life through its fast links (a linear map from the 24 senses straight to the 3 act means, E = 4 maps, 288 weights,
zero each life, moved by an Adam-normalised policy-gradient step on the felt reward; deployed with no decay, fdec = 0; the slow net frozen,
frz=1); the baselines adapt only through recurrent state. Does a baseline given the same kind of plastic pathway close the gap?

Code (paper-e34): `native/bench_fair/fastmap.py` (the pathway, its full rule in the docstring) and `ho_run.py --fast SETTINGS` (default off =
old bits), `--zero_learner 1` (the pathway alone, a learner that sends 0). The pathway sits between the learner's act and the task in training
AND scoring (as the failure memory did in E3): a = clip(u + W s + sig eps); in life, every thought, REINFORCE on the felt reward of the last
act with a running-mean baseline (beta 0.01) and an eligibility trace (lam 0.92093 = ours, way D), Adam step eta; W, trace, baseline and Adam
moments zero at every new life. One map of 72 weights (ours 288 in 4 heads). Its own exploration noise sig (so it explores when the
learner's acts are deterministic). Default eta 0.0025 a thought = ours (way D: lr*fast*fastF 0.00746 an update, an update every 3 thoughts).
Sanity (laptop, no claim): a learner that sends 0 plus the pathway, 4 lives x 3000 thoughts: eta 0 scores 0.000 on bandit, cuereward, gonogo,
probreversal, bandit4; eta 0.0025: 0.240 0.281 0.205 0.270 0.166; eta 0.0075: 0.288 0.327 0.390 0.497 0.301 (the pathway learns on its own).

Learners: ppo c14 and rppo c14 (the E4a winners; no failure memory). Scripts: `paper_r2_submit.py smoke|s|x|f|sc`, `paper_r2.py pick|verdict`,
`paper_r2_score.sh`, `paper_r2_zero.sh`, `smoke_r2.sh`.
- Search: eta in {0.00075, 0.0025, 0.0075, 0.025} (0.3, 1, 3, 10 x ours; 10 x added to the plan's grid because the sanity read rose up to
  3 x) x sig in {0.1, 0.3} x seeds 1-3, 5M, tune mode (7 tuning families, scored det on the 3 validation families, block 500000), as E3's search.
  Pick per algorithm: highest 3-seed mean (missing = 0); ties to the smaller se, then the defaults, then the smaller eta. A pick on the top
  edge (0.025) runs one extension row eta 0.075 (both sig, 3 seeds) and picks again; nothing goes on to finals before.
- The pathway alone: the same grid on the validation families (32 lives x 12,000), the same pick, then scored on the held-out ten and the
  blind 8 on the fresh blocks (secondary row).
- Finals: the picked (eta, sig), seeds 101-110, 77M, final mode (the ten training families + pairs x 3), checkpoints 10M/30M/77M, the fresh
  blocks 8710000 8720000 8730000 scored in training, models saved (as the E4a/E3 finals). Then every final re-scored det AND sampled
  (`--sample 1`) on the held-out ten and on the blind 8, fresh blocks; the held-out det re-score must equal the in-training read life for
  life (else INCONCLUSIVE, bits).
Rule paper-r2: a seed's score = mean over the 3 fresh blocks; each algorithm's entry = max(det mean, sampled mean) over its 10 seeds (se
beside); the best plastic baseline = the higher entry. Held-out ten (the primary): PASS if the lower end of the t_9 95% CI of E1's ten
raisings (fm/dbe fresh: 0.480) is above the best entry + 2 se; FAIL if E1's mean (0.498) is below the best entry; INCONCLUSIVE otherwise or if
fewer than 10 seeds of an algorithm are read. Blind 8: the same with E2's raisings (secondary). The pathway alone is reported beside each
(above or below our lower CI). E1-CURRENT is reported beside, not tested here.

Prediction (worker #11, before any R2 run): the pathway helps both learners on the held-out ten (the plastic baselines above the E4a finals'
0.08-0.10), best plastic baseline between 0.20 and 0.40, held-out PASS; the pathway alone between 0.15 and 0.35 on the held-out ten;
blind 8 not predicted. A prediction, not a claim; if the plastic baseline comes near ours, that is the finding.

## Sent (log)
- R1: smoke 3521 PASS (AWS; ppo/rppo c14 s101 bandit3 det lives SAME as E2, sampled read present: ppo 0.2807 det / 0.2747 sampled,
  rppo 0.1156 / 0.0918 on that one family and block). Batch paper-r1 = jobs 3525-3564 (4 sets x seeds 101-110), cap 1.0 USD each.
- R3: smoke 3524 PASS (c6a.4xlarge; both arms 2 fights x 2 rounds; stackW library kept, tsW not). Batch paper-r3 = jobs 3566-3575
  (seeds 51-60), 16 threads, --exact, cap 3.0 USD each.
- R2: smoke 3576 PASS (lab-server server: no-flag det re-score SAME as E2; pathway alone on cuereward 0.281; rppo + pathway 0.2M trains and
  saves). Search batch paper-r2-search = jobs 3577-3593 (16 grid jobs + the pathway-alone validation job), caps total 7.18 USD.

## R1 read (2026-11-28 ~22:30 PKT)
First read (all 40 jobs, 120 model reads; `native/results/paper/r1/VERDICT-first.txt`): **VERDICT INCONCLUSIVE paper-r1 (bits)**: one
model read's det re-score differs from the stored one: e3-held rppo s101, ONE life of 3,840 (block 8710000, detour, life 4: 0.8633 vs
stored 0.8667; block score 0.25737 vs 0.25738). That job ran on c7a.xlarge (jobq's spot fallback for c6a); the E3 final it is checked
against ran on c6a.2xlarge. Six other R1 jobs ran on c7a and their det reads were equal, so this is one life where the CPU family's float
results diverged (with the failure memory in the loop), not a scoring change. Reader fix before the read: paper_r1_verdict.py looked for
the E3 files under "e3-" (a path slice bug, no rule change). Per the rule the first read stops at the bits line; the numbers below are the
read's tables, reported but NOT a verdict. A re-score of that one job (3608) is sent; the verdict is re-read when it lands.

Tables (10 seeds, mean of 3 fresh blocks; det / sampled):
- E4a held-out ten: ppo 0.0977 / 0.0992 (sampled - det +0.0015, se 0.0006); rppo 0.0894 / 0.0891; rl2na 0.0938 / 0.0931. Best entry ppo 0.0992.
- E4a blind 8: ppo 0.0569 / 0.0559; rppo 0.0402 / 0.0397; rl2na 0.0438 / 0.0435. Best entry ppo 0.0569 (unchanged).
- E3 (baselines + failure memory) held-out ten: ppo 0.2708 / 0.2723; rppo 0.2362 / 0.2364; rl2na 0.2254 / 0.2245. Best entry ppo 0.2723.
- E3 blind 8 (NEW: never scored before): ppo 0.0797 / 0.0717; rppo 0.0605 / 0.0597; rl2na 0.0492 / 0.0488. Best entry ppo+memory det 0.0797.
Prediction check: rl2na sampled = det within 0.002 everywhere: yes. ppo/rppo within 0.01 on the held-out ten: yes (+0.0015, -0.0003).
Sampled at or below det for ppo on the blind 8: yes (-0.0010). E3 sampled within 0.03 of det: yes (largest -0.0080, ppo blind).
IMPORTANT (secondary line, for the authors): on the blind 8, PPO WITH the failure memory (0.0797 det) is ABOVE our ten raisings with the
failure memory (E2: mean 0.0672, CI 0.0648-0.0696) and above our nofm raisings' lower CI? (E2 nofm 0.0843, CI 0.0811-0.0875: ours nofm
still above ppo+memory). The E2 claim (ours vs the E4a baselines without memory) is untouched.

## HANDOFF (paper worker #11, 2026-11-28 ~23:00 PKT; past 250k at coordinator's word)
All on lab-server. Code + rules on paper-e34 (this file); R3 script on paper-e6-stack 09bcf3fb. Rules are pre-written above, do not change them.

R1 (sampled-act re-score) — DONE except one re-score:
- First read INCONCLUSIVE (bits): one life differs on e3-held rppo s101 (that job ran on c7a). Re-score job **3608** (r1-e3-held-s101-re)
  overwrites native/results/paper/r1/e3-held/rppo/... (the c7a copy is kept in r1/c7a-first/). When it lands:
  `cd paper-e34 && git fetch origin paper-e1 && python3 native/bench_fair/paper_r1_verdict.py > native/results/paper/r1/VERDICT.txt`.
  If BITS PASS, the four VERDICT lines are the result (predicted: held PASS, blind PASS). If it lands on c7a again and differs, report
  INCONCLUSIVE (bits, machine) with the tables; do not change the rule. Check the job's machine: `grep r1-e3-held-s101-re ~/.claude/brain-runs/aws-spend.txt`.
- Already clear from the tables (not a verdict): sampling changes no baseline by more than 0.008; best entries held ppo 0.0992, blind ppo 0.0569.
- For RESULTS-FEED / authors: E3 blind 8 is new: ppo + failure memory 0.0797 (det) is ABOVE our fm raisings 0.0672 on the blind 8
  (ours nofm 0.0843 still above). Not yet written to RESULTS-FEED.

R3 (stack vs reset, seeds 51-60) — RUNNING: jobs **3566-3575** (batch paper-r3, 16 thr, ~3-4 h from 21:50 PKT). Read on paper-e6-stack:
  `python3 native/fight/paper_e6_verdict.py --c native/results/fight/e6c2 --cref native/results/fight/e6c2 --seeds-c 51,52,53,54,55,56,57,58,59,60`
  plus `grep type= native/results/fight/e6c2/machine-s*.txt` (rule: a seed off c6a.4xlarge is reported, read also given without it).
  Commit the e6c2 results with `git add -f`. Predicted PASS, d +3 to +6 of 34.

R2 (plastic pathway) — search RUNNING / built:
- Built + smoked (3576 PASS): fastmap.py, ho_run.py --fast/--zero_learner, paper_r2.py (pick/verdict), paper_r2_submit.py (stages
  smoke|s|x|f|sc), paper_r2_score.sh, paper_r2_zero.sh.
- Search 3577-3593 done except **3589** (rppo eta0.0075 sig0.1). Interim pick: ppo on the top edge (eta 0.025 sig 0.1 0.308), rppo eta
  0.0025 sig 0.1 (0.315), pathway alone eta 0.025 sig 0.1 (0.317 on validation!). Per rule the edge row was sent: **3609-3613** (eta 0.075, + zero).
- Next, in order: when 3589 and 3609-3613 are done: `python3 native/bench_fair/paper_r2.py pick --write` (writes paper/r2/pick.json;
  after the extension no further extension: if 0.075 wins, note it as an edge caveat); then `python3 native/bench_fair/paper_r2_submit.py f`
  (4 final jobs, ~5 h, caps printed); when done `paper_r2_submit.py sc` (11 scoring jobs); then `python3 native/bench_fair/paper_r2.py verdict`.
  Commit results with `git add -f native/results/bench_fair/paper/r2`.
- Note for the read: the pathway alone already scores ~0.30-0.32 on the validation families (E4a baselines ~0.1 on held-out); a plastic
  baseline near ours would be the finding.
Spend so far small (R1 ~40 x $0.03, R3 est 10 x $0.78, R2 search caps $9). Status sheet row "Paper advised runs (worker #11)" in Now running.

## E3 placement check (bug B3 in the wrapper?) (paper worker #12, 2026-11-28, coordinator's flag from the fmem2 worker)
Finding: fmem.py places an entry at `key % slots`; the CURRENT core (allround 04d416cf; also E1-CURRENT's 4716503e) uses `(key >> 1) % slots`
(bug B3's fix, merge 83ec75ec 2026-11-21: keys are odd, h | 1, so plain % with an even table reaches only the odd half). But the header E3
ported (meta4 500876a1) AND paper-e1's core (every E1 and E2 agent life; paper-e1 does not contain 83ec75ec) both use plain `key % slots`.
So E3's wrapper is FAITHFUL to the failure memory our own E1/E2 agent ran with: E3's comparison (memory on our agent vs memory on the
baselines) is like for like. It is not a port bug; it is B3 inherited by E1, E2 and E3 alike. What it does mean: (a) the paper's failure
memory everywhere (E1, E2, E3, R1's E3 sets) is the pre-B3 memory (65,536 slots of which 32,768 reachable); (b) E3 is NOT like for like with
E1-CURRENT (which has the fix).
Fix (11fc46ed): setting `b3=1` in fmem.py (not a C setting; absent = old bits, so no old result changes) = the fix's placement.
Proof (native/bench_fair/test/test_fmem_b3.out, `fmem_drv_b3.sh`): b3=1 against allround's brain4_fmem.h (sha 8e21ecc4...) on the shared
closed-loop trace (10 families x 2 lives x 3000, 6 settings): max |a_c - a_py| <= 4.8e-7, all per-life counters equal: PASS. Old header with
b3 absent: PASS, identical to test_fmem.out. Size of the change on that trace at the recipe (k=1.5): evictions 262 -> 119 of ~26,200 leaned
acts (20 lives), still/failed/biased counts within 0.1%; so the expected effect on E3's scores is small, not measured.
Plan + cost of an E3-B3 re-run (NOT sent; waits on the coordinator): rule paper-e3 unchanged except `--fmem k=K,b3=1`; same E4a winners
(ppo c14, rppo c14, rl2na c0). (1) search k in {0.5, 1.5, 3} x 3 seeds, 5M, validation (9 jobs; E3 search cost about $0.6, ~1.5 h), optionally
plus k=6 (3 jobs, ~$0.25) to bracket the top edge E3 left open (a rule addition, to be written before); (2) finals 10 seeds x 77M, fresh
blocks (6 jobs of 5 seeds; E3 finals were 4.0-7.8 h each on c6a.2xlarge spot, $4.64 total); (3) R1-style scoring det + sampled on the
held-out ten and the blind 8 (20 jobs, ~$0.6). Total about $6 at spot (caps from paper_submit's worst case ~3x that), ~10-11 h wall,
AWS free credit. Comparator: E1-CURRENT (B3 core, fm 0.4633, nofm 0.4067); E3 as run stays the like-for-like row against E1 (0.4977).

## R2 pick (paper worker #12, 2026-11-28; search 3577-3593 + edge row 3609-3613 all read, n=3 everywhere)
`paper_r2.py pick --write` -> native/results/bench_fair/paper/r2/pick.json. 5M validation, 3-seed means:
- ppo c14 + pathway: eta 0.075 sig 0.1 0.3195 (se 0.0234) picked; next 0.025/0.1 0.3084, 0.0025/0.3 0.3047. **EDGE CAVEAT**: the pick is on the
  extension row (the new top edge, 30 x ours); per rule no second extension, so ppo + pathway may be under-tuned on eta (the scores are flat,
  0.28-0.32, across 0.0025-0.075).
- rppo c14 + pathway: eta 0.0025 sig 0.1 0.3154 (se 0.0307) picked (interior; = our step size).
- pathway alone (learner sends 0): eta 0.025 sig 0.1 0.3171 picked (tie with 0.075/0.3 0.3171, broken to the smaller eta by the rule).
Finals sent: jobs 3625-3628 (batch paper-r2-final; 2 jobs of 5 seeds per algorithm; caps $42.54 worst, expected a few USD spot as E3's finals).

## R1 VERDICT (paper worker #12, 2026-11-28; re-score 3608 on c6a.xlarge, $0.04; `native/results/paper/r1/VERDICT.txt`)
BITS PASS (120 of 120 model reads; every stored det read equal life for life, incl. e3-held rppo s101 re-scored on c6a).
- **VERDICT PASS paper-r1 held** (E1 held-out ten): ours 0.4977 (lower CI 0.4801, lowest raising 0.4474) vs best baseline entry ppo 0.0992 (sampled).
- **VERDICT PASS paper-r1 blind** (E2 blind 8): ours fm 0.0672 (lower CI 0.0648, lowest 0.0627) vs best entry ppo 0.0569 (det).
- Secondary, baselines WITH the failure memory (E3 finals): held-out ten PASS (vs ppo+memory 0.2723); **blind 8 FAIL** (ours fm 0.0672 vs
  ppo+memory 0.0797 det; ours nofm 0.0843 is above it, but nofm is not the rule's comparator).
Tables unchanged from the first read (above). Predictions: bits PASS yes; held PASS yes; blind PASS yes; all sampled-det predictions held.
Validity caveat (machines): R1 jobs ran on c6a and c7a (jobq's spot fallback); the bits check covers the det reads only; the one c7a
read that differed (1 life of 3,840, e3-held rppo s101) was re-scored on c6a and is equal; the sampled reads of the 7 jobs that ran on c7a
have no stored copy to check against, so a rare one-life float divergence there cannot be excluded (size seen: 0.003 on one life).

## R3 VERDICT (paper worker #12, 2026-11-29; jobs 3566-3575 all done, 160 of 160 fight files; paper-e6-stack, see its commit)
**VERDICT PASS paper-e6c**: stack - reset, last-third rounds won (of 34, fights 2-8), 10 fresh seeds 51-60 side by side on one machine:
mean d = +3.64 [+2.29, +4.99] (t_9); per seed +4.6 +1.4 +6.0 +3.3 +2.1 +7.3 +2.9 +1.7 +4.1 +3.0 (all 10 positive). Health (secondary)
+77.1 [+43.2, +111.0]. stackW 28.3-33.6 of 34 a seed, tsW 25.1-28.9. Machine: 9 seeds on c6a.4xlarge; **s57 ran on the lab-server host
(jobq placed it on "server")**; the read without s57: +3.73 [+2.21, +5.25], PASS. Prediction (PASS, +3 to +6): held.
E6's C (3 seeds, cross-job, +3.3 [-7.9, +14.5] INCONCLUSIVE) stays as it was; R3 is reported beside it, not pooled.
Verdict files: native/results/fight/e6c2/VERDICT.txt and VERDICT-no-s57.txt (paper-e6-stack).

## HANDOFF (paper worker #12, 2026-11-29 ~00:30 PKT; coordinator: usage 93%, stop)
DONE: R1 VERDICT (bits PASS; held PASS, blind PASS; with-memory held PASS, blind FAIL), R3 VERDICT PASS (+3.64 [+2.29, +4.99]),
B3 placement check (wrapper faithful to paper-e1's pre-B3 memory; b3=1 option proven, 11fc46ed; E3-B3 re-run planned, NOT sent: board
todo, needs coordinator OK), R2 pick (pick.json, ppo eta 0.075 EDGE caveat). All in RESULTS-FEED (paper-rewrite 17ea55c8).
R2 NEXT (all on lab-server, paper-e34 worktree root):
1. Finals running: jobs **3625-3628** (batch paper-r2-final, started ~22:10 PKT; E3's finals took 4-8 h). Wait with ONE background waiter.
2. When all 4 are done: `python3 native/bench_fair/paper_r2_submit.py sc` (11 scoring jobs: 10 seeds det+sampled on held-out ten + blind 8,
   plus the pathway alone, eta 0.025 sig 0.1).
3. When those are done: `git fetch origin paper-e1 && python3 native/bench_fair/paper_r2.py verdict > native/results/bench_fair/paper/r2/VERDICT.txt`;
   commit with `git add -f native/results/bench_fair/paper/r2`. Rule paper-r2 (above): held PASS if our lower CI 0.480 > best plastic entry + 2 se;
   FAIL if 0.498 < best entry. Report plainly either way; the pathway alone already scores ~0.31-0.32 on the validation families, so a plastic
   baseline near ours is the finding. Caveat to carry: ppo's eta pick sits on the top edge (0.075, flat 0.28-0.32 across eta).
4. RESULTS-FEED line + sheet Results row; board paper line.
