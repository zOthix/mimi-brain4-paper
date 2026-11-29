# Paper advised runs: plan and cost (paper worker #10, 2026-11-28). NOT SENT: waits for the coordinator's OK.

Three runs the reviewer advised (board todo "PAPER advised runs"). Every job is a tracked jobq job, --exact where it is a brain
run, `--prefer aws` (free credits), caps from the costs of the matching jobs already run (jobq done/ files). Rules and verdict scripts are
written and committed BEFORE any life, as for E1-E6. Costs below are machine time and AWS dollars (spot price; worst = the caps).

## R1. Baselines re-scored with sampled acts (analysis only, no training)
Why: every baseline number (E1 table, E2, E3, E4a) is read with deterministic acts; a within-life learner may need to sample to explore.
Already known (no new run, E2 files on paper-e1): RL2 without action input has both reads on the blind families: det 0.0438, sampled 0.0435
(per family equal to 0.002), so for rl2na sampling changes nothing there. PPO and recurrent PPO have no sampled read anywhere.
Also known (learn-why, native/findings/paper_e2_why.md): on bandit3 27 of the 30 PPO reads are, life for life, the same as a fixed act.
- Code: `ho_run.py --sample 1` gives ppo/rppo the `sto` read that rl2/rl2na already have (torch seed as for rl2). Det path untouched:
  proof = one model re-scored on 2 families, det JSON byte-identical to the stored one.
- Jobs (10 seeds each, one job per seed, 3 models a job, 3 threads, like paper_e2score.sh 3488-3497: 0.24-0.26 h, cap 1.5):
  a) E4a finals (ppo c14, rppo c14, rl2na c0) on the held-out ten, fresh blocks 8710000-8730000: 10 jobs, about 0.4 h each;
  b) the same finals on the 8 blind families, sampled only: 10 jobs, about 0.3 h;
  c) E3 wrapped finals (failure memory on the baselines) on the 8 blind families, det and sampled (closes the caveat "E3 wrapped
     baselines were not scored on the blind families"; needs E3 saved models, check they exist first): 10 jobs, about 0.4 h.
- Cost: 30 jobs, about 11 machine-hours at 3-4 vCPU; about 1-2 USD spot; caps 1.0 each = 30 USD worst. Wall about 1 h if AWS has room.
- Read: report table only (det vs sampled per baseline and suite); the paper's best baseline becomes max(det, sampled) per baseline,
  stated as a rule before the read. Predicted: rl2na unchanged; ppo/rppo within 0.01 on the held-out ten (prediction, not a claim).

## R2. Baseline with a matched plastic pathway
Why: our agent adapts in life through 288 fast-map weights (and at most 960 unfrozen input weights); the baselines adapt only through
recurrent state. A reviewer will ask whether a baseline given the same kind of plastic pathway closes the gap.
- Design (written as rule paper-r2 before any run): recurrent PPO c14 and PPO c14 (the E4a winners) + a fast linear map from the 24 senses
  to the 3 act means, the same shape as ours (24 x 3 x E=4 heads collapsed to one map = 72, or 4 maps = 288 to match exactly), zero at the
  start of each life, updated every thought in life by the same rule ours uses (policy-gradient step on the sampled act with the felt
  reward, our deployed fast rate and decay as the default), and ON during meta-training so the slow net can learn to use it.
  Same 77M budget, same training families, same halving-free path: pick only the fast rate on validation.
- Jobs: smoke (2 jobs, 0.1 h, cap 0.3); search fast rate x {0.3, 1, 3} times ours x 3 seeds x 5M on validation, 2 algs:
  6 jobs like E3 search 3344-3352 (0.3-0.5 h at 3 threads, cap 0.43); finals 10 seeds x 2 algs x 77M: 4 jobs of 5 seeds like E4a finals
  3326 (1.8 h at 5 threads, cap 4.64) to E3 finals 3360 (4 h, cap 10.25); scored on the held-out ten in-job and on the blind 8 with
  paper_e2score.sh (10 jobs, 0.3 h).
- Cost: about 30 machine-hours; 3-6 USD spot; caps about 50 USD worst. Agent time: one Opus/Sonnet worker for the torch side (no brain bits).
- Read: rule paper-r2: PASS for the paper's claim if ours (E1 0.498 / E1-CURRENT 0.463 lower CI) stays above the plastic baseline's mean +
  2 se on the held-out ten; report the blind 8 beside.

## R3. E6 persistent vs reset (stack vs reset library), more seeds
Why: C read INCONCLUSIVE +3.3 [-7.9, +14.5] on 3 seeds (t2); predicted PASS. Also a pairing issue: the stack side (stackW 31-33) is
old jobs 1403-1405 copied from the laptop's brain4-stack worktree, the reset side is AWS c6a.2xlarge, so the 3 pairs are cross-machine.
Check first (no run): which machine 1403-1405 ran on and with which libm (B22 rule: laptop-libm bits must not be paired with server/AWS).
- Design: 10 FRESH seeds (audit the used list again; findings s.1 listed 51-60 as not used then: re-check all worktrees), BOTH arms lived
  fresh on the same machine shape per seed (c6a.2xlarge, 8 threads), stack arm `run_stack.sh` and reset arm `paper_e6_reset.sh`, 8 fights
  each, W = mean last-third rounds won over fights 2-8; paired t9. Rule paper-e6c written before.
- Jobs: 20 (10 seeds x 2 arms), 2.4-2.6 h each (2744-2746), cap 3.0 each.
- Cost: about 52 machine-hours; about 4 USD spot (0.076 USD/h); caps 60 USD worst. Wall 3-6 h at 10 in parallel.
- Read: PASS / FAIL / INCONCLUSIVE by the t9 interval on W, as E6.

## Total
About 95 machine-hours, about 8-12 USD spot, caps about 140 USD worst (AWS credits; spend so far about 213 of 1,100). No Google.
Order: R1 first (cheap, analysis only, answers the scoring objection), then R3, then R2 (needs code). Each smoke before its batch.
