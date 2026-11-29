# paper-e5: pathway ablation on the suite (N1 of docs/paper/rewrite/05-weaknesses-experiments.md; approved P0 2026-11-27)

Written 2026-11-27 ~15:00 PKT by paper lead #6, BEFORE any E5 life. Branch paper-e1 (core e002b2bc + the E2 adapter merge, bit check SAME).

## Question
Which deployment-time pathway carries the held-out-family result? H3b: within-life weight change (fast maps + input unfreezing) adds
more than recurrent state alone.

## Design (one factor per arm; everything else is E1's "d" life)
Minds: E1's ten raisings (m3 born0 m3s2 m3s3 r1..r6), all kept. Blocks: E1's fresh 8710000 8720000 8730000. Families: E1's held-out ten.
32 lives a family, 12,000 thoughts. Failure memory OFF (FMWAY=nofm), way D only (no EVO arbiter: "configuration A"), self-imitation off
(DWAY=nosil) unless named. D = GDB of native/gym/meta5-toolcause.sh (frz=1, lr=0.000104, fastF=2.235, ..., exWhole=1).

| arm | what moves in life | settings added to D |
|---|---|---|
| a0 | recurrent state only (plus the non-gradient head predictors and running statistics) | lr=0 |
| a1 | fast maps only | (none) |
| a2 | input unfreezing only | fastF=0,thaw=8,thawK=300 |
| a3 | fast maps + unfreezing (reference) | thaw=8,thawK=300 |
| a4 | a3 + self-imitation | = E1's nofm/<mind>_d_<block> lives, REUSED (RULES-strict 14: same core, same settings, CPU lives repeat) |
| a5 | a3, head switching off | thaw=8,thawK=300,exHold=1000000 (evidence accrues only after 2 x exHold steps) |
| a6 | a3, all slow weights learning | thaw=8,thawK=300,frz=0 |

Smoke (2026-11-27, lab-server, r1, block 8710000, NT=2, LIFE=1500, 32 s on 4 threads): all arms run; a0 (lr=0) is bit-identical to
fastF=0 without unfreezing (so under frz=1 with self-imitation off only F and the thawed columns move, as 03-architecture-spec s.4.4 says);
a1, a2, a5, a6 each differ from a3; a5 has 0 head switches (a3: 27 on tool). The A4 files of E1 parse (GYMSCORE equals the family mean).

## Rule paper-e5 (not to be changed after any life)
Score of (mind, arm) = mean over the 3 blocks of GYMSCORE heldout (= mean of the ten families' efficiency).
PRIMARY (the only confirmatory test): paired differences d_i = score(a3) - score(a0) over the ten raisings, 95% t_9 CI.
PASS if the CI's lower end > 0 AND mean d > h (h = half-width of a3's own between-raising 95% t_9 interval);
WEAK if lower end > 0 but mean d <= h; FAIL if lower end <= 0; INCONCLUSIVE while lives are missing.
SECONDARY (exploratory): a1 a2 a4 a5 a6 minus a3, paired, 95% t_9 CI and paired-t p, Holm over those five; per family paired
differences (descriptive). Verdict script: native/gym/paper-e5-verdict.py (stdlib), `python3 native/gym/paper-e5-verdict.py` in paper-e1.

Predictions (written now): primary PASS. a1 within 0.01 of a3 pooled (unfreezing touches only inputs never active in meta-training);
a2 near a0 and far below a3; a4 about a3 (+-0.01); a5 below a3; a6 below a3.
Never claimed: anything about meta-training (all arms use the same checkpoints); fm on (the headline way); EVO/arbiter.

## Sender and caps
`native/gym/paper-e5.sh live <mind>` (six new arms in one job), jobq `--agent paper --batch paper-e5 --prefer aws --threads 16
--hours 1.5 --max-usd 1.4`, ten jobs. Estimate from the smoke: about 0.75 h a job on 16 vCPU = about 120 vCPU-h in all (spec said 280);
spot about $2, worst case by caps $14 (under the $15 cap). No Google, no GPU.
