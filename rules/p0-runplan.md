# P0 run plan for the libbrain4 journal paper (written 2026-11-26, before any P0 run)

Companion to `experiments-plan.md` (E1-E16) and `review.md`. Each claim stays on its own recorded core commit, so later brain merges
never force a rerun. Money is free credits only (AWS Activate through jobq; Google is GPU-only and almost used up). Every cost
below is machine wall time plus $ at AWS spot ($0.010/vCPU-h, measured on bsuite-rerun-1) and at on-demand worst case
($0.038/vCPU-h, c6a list price). jobq jobs carry `--prio 3` (the paper has HIGH priority for spare compute, user 2026-11-26) and a
`--max-usd` cap each.

**Send now (batch A, worst case about $40):** E11, E15, E1, E3, E4, then E2 once its families are sealed.
**Wait for the user's OK (batch B, worst case about $100; over the $60 line):** E6, E8, E9c.

## What already exists (read verdicts, no rerun: RULES-strict rule 14)

| item | exists | source |
|---|---|---|
| RQ1 headline | 3 raisings dbe+fm 0.507 (sd 0.042), born0 0.490; nofm 0.442 | meta5 s.22 (playmix-brain4-meta4 e002b2bc) |
| baselines | PPO c22 0.076, RecurrentPPO c14 0.089, RL2 0.068 / rl2na 0.094 at 77M, 10 seeds, block 700000 | bench_fair.md (bench-fair-baselines 2103ea70) |
| RL2 calibration | config 0 only: 70.8 / 48.9 / 49.5 against the published 78.7 (NOT reproduced) | bench_fair.md 2026-11-17 19:40 |
| XLand | xland-1 / xland-2 FAIL vs RL2 (3.80 vs 5.40), one run per side | brain_v4_benchmark.md s.9, 15 |
| Alchemy | alchemy-1 FAIL (137.25 vs heuristic 147.0, VMPO 155.4), curve flat | s.21 |
| bsuite | bsuite-1 0.264; bsuite-rerun-1 0.333, PASS vs actor_critic and actor_critic_rnn, FAIL vs boot_dqn, dqn | s.22, 26, 41 (4f6bd147) |
| Omniglot | 4 openings of Lake's evaluation alphabets; image-eval4 PASS 0.882 / 0.971 / 0.739 / 0.911 (w64 eye) | brain_v4_image.md s.11t (d8cc2800) |
| fights | Table 3 cells 2-6 seeds; stack 6 seeds; emcm-stack 2 of 3; real-time ERHEA_PI 5 seeds | skill s.23, stack s.9/12, fights s.1.3 |
| cost | jobq logs (this file, E11) | `docs/paper/e11/e11_cost.{py,txt}` on paper-2026-11 |

Already inserted into the manuscript (35b644a3): Alchemy, bsuite (both sweeps) and the 4th Omniglot opening. E9a/b are done.

## E11 computational cost (no runs) — DONE as accounting

`docs/paper/e11/e11_cost.py` over both jobq logs (laptop + lab-server, 2,344 completed attempts) gives CPU thread-h, GPU-h and $ per
table (`e11_cost.txt`):
- held-out-ten table 1,392 thread-h and 7.4 GPU-h;
- XLand 314 / 5.0;
- Alchemy 56;
- bsuite 372;
- fights 932;
- images 759.
The whole project is 18,105 thread-h and 91 GPU-h, about $139 by jobq's estimate. Google is undercounted about 2.6x (billing check of 25 Nov).

Missing from the logs, so stated as missing:
- v4_meta3's own raising (about 20 min, laptop GPU);
- the D/EVO settings search;
- the pre-jobq tuning lanes.

Still to add (writing only):
- wall per thought (0.78 ms an act, futures line);
- FLOPs per thought from Appendix A;
- memory per configuration.

## E1 ten raisings + fresh blocks (rule `paper-e1`) — SENDING

- **Core:** branch `paper-e1` = e002b2bc (meta5 s.22, the headline's commit) + scripts only (`native/src` identical).
  Scripts: `native/gym/paper-e1.sh`, `native/gym/paper-e1-verdict.py` (0f3e8aec).
- **Minds:** the four raisings of the recipe on record, none chosen: m3 (400000), born0 (410000), m3s2 (460000), m3s3 (480000).
  Plus six new raisings, r1..r6, on seeds 8100000, 8200000, 8300000, 8400000, 8500000 and 8800000. These were checked unused in
  every branch (a raising draws about 25,600 seeds, hence 100k spacing). Every new raising is kept; a crash is re-run on the same
  seed, never replaced.
- **Lives:** the benchmark's protocol (32 lives a family, 12,000 thoughts, CPU, bit-exact). Fresh blocks 8710000, 8720000 and
  8730000 have never been lived by any run. The six new minds are also lived on the benchmark blocks 700000-720000. Each mind is
  lived fm and nofm, ways dbe and d, in one job on one machine.
- **Rule paper-e1 (verbatim in the verdict's docstring):**
  - **PASS** if both hold:
    - the 95% t interval (t_9) of the ten raisings' mean (headline way dbe + failure memory, each raising's mean over the three
      fresh blocks) has its lower end above the best tuned baseline at 77M (rl2na 0.094; replaced by the E4 finals on the same
      fresh blocks when they exist, rule unchanged);
    - every raising is above that baseline.
  - **FAIL** if the lower end is at or below that baseline.
  - **INCONCLUSIVE** otherwise, or if lives are missing.
  - **Reported whatever the verdict:**
    - mean, s.d. and CI;
    - IQM with a stratified bootstrap CI (10,000 resamples, seed 1);
    - per family;
    - nofm (= E3's matched no-memory arm);
    - the benchmark blocks for all ten;
    - probability of improvement over each baseline's seeds.
  - Prediction (written now): PASS. The ten-raising mean is about 0.48-0.52, sd about 0.04, and the lower bound is far above 0.094.
- **Machine time:**
  - raisings: 6 x about 21 min on the laptop RTX 3080 (one GPU job at a time), about 2.1 h wall, $0;
  - lives: 4 x 12 runs (about 20 min on 16 vCPU) + 6 x 24 runs (about 40 min), about 85 vCPU-h, $0.9 spot / $3.2 worst;
  - cap $0.6 a live job;
  - wall about 4 h from the first raising.
- **Dependency:** the r1..r6 lives wait for their raisings (board todo).

## E15 reproducibility (rule `paper-e15`) — SENDING the cheap parts

- **(a) CPU:** `paper-e1.sh repro` from a clean jobq copy on AWS relives m3 fm block 700000. SAME = dbe 0.5135 and d 0.4934 to the
  4th digit (meta5 s.22, Google/AWS); DIFFERS is reported as found. About 1 vCPU-h, under $0.1.
- **(b) GPU raising repeat:** raise seed 460000 again on the laptop GPU (`raise e15m3s2 460000`). SAME = sha256 equal to
  `native/minds/v4_meta3_s2.b4` (raised on that laptop GPU, 17 Nov). Then the same on an AWS T4 (g4dn on-demand, about 45 min,
  about $0.4), which is expected to DIFFER (the paper already says GPU raising is not repeatable across GPUs; this measures it).
  If (b) on the laptop DIFFERS, every claim of a raising's bits is withdrawn from the paper.
- **(c) To be built:**
  - one tagged commit per table (tags `paper-T<n>` on each recorded core);
  - a 200-problem Omniglot read (image-eval4 protocol, `--n 200`) on another machine;
  - one 100-round fight seed rerun on another machine.
  These cost $1 or less, after the fight and image lines name their exact scripts.
- **Compiler flags:** `cmake -DCMAKE_BUILD_TYPE=Release` as recorded; flags printed into each result folder.

## E3 baselines with the same failure memory (rule `paper-e3`) — TO BUILD (agent), then send

- **Build:** a Python port of `native/src/brain4_fmem.h`, bit-for-bit in semantics, as a wrapper on the act of SB3
  PPO/RecurrentPPO and our RL2. It uses:
  - key = rounded senses, q=10, skipping senses 6 and 7 (the felt reward);
  - 8 sectors of act[0:2], with failures = no sense change after an act over 0.2, plus felt losses through a fading trace (lam 0.7);
  - lean a = u + k tanh(.), recipe `pos=0, keep=1, slots=65536, k=1.5`;
  - reset each life.
  It goes on branch `paper-e34` (off bench-fair-baselines 2103ea70, the baselines' gym). A unit test runs the C header and the
  port on the same recorded obs/reward/act stream; the acts must match to float tolerance before any run.
- **Tuning (same procedure as the agent's store):** k in {0.5, 1.5, 3} x 3 algorithms x 3 seeds at 5M on the 3 validation families;
  pick the highest mean per algorithm. Then finals: 10 seeds (101-110) x 3 algorithms to 77M, scored on block 700000 and the E1
  fresh blocks.
- **Rule paper-e3:**
  - per algorithm, memory-on vs the same algorithm's E4/bench_fair final on the same blocks:
    - "the memory helps any learner" if its gain exceeds 2 se;
    - "the learner wins without the memory" if v4 nofm (E1) is above every memory-wrapped baseline by more than 2 se.
  - Prediction: baselines gain a little on maze/detour, and all stay under 0.2.
- **Machine time:**
  - agent build about 2 h;
  - search about 20 thread-h;
  - finals about 300 thread-h (rl2na about 13 h a seed);
  - wall about 20 h after the build;
  - $3 spot / $12 worst; cap $14.

## E4 tuning parity and RL2 calibration (rule `paper-e4`) — TO BUILD (agent), then send

- **(a) Successive halving to the full budget:**
  - rung 1 = the existing 24 configs x 3 seeds at 5M per algorithm (reused);
  - rung 2 = top 6 at 20M;
  - rung 3 = top 2 at 77M (validation families);
  - pick by the highest mean at 77M.
  - Finals: 10 seeds x 77M, models SAVED, scored on block 700000 + the E1 fresh blocks (this is also the fresh-block baseline for E1)
    and later on the E2 families.
  - Tuning compute is reported beside ours from E11.
  - About 430 thread-h, $4.3 spot / $17 worst, wall about 32 h (RL2 rungs are the long pole).
- **(b) RL2 on Duan's bandit (n=100, k=5):** 3 configs (rl2 c16, rl2na c16, a Duan-style GRU-256 with entropy 0.01 and large batch)
  x 5 seeds x 20M. "Faithful" if one config's 5-seed mean is within 2 se of 78.7. About 30 thread-h, under $1.3.
- **(c)** PPO c22 with bounded log-std (clamp -5..1), 10 seeds to 77M: about 32 thread-h, under $1.3. The NaN-guard skip counts of
  the old finals are reported (first skip 80.3-82.6M).
- **Rule paper-e4:** the baselines' final row is the halving winner. "Baselines tuned with at least our effort" is claimed only if
  their tuning thread-h is at least ours (E11). RL2 is "faithful" only as in (b); otherwise the paper keeps "our implementation".
- **Cap:** $20 in all.

## E2 blind task families (user decision 2026-11-26; NOT the co-author) — protocol

1. A FRESH, isolated agent (Sonnet) writes 8 task families from an interface spec ONLY. The spec gives:
   - 24 senses, sense 0 always 1, senses 6/7 set by the harness to the last felt reward's good and bad parts;
   - 3 acts in [-1, 1];
   - felt reward per thought in [-1, 1];
   - a 12,000-thought life;
   - right/wrong trials with a criterion C of the last W trials and a cap;
   - a fresh problem drawn per life from its seed.
   It must not read results, facts.md, findings, `gym.c`/`gym.h` or any family code. Its brief and the spec file are committed
   first; the agent works in an empty directory with only the spec.
2. Its output (one C file of families + a README of what each tests, and its own random-policy check) is sealed: the sha256 of the
   file is committed to `paper-e1` (`native/gym/blind/SEAL.txt`) before any agent or baseline lives them. The file may be fixed only
   for crashes or interface errors, logged, before the seal.
3. Integration appends them to the gym as held-out=2 families ("only when named"), so every earlier score keeps its bits. They are
   lived once by E1's ten raisings (fm and nofm, dbe, the three fresh blocks) and by E4's saved final baselines.
4. **Rule paper-e2:** as paper-e1 on the 8 families, pooled and per family. In the paper they are described as "written blind to the
   results by a separate process, sealed before evaluation"; never as the co-author's, never as human-designed.
5. **Cost:** writer agent about 1 h; lives about 70 vCPU-h ($0.7 / $2.7); baselines minutes. Cap $4. Depends on the E1 raisings and
   the E4 saved finals.

## Batch B (needs the user's OK: worst case about $100 with batch A over $60)

- **E6 fights:**
  - (a) 5 fresh seeds per Table 3 cell vs ERHEA_PI, PyThunder and EmcmAi (newborn, kept, second): 30 fights;
  - (b) library off/on newborn vs ERHEA_PI and TeraThunder, 5 seeds: 20 fights;
  - (c) reset-library tsW on seeds 31-33, 8 fights each: 24;
  - (d) real-time ERHEA_PI pinned to AWS c6a.2xlarge on-demand, per-frame think time logged, 5 seeds x 2 fights (about 22 h on 8 vCPU);
  - (e) PORT vs PORT0, 5 seeds x 2 lives: 20 fights;
  - (f) 3-round matches as a secondary read.
  - About 86 fight-hours (42 min a 100-round fight on 16 vCPU). Spot $15-25, worst about $55, wall about 22 h on 4 parallel slots.
  - Core: each cell's recorded fight commit (iconic-llm-fight / playmix-brain4-stack).
- **E8 Omniglot:**
  - (a) the standard Vinyals form (rotation classes, 5/20-way, 1/5-shot, 2,000 problems a cell), with 3 eye initialisations of
    the w64 recipe (about 10 h on 32 vCPU each).
  - Honest note: Vinyals' test characters are whole alphabets of Lake's evaluation set, already opened 4 times. So this is a fifth
    opening in the standard form, not an untouched set. No unopened Omniglot test set exists for us.
  - (b) Lake's within-alphabet 20 runs once (CPU minutes).
  - (c) a prototypical network (4-layer conv) at 14x14 on the same split (laptop GPU about 1 h, $0).
  - $10 spot / $38 worst.
- **E9c XLand, 5 training seeds a side:**
  - B2 on xland-2's recorded core: 4 more raises at 156 min on 16 vCPU;
  - RL2: 3 more 67.1M runs on a T4 (23 min each, AWS g4dn or the laptop GPU);
  - $2-7.

## Realistic machine-time dates (if machines are as free as on 26 Nov)

- E11 accounting: done 26 Nov.
- E1: 27 Nov, about 06:00 PKT.
- E15 (a, b): 27 Nov.
- E3, E4: 28-29 Nov (rl2na finals are the long pole).
- E2: 29 Nov.
- Batch B, if approved on 27 Nov: E8 and E9c on 28 Nov; E6 on 29-30 Nov.
- **P0 complete about 30 Nov 2026** (machine time), then a Fable argument/revision pass.

## Reads and incidents log (paper lead #2, from 2026-11-26 23:00 PKT)

- **E4c, batch paper-c (jobs 2711, 2712): NO RUN, script bug.** Both exited after 3 min: `ho_run.py: error: argument --logstd_clamp:
  expected one argument`. The AWS venv's Python 3.11 argparse reads `-5,1` as a flag; the laptop smoke passed because Python 3.14
  accepts it. Fixed as `--logstd_clamp=-5,1` (paper-e34 b088beb6, which also records the commit through `PAPER_COMMIT`: AWS copies have
  no .git, so the E4a rung-2 logs say `commit=`; those jobs ran from paper-e34 8d8497bc). Resent as 2718, 2719 (same caps). No E4c
  number exists yet.
- **E1 lives 2679-2682 and E15(a) 2683: the "dbe" way lived as d.** `meta5-hold.sh live` sources `tools/meta4-ways.sh` for EVO; a
  jobq cloud copy has `native/` only, so EVO was empty and every dbe life equals its d life bit for bit (24 of 24 fresh-block files;
  E15 printed 0.4934 for both). The same bug was met once before (comment in `native/gym/failmem.sh`). Fixed in paper-e1 d1def859
  (EVO written into the script, from the same text; the script now stops if EVO is empty). The d lives stay valid and are committed
  (185aa14f); the dbe files are kept in `native/results/paper/e1/invalid-noevo/` and used by no verdict. Relived: 2713-2716 (dbe of
  m3, born0, m3s2, m3s3 on the fresh blocks; d is skipped as done) and 2717 (E15 CPU repeat).
- **E15(a) CPU repeat, first read (2683, AWS c6a.4xlarge, us-east-2c): d SAME** (0.4934 = meta5 s.22's 0.4934 to the 4th digit, from a
  clean jobq copy on another machine); **dbe not tested** (the bug above). The script's line "E15-CPU DIFFERS" is that bug, not a
  difference in the CPU path. Full read after 2717.
- **Valid d lives of the four old minds on the fresh blocks (fm / nofm, way d; mean of 8710000, 8720000, 8730000):**
  m3 0.5014 / 0.4334; born0 0.4897 / 0.4229; m3s2 0.4710 / 0.4051; m3s3 0.5280 / 0.4671 (files in paper-e1 185aa14f). These are the d
  way, not the rule's headline way (dbe), so no verdict is read from them.
- **E15(b) GPU raising repeat (2684):** the laptop killed it at its RAM floor (laptop 3 GB free of 14) and jobq moved it to AWS
  g4dn.xlarge (T4). So 2684 is the planned **T4 repeat** (expected DIFFERS). The **laptop-GPU repeat is still to run** (board todo; it
  needs the laptop's RAM).
- **PPO c22 finals data gap: closed.** The 10 seed files exist in paper-e34 (`ho/final` s101, s106, s107; `ho_dup/final` s102-105,
  s108-110; the Google "new code" set of bench_fair.md l.166): 77M mean 0.0759 (se 0.0009), = the 0.076 in the paper. Copied byte for
  byte into paper-e1 (73596b6d), so E1's verdict now prints the probability of improvement over PPO too.
- **E11 timing job 2720** (`native/gym/paper-e11-time.sh`, paper-e1): one thread, m3, ways d and dbe, fm and nofm, 4 lives a family on
  block 700000: ms per thought and peak RSS. FLOPs per thought: an analytic count from `brain4_kern.h` (worker, no run).
- **Batch B APPROVED (2026-11-26 ~23:35 PKT), relayed by the coordinator from the user's words "yes to credits use aws".** Send E6, E8
  and E9c on AWS free credits, never Google; worst case about $100 as planned; keep the per-job caps; spot wherever possible. E6 cells
  whose FightingICE bots exist only on lab-server run on lab-server (nice, lowest priority), the rest on AWS. Each item gets its rule text and
  verdict script committed before any run (workers: E6 fights, E8 Omniglot, E9c XLand).
- **E1 dbe relives (2713, 2714): the fix works** (dbe now differs from d). m3 fm dbe on the fresh blocks 0.5154 / 0.5194 / 0.5214
  (mean 0.5187); born0 0.4789 / 0.4786 / 0.4922 (mean 0.4832). E15(b) T4 repeat (2684, AWS g4dn): **DIFFERS** (sha 6920703b... vs
  v4_meta3_s2.b4 7f3e1ffd...), as predicted. Raisings r1 (980d2589...) and r2 kept; their lives 2721, 2723; r3-r6 lives are sent by a
  lab-server chain script (/tmp/chain_r.sh, log /tmp/chain_r.log) as each raise lands.
- **E11 FLOPs** (native/findings/paper_e11.md, paper-e1 e4b49382): about 1.72 M FLOPs a thought (dense bound 2.20 M; learning ~98%;
  acting alone ~31 k); P = 23,882 reproduced; about 5.19 MB an agent (mind 0.85 MB, failure memory 2.88 MB, unused planner object 1.46 MB).
- **E2 adapter** on side branches paper-e1-e2 8db1d528 / paper-e34-e2 cb3c92d9 (bit identity SAME on both gyms; sealed hashes intact;
  random policy about 0 on all 8; all-zero act scores bandit3 0.276 and cuemap5 0.127, a caveat for collapsed learners). Merged after the
  E1 lives land.
- **E1 interim, 4 of 10 raisings on the fresh blocks, way dbe (2713-2716; paper-e1 commit below):** fm mean 0.5036 (sd 0.0291): m3 0.5187,
  born0 0.4832, m3s2 0.4755, m3s3 0.5368; IQM 0.5755 (bootstrap 0.5376-0.6135); nofm 0.4466 (sd 0.0337). Probability of improvement over
  PPO c22, RecurrentPPO c14 and rl2na c16 (10 seeds each, block 700000): 1.000 each. Not a verdict (r1-r6 missing).
- **E15(a) CPU repeat: SAME** (job 2717, AWS, clean jobq copy, after the EVO fix): m3 fm block 700000 dbe 0.5135 and d 0.4934, equal to meta5 s.22 to the 4th digit (paper-e1, folder e15/cpu-aws-host-10).

## Reads and incidents log (paper lead #3, from 2026-11-27 00:00 PKT)

- **E1 raisings r2-r4 kept** (paper-e1 fb260fc6): r2 b09a9ff6... (Google GPU, job 2686), r3 06fd7b2c... and r4 ed83641d... (AWS, jobs
  2687, 2688). Lives: r1 2721 and r2 2723 running, r3 2757 and r4 2758 queued (sent by the lab-server chain script). r5 2689 (laptop GPU)
  and r6 2690 (Google GPU) raising.
- **Tex:** E15(a) SAME and E15(b) T4 DIFFERS written into the Determinism paragraph and the Repeatability limitation; the laptop-GPU
  repeat stays a \todo.
- **E1 raisings r5, r6 kept** (paper-e1 310d7f82): r5 fa062c85... (laptop GPU, 2689; chosen mind efficiency 0.749 over its last round, the
  lowest of r1-r6, kept as the rule says), r6 c68c6af0... (Google GPU, 2690). All ten E1 minds exist. Lives r3-r6 = 2757-2760 (queued on
  AWS). r1 (2721) and r2 (2723) lives done. Interim (5-6 of 10, no verdict): fm/dbe fresh n=5 0.5030; nofm n=6 0.4455.
- **E9c B2 smoke (2725, AWS): fine.** 2 stretches (262,144 and 524,288 steps), 3 evals written (held frozen 0.346, held live 0.326,
  official frozen 0.365; tiny smoke raising, not a result).
- **E2 verdict script written before any E2 life:** `native/gym/paper-e2-verdict.py` on paper-e1-e2 c9bd0654. Pooled = paper-e1's test on
  the 8 families (fresh blocks 8710000-8730000 for minds and for baselines); per family the same test, reported as k of 8, not changing
  the pooled verdict; constant-act caveat printed. Prediction: pooled PASS, lower than on the held-out ten; per family not predicted.
- **E9c RL2 smoke 2726: NO RUN, environment bug.** jobq placed it on the laptop (AWS G quota busy), whose python3 is 3.14: pip found
  no jaxlib 0.4.30 wheel and left a venv without jax. Fixed in paper-e9c c53bd233 (run_rl2.sh builds its venv with the first Python
  3.9-3.12 it finds, the laptop's pyenv 3.11.9; a venv that cannot import jax is rebuilt; packages and training script unchanged). The
  broken laptop venv was removed. Resent as 2765. The real send waits for 2765.
- **Overlap with the paper-e9c worker (lead #3's error):** the worker had already fixed the same failure its own way (6ba22831/f39aae3c:
  pyenv 3.11.9 on PATH at launch) and resent as 2764 on the laptop; lead #3 did not see that, deleted the laptop's ~/rl2-venv as
  "broken" while 2764 was installing into it, so 2764 fails too (no result, nothing invalid). Lead #3's 2765 (AWS, c53bd233, which also
  rebuilds a venv without jax) is the RL2 smoke of record. Both fixes are compatible (python3 on the pyenv PATH is 3.11.9).

## Reads and incidents log (paper lead #4, from 2026-11-27 02:00 PKT)

- **lab-server root disk 100% full (found 02:03 PKT), cause on the paper line: fixed.** A leftover E2 adapter determinism check
  (`/tmp/blindcheck`, started 26 Nov 19:18 CET, a bash -c chain over /tmp/e2w) had written a 39 GB log, /tmp/e2w/c.txt. The process was
  killed and the file truncated: root 100% -> 60% (38 GB free). The jobq daemon had died at 21:57 CET on ENOSPC (cycle errors from
  21:42 CET); restarted with start-control.sh at 22:04 CET (about 25 min without placement; no job reported lost; batches done after it
  read 0 not ok). The 95% earlier was mostly this file too.
- **E15(b) laptop-GPU repeat (job 2780, laptop RTX 3080, 22 min, $0): DIFFERS.** Re-raising of seed 460000 sha256 ef67a8eb... vs the
  original native/minds/v4_meta3_s2.b4 7f3e1ffd... (and the T4 repeat 6920703b...). Curves part from round 0 (mean_eff 0.0431 laptop
  repeat, 0.0274 T4 repeat); saved mind's efficiency over its last round 0.889 (original 0.854). Laptop CUDA 13.3 / driver 610 unchanged
  since 13 Oct, so the toolchain is the same as on 17 Nov. Confound: the repeat ran on the paper-e1 core (e002b2bc), which differs from the
  original raising's commit (fe91d643 era) by self-imitation and failure-memory code (gated off in raising) and gym changes (gym.c +105
  lines); so this does not separate code changes from GPU run-to-run variation. By the plan's rule ("if (b) on the laptop DIFFERS, every
  claim of a raising's bits is withdrawn"): withdrawn in the tex (Determinism paragraph and the Repeatability limitation; the "CPU and GPU
  agree bit for bit" phrase removed). Committed paper-e1 1c282e26. A same-commit repeat (raise at the original commit on the laptop, $0,
  ~22 min) would separate the two; NOT sent (beyond the plan); board todo asks the coordinator.
- **E1: not read.** Lives 2757-2760 (r3-r6) still queued at 02:33 PKT: every machine full (AWS spot + on-demand quota, server holds E8
  2727 at 32 thr, laptop). Interim verdict run (no new lives): INCONCLUSIVE, 6 of 10; fm/dbe fresh n=6 mean 0.5035 sd 0.0226 (m3 0.5187,
  born0 0.4832, m3s2 0.4755, m3s3 0.5368, r1 0.5007, r2 0.5063), IQM 0.5754 (bootstrap 0.5503-0.6014); nofm fresh n=6 0.4455 sd 0.0269;
  probability of improvement 1.000 vs PPO c22, RecurrentPPO c14, rl2na c16.
- **E9c: not read** (B2 seeds 2-5, jobs 2772-2775, still queued; RL2 2776-2779 done). **E2 merge: not safe** (E1 lives queued, paper-e34
  jobs running/queued).

## Reads log (paper lead #5, from 2026-11-27 04:00 PKT)

- **E1 VERDICT PASS** (all ten raisings' lives landed: 2757-2760 done on AWS; `paper-e1-verdict.py`, output committed as
  native/results/paper/e1/VERDICT.txt with the fm/nofm life files, paper-e1 6d1aa121). fm/dbe fresh blocks n=10 mean 0.4977 sd 0.0245,
  95% CI (t_9) 0.4801-0.5152; per raising m3 0.5187, born0 0.4832, m3s2 0.4755, m3s3 0.5368, r1 0.5007, r2 0.5063, r3 0.5036,
  r4 0.4971, r5 0.4474, r6 0.5075; IQM over (raising x family) 0.5693 (stratified bootstrap 0.5480-0.5873). Bench blocks 0.4993
  (0.4812-0.5174). nofm fresh 0.4386 (0.4200-0.4573), bench 0.4322. Probability of improvement 1.000 vs PPO c22, RecurrentPPO c14,
  RL2na c16 (their 10 seeds at 77M, block 700000). Best baseline 0.094 -> 5.3x; lowest raising 0.447. Prediction (0.48-0.52, sd ~0.04)
  held, sd smaller. Family split fm vs nofm: maze 0.765/0.391, detour 0.592/0.392, the other eight within 0.013. Caveat kept in tex:
  baselines are on block 700000 until E4a finals on the fresh blocks exist (rule allows; rule unchanged).
- **E4b VERDICT NOT-FAITHFUL** (job 2710, `paper_e4_verdict.py` run with ~/bf-venv python since system python lacks numpy; output
  native/results/bench_fair/paper/E4-VERDICT-0427.txt, paper-e34 d05ca3a0). Sampled acts (the mode): c16 58.61 (se 3.53), c16na 55.53
  (se 2.96), Duan-style 59.90 (se 0.84) vs 78.7; det 61.23 / 56.91 / 54.56. Several seeds ~50 (random level). RL2 is NOT calibrated;
  the tex now says so (abstract, Table 2 limits, threats).
- **E4c read (no rule):** PPO c22 log_std clamped [-5,1], 10 seeds 77M (2719 AWS + 2724 laptop): fresh 0.0868 (se 0.0023), block 700000
  0.0826 (se 0.0030), no NaN-guard skips. In tex. Tuning thread-h (verdict script): ppo 36.3, rppo 104.5, rl2na 99.6 incl. rungs 2-3 so
  far; rung 1 alone 25.6 / 80.1 / 83.1 (the numbers the tex quotes) vs ours >= 581.5 -> no "at least our effort" claim. E4a still
  INCONCLUSIVE (halving not finished).
- **Tex** (paper-2026-11 1654a26b): abstract, Statistical analysis (IQM + probability of improvement, replacing the "planned (E1)"
  sentence), "Ours" paragraph (rule paper-e1), Table 2 (ten-raising block; headline moved to it), Result, limits, threats, future work,
  Appendix sources; Fig. 1 adds the ten raisings (figs/extract_data.py reads paper-e1; bench.json only gained e1_* keys, baselines kept
  at bench-fair-baselines@f1a405b8). tectonic rebuild clean (overfull boxes as before).
- **E15 same-commit repeat (job 2781, laptop RTX 3080, $0, 1236 s; coordinator OK): DIFFERS.** Seed 460000 re-raised by
  `meta5-hold.sh raise e15sc 460000` at fe91d643 (the original raising's commit; detached lab-server worktree paper-e15sc), 6 threads:
  sha256 e1d611bc... vs original 7f3e1ffd... (fourth distinct mind: frozen-core laptop ef67a8eb, T4 6920703b). Curves part from round 0
  (mean_eff 0.1423 vs original 0.0309). So the earlier DIFFERS was not only a code change: GPU raising varies run to run at one commit
  on one GPU (cause not isolated: GPU accumulation order or CPU thread count; original's threads unknown, likely 16). Evidence:
  paper-e1 fe8a4714 native/results/paper/e1/e15samecommit/. Tex Determinism + Repeatability updated; the paper cannot say a raising is
  repeatable. Lives still repeat on CPU (E15a SAME).

## Reads log (paper lead #6, from 2026-11-27 14:00 PKT)

- **E9c VERDICT FAIL (as predicted)** (rule paper-e9c; jobs 2772-2779 all done; paper-e9c a8b0f04c on lab-server, results + findings
  s."Result"). B2 5 seeds 3.8006 3.2125 4.0497 3.5472 3.6705, mean 3.6561 sd 0.3101 (t_4 3.271-4.041); RL2 5.4026 5.4240 5.1263 5.1536
  5.5257, mean 5.3264 sd 0.1767 (5.107-5.546); diff -1.6703, Welch se 0.1596 df 6.35, 95% CI [-2.0558, -1.2849]. Sender bug: RL2 jobs
  used `paper-e9c-rl2-s$s` with `$s` unset, so the four wrote one folder; per-seed `rl2_eval.jsonl` rebuilt from each job's own jobq
  log (train_seed 1-4 confirmed in the job records; seed 4 rebuilt file byte-identical to the shared folder). RL2 placement: s1, s3 laptop
  RTX 3080; s2, s4 AWS T4. No Google. Tex: two 5-seed rows in Table xland (table resized to line width), Result sentence, limits item 9.
- **E4a rung 2 read -> rung 3 sent** (all 54 rung-2 runs done; `~/bf-venv/bin/python e4_halving.py rung3 --write`, paper-e34 83e947d6):
  ppo c6 0.335 / c14 0.311; rppo c14 0.316 / c21 0.304; rl2na c0 0.313 / c23 0.238 (det, 20M, 3 seeds). Rung 3 (77M) = jobs 2832-2837,
  batch paper-e4a-r3, caps $16.49 (paper AWS spend so far $18.9 in all, E3/E4 part ~$4.5).
- **E2 merge (paper-e1 side) done:** paper-e1-e2 merged into paper-e1 c727778d; bit check (INTEGRATION.md command, harlow+maze, block
  700000) before/after SAME after blanking habit_s/planner_s. Lives script `native/gym/paper-e2.sh` (a1d2346d; smoke r1 NT=2 OK);
  ten jobs 2838-2847 (batch paper-e2). paper-e34-e2 NOT merged: paper-e34 has rung-3 jobs, and E4a finals/E3 will copy it.
- **E5 pathway ablation: rule paper-e5 written and sent** (paper-e1 257673b8, native/findings/paper_e5.md). Arms on E1's ten raisings,
  nofm, way D, no self-imitation, fresh blocks: a0 lr=0; a1 fast maps only; a2 fastF=0+thaw; a3 fast+thaw (reference); a4 = E1's nofm d
  lives reused (a3 + self-imitation); a5 a3+exHold=1000000; a6 a3+frz=0. Primary H3b: paired a3-a0 over raisings, PASS if t_9 CI low > 0
  and mean > a3's between-raising half-width; WEAK / FAIL otherwise. Prediction PASS. Smoke: a0 == fastF=0-no-thaw bit for bit; a5 0
  head switches. Jobs 2848-2857 (batch paper-e5), ~120 vCPU-h, caps $14, spot ~$2.
- **E6 READ** (paper-e6 ec20f05d, findings s.8; cell result files committed in paper-e6-stack 895d7e25, -rt dc424c73, -port 7536bd20):
  A-kept-PyThunder PASS +7.8 [+4.0, +11.6]; B-ERHEA_PI (library on-off) PASS +22.4 [+14.0, +30.9]; C stack-reset INCONCLUSIVE +3.3
  [-7.9, +14.5] (predicted PASS: missed; tsW seed 31 collapses in fights 4-7); A-kept-ERHEA_PI +4.6 [-5.9, +15.1], A-second-ERHEA_PI
  +1.6, A-second-PyThunder +2.4, A-kept-EmcmAi -4.2, A-second-EmcmAi -2.0, B-TeraThunder +4.8 [-4.0, +13.6] (health PASS), D +2.6
  [-1.3, +6.5], E1 -4.4, E2 +5.8: all INCONCLUSIVE as predicted. Not yet in the old tex (board todo).
