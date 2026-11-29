# Paper E3 / E4 baselines (branch paper-e34, off bench-fair-baselines 2103ea70)

Rules: `~/brain-grants/paper/review-2026-11-25/p0-runplan.md`, sections E3 and E4 (written before any run; not changed here).
Every number below comes from a result file in `native/results/bench_fair/` with its commit.

## Code (commit of this section)
- `native/bench_fair/ho_run.py`: paper flags, all OFF by default (a run without them keeps its bits): `--blocks` (extra life blocks scored at
  every checkpoint; RNG states put back, so training goes on as without the flag), `--save_model 1` (SB3 zip at every checkpoint),
  `--fmem SETTINGS` (the failure memory between act and task, training and scoring), `--logstd_clamp LO,HI` (PPO, E4c).
- `native/bench_fair/fmem.py`: Python port of `native/src/brain4_fmem.h` (copied unchanged from playmix-brain4-meta4 500876a1, sha256
  98fb529d...). Every float operation of the C done in float32. Wrapper `gymbandit.with_fmem`; set-up as `native/gym/b4_gym.c` fmem_new
  (defaults + `pos=0,keep=1,slots=65536,k=1.5`, skip senses 6 and 7 = GO_RP, GO_RN; current senses + reward of the last act; new store a life).
- Unit test `native/bench_fair/test/test_fmem.py` (C driver `fmem_drv.c`): 6 settings texts x 60,000 recorded thoughts over 10 families,
  **max |a_C - a_py| = 0.00e+00, per-life counters equal: PASS** (`test/test_fmem.out`). The first version (double sums) failed by up to 2.0
  (near-cancelled leans flip when keep=1 scores reach thousands); fixed by float32 emulation before any run.
  Cost: about 93 us a thought on top of the gym's 19 us (laptop).
- `e4_halving.py` (E4a selection, committed before rung 2), `paper_e4_verdict.py` (rule paper-e4), `paper_e3.py` (E3 pick + rule paper-e3),
  `paper_job.sh` (runs side by side, one thread each), `duan.py` CIDs `16na` and `duan` (E4b).
- Rung 1 inputs: the 144 PPO/RecurrentPPO 5M tuning files were only in the old laptop worktree `bench-fair` (48 committed); all 216 tuning
  files and the old finals are now committed here (`ho/tune`, `ho/final`, `ho_dup/final`). Re-ranking reproduces bench_fair.md (ppo c22
  0.350, rppo c14 0.327, rl2 c16 0.290).

## Decisions fixed before the runs (not in the plan's text; stated in the scripts' docstrings)
- rl2na has no 24-config grid: its rung-1 score is its own 5M result where one exists (c0, c16) and the rl2 grid's otherwise (log_std rule kept).
- Rungs 2-3 run on this branch's gym (the meta4 gym of the finals); PPO/RecurrentPPO's rung 1 ran on the older gym (control job 412 showed
  the same numbers to 3 decimals).
- E3 wraps each algorithm's E4(a) halving winner, so the memory-off arm is exactly E4(a)'s finals. The E3 search therefore waits for rung 3.
- E4(b): the rule's mode is sampled acts (det reported); Duan-style = LSTM 256 (sb3-contrib has no GRU), entropy 0.01, 32,000-thought rollouts.
- Tuning effort: ours = E11's logged v4-side tuning 581.5 CPU thread-h (+7.4 GPU-h), a lower bound (D/EVO search not logged).
- The baseline gym (bench-fair-baselines) differs from meta4 e002b2bc (E1's) only by families added "only when named" and extra statistics.

## Log
- 2026-11-26 22:20 smoke (laptop, ced0879d): PPO c22 seed 101, final mode 0.3M, checkpoints 0.15M and 0.3M, with `--blocks 700000,8710000
  --save_model 1` vs without: every life's eff equal at both checkpoints and at the end, log_std equal (training unchanged), the extra
  block 700000 equal to the main score life by life; models saved. rl2na c16 seed 101 (det + sampled, the torch-reseed path), the same test:
  every life equal (det and sampled) at both checkpoints and at the end, log_std equal at 0.3M: **PASS**. Caveat: this early, both runs sit
  on a constant-act score (0.0725), so the life-by-life identity is a weak check; the equal log_std after the block scoring (the training path)
  is the strong one.
- 2026-11-26 22:31 jobq smoke job 2691 (`paper_smoke.sh`; jobq placed it on the laptop): final + blocks + models, tune + `--fmem k=0.5`,
  `--logstd_clamp -5,1`, Duan configs 16 / 16na / duan: SMOKE-OK.
- 2026-11-26 22:35 SENT: E4a rung 2 (`e4_halving.py rung2` -> `paper/e4a/rung2.json`, commit 6ba00fdd): jobq 2692-2709, one job a config
  (3 seeds, 20M, tune mode), batch paper-e4a-r2; E4b jobq 2710 (`paper_e4b.sh 20000000 1..5`, 15 runs), batch paper-e4b; E4c jobq
  2711-2712 (PPO c22 `--logstd_clamp -5,1`, seeds 101-105 / 106-110, 77M, blocks + models), batch paper-c. All `--prefer aws --prio 3`.
  Job 2704 was first placed on the laptop and killed there (laptop RAM low; my local smoke was running), requeued to AWS by jobq.
  Caps (worst case, on-demand x1.5 at the slowest measured speed): rung 2 $36.6, E4b $7.2, E4c $8.3; expected spend at spot about $3-5.

- 2026-11-27 04:20 PKT READ (paper lead #5, `paper_e4_verdict.py` with ~/bf-venv python, output `paper/E4-VERDICT-0427.txt`):
  **E4b NOT-FAITHFUL.** Duan 5-arm bandit n=100 (5 seeds each, sampled acts = the mode): c16 58.61 (se 3.53), c16na 55.53 (se 2.96),
  Duan-style config 59.90 (se 0.84); det beside: 61.23 / 56.91 / 54.56. Published RL2 78.7: no config within 2 se. Several seeds sit at
  ~50 (one arm's expected pay, no in-context learning: c16 s4 s5, c16na s1 s3). By rule the paper keeps "our implementation of RL2" and
  says it is not calibrated to the published number (about 19-23 below). **E4c (reported, no rule):** PPO c22 with log_std clamped to
  [-5, 1], 77M, 10 seeds: fresh blocks 0.0868 (se 0.0023), block 700000 0.0826 (se 0.0030), 0 seeds with NaN-guard skips (old c22 finals
  first skipped at 80.3-82.6M). E4a still INCONCLUSIVE (halving not finished). Tuning thread-h: ppo 36.3, rppo 104.5, rl2na 99.6 vs ours
  >= 581.5 -> no "at least our effort" claim for any algorithm.

## How to resume (on lab-server, `cd ~/godGame/.claude/worktrees/paper-e34`, git pull first; commit results with `git add -f`)
1. When batch paper-e4a-r2 (2692-2709) is done: `python3 native/bench_fair/e4_halving.py rung3 --write`, commit, `python3 native/bench_fair/paper_submit.py r3`.
2. When paper-e4a-r3 is done: `e4_halving.py final --write`, commit, `paper_submit.py fin` (E4a finals) and `paper_submit.py e3s` (E3 search).
3. When paper-e3-search is done: `python3 native/bench_fair/paper_e3.py pick --write`, commit, `paper_submit.py e3f`.
4. Reads: `paper_e4_verdict.py` (E4a/b/c, tuning effort, E1-BASE line), `paper_e3.py verdict`; results under native/results/bench_fair/paper/.
5. Spend: `grep -E "job=paper/(e4a|e4b|c-|fin|e3)" ~/.claude/brain-runs/aws-spend.txt`; stop and report if paper jobs pass $40 in all (caps: E4 ~$20, E3 $14).

## Budget line (28 Nov 2026)
User 2026-11-28 ("we got alot of aws money so its all good"): the paper E3/E4 stop line is raised from $40 to about $90 of worst-case max-usd caps (free AWS credit). Worst case: 18.9 spent + 32.94 E4a finals + 3.87 E3 search + 32.94 E3 finals = 88.65. Expected real spend about half the caps.

## Budget line (28 Nov, second raise)
User 2026-11-28 via coordinator: paper stop line raised to about $135 worst-case caps (free AWS credit). e3f dry caps $77.82; worst case 18.9 + 32.94 + 3.87 + 77.82 = 133.5. Expected real spend about half.

## E3 grid edge (flag for authors)
The E3 search picked k=3 for ppo and rppo, the top of the grid {0.5,1.5,3}; a larger k was not tried (scores still rising: ppo 0.411 -> 0.460, rppo 0.416 -> 0.452). A reviewer will ask. rl2na picked k=1.5 (interior). The paper must say the grid was not bracketed on the high side.
