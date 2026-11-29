# paper-e9c: XLand-MiniGrid, 5 training seeds a side (B2 vs RL^2)

Branch `paper-e9c` (lab-server worktree `~/godGame/.claude/worktrees/paper-e9c`), off `e9ff9344` on playmix-brain4-benchmark: the commit
rule xland-2 was run from (core = allround 9de8cc94 merged at 8545a4ff, dclip=3; `xland_b4.py` and the rl2 files as of 4a738ee0).
This branch adds scripts and this note only. Source of the protocol: `brain_v4_benchmark.md` s.12 and s.15 (that branch).

## Exact protocol being repeated (xland-2)
- B2 side = jobq job 2172: `bash native/bench/xland/run_xland.sh xland2-B2 "cat=1,lr=0.003,fast=1,fastF=0,slowK=1,ent=0.005,ext=0" 40000000`
  (raise seed `XL_SEED`=1 default, 64 lives, stretch 4096, split 0.2; three evaluations, the headline is `eval_held_frozen.json`, eval seed 42,
  512 held-out rulesets, 10 episodes summed). Ran Google c2d-highcpu-16, 154 min, result 3.8006 +- 0.0822 (se over rulesets).
- RL^2 side = jobq job 2171: `bash native/bench/xland/rl2/run_rl2.sh xland2-rl2ep 67108864` (official script, 3 marked changes, GRU 1024,
  8192 envs, `train_seed` default 42, `eval_seed` 42), Google n1+T4, 23 min, 5.4032 +- 0.1053 at 67.1M (`rl2_eval.jsonl`, first line with
  transitions >= 40M).
- The existing runs count as seed 1 of each side: same commit, same script, same arguments (checked: `git diff e9ff9344 4a738ee0` adds only
  the verdict script; the rl2 dir and run_xland.sh are unchanged between). Only the machine differs (Google then, AWS now).
- xland-1's RL^2 (5.617) is NOT counted: it came from a 1e9-step run (a different learning-rate schedule), only read at 67.1M.
- The plan said "3 more RL^2 runs": that makes 4 RL^2 runs, not 5. To get 5 a side the plan needs 4 more; 4 new RL^2 runs are sent
  (about $0.2 each).

## Seeds (fresh: checked, no other XLand run or finding uses them)
- B2: `XL_SEED` 2, 3, 4, 5 (every earlier XLand raise used the default 1; the evaluation draw stays seed 42 as always).
- RL^2: `--train_seed` 1, 2, 3, 4 (the default and only earlier value is 42; the evaluation draw stays `eval_seed` 42).

## Rule paper-e9c (written before any run; not to be changed after)
5 seeds a side on xland-2's exact protocol and evaluation. Score per B2 run = `returns_mean` of `eval_held_frozen.json` (held-out rulesets,
slow weights frozen, 512 rulesets, 10 episodes summed); score per RL^2 run = `eval/returns_mean` of the first line of `rl2_eval.jsonl` with
`transitions` >= 40,000,000 (the 67.1M point). Report per side: mean, sd (n-1), 95% t interval (t_4); and the difference B2 - RL^2 with the
Welch 95% CI (Welch-Satterthwaite df). Verdict: PASS (B2 better) if the CI of the difference is above 0; FAIL if it is below 0;
INCONCLUSIVE otherwise (also INCONCLUSIVE while any of the 10 runs is missing). Prediction written now: FAIL or INCONCLUSIVE (one run each
favoured RL^2: 3.80 vs 5.40; a FAIL is the likeliest because B2's raise-to-raise spread on one seed's evaluation se is 0.08 against a gap
of 1.6). Never claimed: anything beyond XLand trivial-21k R1-9x9 at 40M (B2) / 67.1M (RL^2); not the 1e10 budget; not that B2 learns
in-task (per-episode reads are not part of this rule).
Verdict script: `native/bench/xland/paper_e9c_verdict.py` (stdlib only), prints the `VERDICT` line:
`python3 native/bench/xland/paper_e9c_verdict.py native/results/xland` run in the pulled results folder (lab-server worktree or laptop copy).
Directories read: `xland2-B2`, `xland2-rl2ep` (seed 1 of each; live in `brain4-benchmark/native/results/xland/` on lab-server: copy them in)
and `paper-e9c-B2-s2..s5`, `paper-e9c-rl2-s1..s4`.

## Sender and caps
`native/bench/xland/paper_e9c_send.sh smoke|real` (jobq, `--agent paper --prefer aws --prio 3 --batch paper-e9c`). B2: 16 threads,
3.5 h declared, cap $1.20 each (spot about $0.17/h x 3 h = about $0.5 each); RL^2: g4dn T4 (on demand: spot G quota is 0), 0.5 h, cap
$0.60 each (about $0.25 each). Smokes: B2 524,288 steps (2 stretches, then the 3 evaluations), RL^2 one meta update (33.5M), caps $0.4 + $0.5.
Hard cap by job caps: 4 x 1.2 + 4 x 0.6 + 0.9 = $8.1 (under the $10 total); expected about $3.5. No Google.

## Smoke 1 (2026-11-26/27) and a launch fix (no rule change)
- B2 smoke, job 2725 (AWS c6a.4xlarge, 15 min, about $0.18): OK. Raise 2 stretches, three evaluations printed (`returns_mean` 0.346 on a
  524k-step mind, as expected for a newborn), seed 2 recorded, `native/` copied without .git (commit via PAPER_COMMIT).
- RL^2 smoke, job 2726: FAILED, not a rule matter. First placed on AWS g4dn (VcpuLimitExceeded: the on-demand quota was used by other jobs),
  jobq requeued it onto the laptop, where the system Python 3.14 has no jaxlib 0.4.30 (needs Python < 3.13). The failed laptop venv was removed.
- Fix (launch environment only; the score, config and seeds are unchanged): the RL^2 jobs run with `PATH=$HOME/.pyenv/versions/3.11.9/bin:$PATH`
  (laptop: pyenv 3.11.9; AWS Debian 12: the directory is absent, so its system Python 3.11 is used, as in all earlier RL^2 runs).

## Smoke result and real batch (2026-11-27)
- RL^2 smoke on AWS g4dn T4, job 2765 (sender before the pyenv line, so plain system Python): OK, 12 min, $0.11, `rl2_eval.jsonl`-style
  EVAL line with `eval/returns_mean` (4.68 after one 33.5M update, a one-update run, not comparable to the 67.1M point) and `eval/returns_se`.
  The laptop venv `~/rl2-venv` was rebuilt with pyenv Python 3.11.9 (jax cuda12 sees the RTX 3080), so a laptop placement also works.
- Smoke 2 on the laptop (2764) died because two jobs raced to build that venv (exit 127); not a rule matter.
- **Real batch sent from commit f39aae3c, batch `paper-e9c`:** B2 seeds 2-5 = jobs 2772, 2773, 2774, 2775; RL^2 train_seed 1-4 = jobs
  2776, 2777, 2778, 2779. Spent so far on smokes about $0.5.
- Read: `python3 native/bench/xland/paper_e9c_verdict.py native/results/xland` after copying `xland2-B2` and `xland2-rl2ep` in.

## Result (read 2026-11-27 14:15 PKT, paper lead #6): VERDICT FAIL (as predicted)
```
B2  n=5 values 3.8006 3.2125 4.0497 3.5472 3.6705 mean 3.6561 sd 0.3101 95% t(4) CI [3.2710, 4.0412]
RL2 n=5 values 5.4026 5.4240 5.1263 5.1536 5.5257 mean 5.3264 sd 0.1767 95% t(4) CI [5.1070, 5.5459]
difference B2 - RL2 = -1.6703  Welch se 0.1596 df 6.35  95% CI [-2.0558, -1.2849]
VERDICT FAIL paper-e9c B2 3.6561 vs RL2 5.3264 (5 seeds a side; diff -1.6703, Welch 95% CI [-2.0558, -1.2849])
```
- RL^2 beats B2 on XLand-MiniGrid trivial-21k R1-9x9 (held-out, frozen) across 5 training seeds a side; the one-seed xland-2 gap
  (3.80 vs 5.40) holds. The paper reports this as a loss.
- Sender bug (no rule change, no rerun): the RL^2 job command used `paper-e9c-rl2-s$s` with `$s` unset, so all four RL^2 jobs wrote to
  one folder `paper-e9c-rl2-s` (it holds the last one, seed 4). Each job's own jobq log has its EVAL lines, and the jobs' `RL2_ARGS`
  show train_seed 1-4, so `paper-e9c-rl2-s1..s4/rl2_eval.jsonl` were rebuilt from those logs (`SOURCE.txt` and `job.log` in each).
  Seed 4's rebuilt file is byte-identical to the shared folder's file.
- Placement: RL^2 seeds 1 and 3 ran on the laptop GPU (RTX 3080, 2776, 2778), seeds 2 and 4 on AWS T4 (2777, 2779); seed 1 (xland2-rl2ep)
  on AWS T4. B2 all on AWS CPU. No Google. Cost: B2 4 x about 3 h c6a.4xlarge (two preempted, retried), RL^2 about 10-20 min each.
