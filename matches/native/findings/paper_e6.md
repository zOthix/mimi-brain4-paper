# Paper item E6: FightingICE seeds, ablations and machine control (rule `paper-e6`, worker paper-e6, 2026-11-26)

Plan: `~/brain-grants/paper/review-2026-11-25/experiments-plan.md` E6 and `p0-runplan.md` Batch B (user OK 2026-11-26: "yes to credits use aws").
Everything below was written and committed BEFORE any life of this rule (strict rule 1). Nothing here is changed after a result.

## 1. Cells, cores and seeds

Each cell runs on the core and harness its paper claim was recorded on (scripts-only branches off it; `native/src` untouched):

| cell | what | branch (off) | script | seeds (fresh) | fights |
|---|---|---|---|---|---|
| a | Table 3 (`tab:single`) cells: newborn, kept, second (+ newborn2, the second's control on the same seed) vs ERHEA_PI, PyThunder, EmcmAi | `paper-e6` (95bb84d0: rule skill-fight-winner's send commit; skill-fight-bot's e5050f31 differs only in a verdict script) | `native/fight/paper_e6_table3.sh S K 100 e6-table3` | S = 36-40 (second lives 136-140); kept minds K = 76-80 | 5 kept-mind lives + 5 x 3 bots x 4 = 65 |
| b | library off / on, newborn, one fight, vs ERHEA_PI and TeraThunder | `paper-e6` (95bb84d0) | `paper_e6_lib.sh S 100 e6-lib` | 41-45 | 20 |
| c | reset-library arm tsW on seeds 31-33 (pairs with stackW 31-33, jobs 1403-1405), 8 fights | `paper-e6-stack` (04aa8bb3, stackW 31-33's commit) | `paper_e6_reset.sh S 8 100 e6-reset` | 31-33 (by design: stackW's seeds; tsW never lived on them) | 24 |
| d | ERHEA_PI on the game's clock, newborn then second (mind and library kept) | `paper-e6-rt` (6c958b60, rule 23.14's commit) | `paper_e6_rt.sh S 100 e6-rt` | 46-50 (second 146-150) | 10 |
| e | PORT vs PORT0 (library memory defaults), two lives (life 2 from each arm's own end mind and library), ERHEA_PI, pain on as fight-port | `paper-e6-port` (14ce7422, rule fight-port's commit) | `paper_e6_port2.sh S 100 e6-port` | 91-95 (life 2: 191-195) | 20 |
| f | 3-round matches cut from every fight above (secondary read; no new lives) | - | the verdict | - | 0 |

- **Seeds are fresh**: every game seed in every fight result on the laptop and on lab-server (all worktrees, all branches; 15,381 result files)
  was listed: used are 1-35, 61-75, 81-88, 99 and those plus 100-900, 2332-5132. Seeds 36-50, 76-80, 91-95 and their +100 are unused.
- **Arms side by side on one machine and seed** wherever the recorded script did so (run_botrule, lib on/off, PORT/PORT0); cell a lives all
  three bots and the kept mind of one seed on one machine; c runs alone on its machine (as stackW 31-33 did); d one game at a time.
- **Mode**: wait-for-both (input-sync), 100 rounds, the fight-test-mode default, for a, b, c, e. Real time only for d (a competition-clock claim).
- **The kept mind** (cell a): Table 3's kept arm began from `skillk/life1-s14..16.b4` (one tsW life of 100 rounds vs MctsAiZoning, run_keep.sh
  life 1). For fresh seeds a new kept mind is lived the same way (seeds 76-80) at the start of each seed's job, then used for all three bots of that
  seed, as s14-s16 were used across bots. MctsAiZoning's jar travels in `bots_local/ai` (not tracked) with the job.
- **Machine control (d)**: jobq cannot name an instance type. An 8-thread AWS job with no memory flag is shaped `c6a.2xlarge` (jobq
  `aws_shape`: cheapest of c6a/m6a/r6a with vCPU >= threads), which is how 23.14's jobs 1409-1410 got c6a.2xlarge; when c6a has no spot room
  job-runner tries `c7a.2xlarge`, and after 2 preemptions it goes on-demand. So the type is pinned in practice but not guaranteed, and it is
  spot, not on-demand as the plan said. Every job writes `machine-sS.txt` (instance type from the instance metadata, lifecycle, vCPUs, CPU model)
  and d keeps both players' per-frame time (`rt-*-p1/p2.json`: calls, late, mean_ms, max_ms, histogram). All cells use 8 threads so every
  ERHEA_PI job lands on the same shape. A seed of d on another type is reported and d is also read without it.
- Cell a's newborn2, and the kept mind's own life, are extra lives the plan did not count (it said 30 fights); they are what run_botrule.sh does
  and the second's control. Fights in all: 65 + 20 + 24 + 10 + 20 = 139 (about 64 machine-hours, see 3).

## 2. Rule `paper-e6` (verbatim in `native/fight/paper_e6_verdict.py`'s docstring)

- Per fight: last third = rounds 67-100 (34 rounds; the paper's definition, Table 3's "of 34"). W = rounds won in it (win == 1; a draw is not won,
  bug B5), H = mean health difference a round in it. A fight counts only if all 100 rounds are there.
- Per comparison: the paired difference over seeds of W (primary) and H (secondary), mean and 95% t interval (t with n-1 df, n seeds).
  **PASS** if W's interval is above 0, **FAIL** if below 0, **INCONCLUSIVE** otherwise or if a planned seed is missing. H gets its own word
  beside it; a disagreement is said, never used to change W's word.
- Comparisons: A-kept-BOT (kept - newborn, seed S) and A-second-BOT (second - newborn2, seed S+100) for ERHEA_PI, PyThunder, EmcmAi;
  B-BOT (on - off) for ERHEA_PI, TeraThunder; C (stack - reset, per seed the mean of W over fights 2-8; 3 seeds, t_2); D (second - newborn,
  real time; with D-c6a-only if a seed is off c6a.2xlarge); E1, E2 (PORT - PORT0, life 1 and life 2).
- Per cell: mean W and H with t intervals; AHEAD if H's interval is above 0, BEHIND if below, LEVEL otherwise.
- Printed, no verdict: whole-fight rounds won; c's slope of rounds won over 8 fights and the published pair (first third of fights 2-8);
  d's late rates, the bot's mean and slowest frame and the machine; (f) 3-round matches (rounds 1-3 ... 97-99, won with 2 of 3 rounds):
  the first match and the share of the 11 last-third matches won, per cell.
- Read: `python3 native/fight/paper_e6_verdict.py --a A --b B --c C --cref CREF --d D --e E` with the result dirs of the four worktrees (7).

## 3. Predictions (written now, from the existing 2-6-seed reads run through this verdict script)

Existing reads (same script, old seeds; W = last-third rounds won of 34):

| comparison | existing read | prediction |
|---|---|---|
| A-kept-ERHEA_PI | seeds 21-23: dW 0, +2, -12; mean -3.3 [-22.1, +15.5] | INCONCLUSIVE |
| A-second-ERHEA_PI | +5, +12, -6; +3.7 [-18.9, +26.2] | INCONCLUSIVE |
| A-kept-PyThunder | +12, +5, +12; +9.7 [-0.4, +19.7] (H +96.9 [+40.8, +152.9]) | PASS |
| A-second-PyThunder | -7, +18, -14; -1.0 [-42.8, +40.8] | INCONCLUSIVE |
| A-kept-EmcmAi | seeds 18-20: -3.0 [-16.2, +10.2] | INCONCLUSIVE |
| A-second-EmcmAi | +2.0 [-10.4, +14.4] | INCONCLUSIVE |
| B-ERHEA_PI | none (no single-fight ablation exists; against MctsAiZoning the library arms lost more, s.10.2, 2 seeds) | INCONCLUSIVE (direction not known) |
| B-TeraThunder | none (a newborn wins 0-26 rounds of 100 in fight 1 with the library) | INCONCLUSIVE (floor) |
| C | stackW 31-33: fights 2-8 last third 30.9, 30.7, 29.7 of 34; at 26-28 tsW fights 2-8 won about 70 of 100 against stackW about 93 | PASS |
| D | seeds 21-23, 34-35: dW 0, +6, +1, +4, -1; +2.0 [-1.6, +5.6] (newborn already 30.6 of 34: ceiling) | INCONCLUSIVE (second ahead on whole-fight rounds won in every seed, as before) |
| E1 | fight-port seeds 81-85: dW -7, +3, -9, -8, +3; -3.6 [-11.1, +3.9] | INCONCLUSIVE (lean negative) |
| E2 | none (needW, the growing memory, was WORSE than stackW against ERHEA_PI over kept fights: -19, -37) | INCONCLUSIVE |

Cells: a ERHEA_PI newborn AHEAD (27.3 of 34 at 21-23), kept and second LEVEL or AHEAD; PyThunder newborn LEVEL; EmcmAi all LEVEL or BEHIND
(no seed is expected to win it); d newborn and second AHEAD; e both arms AHEAD in life 1.
Power: with 5 seeds and a between-seed s.d. of about 7 rounds the interval is about +-9 rounds of 34; effects under that read INCONCLUSIVE.

## 4. Cost and caps (AWS free credits; never Google)

All jobs 8 threads (`c6a.2xlarge`, 8 vCPU, 16 GB; jobq's spot estimate 0.076 USD/h, on-demand 0.31 USD/h), `--prefer aws`, `--prio 3`.

| cell | jobs | hours a job (guess) | cap a job | spot / worst |
|---|---|---|---|---|
| a | 5 | 3.5 (kept mind 0.7, EmcmAi 0.5, PyThunder 0.5, ERHEA_PI 1.5-2) | 2.0 USD | 1.3 / 5.4 |
| b | 5 | 1.2 | 1.0 | 0.5 / 1.9 |
| c | 3 | 7 (8 fights x 50 min, one game) | 3.0 | 1.6 / 6.5 |
| d | 5 | 2.3 (23.14: 2.1 h) | 1.5 | 0.9 / 3.6 |
| e | 5 | 1.7 | 1.5 | 0.7 / 2.6 |
| all | 23 | about 64 machine-hours | 38 USD of caps | about 5 USD spot, about 20 USD worst |

Smokes (one per script and machine, 2 rounds a fight): 4 jobs, cap 0.3 USD each.
If a job lands on `gce` (Google): cancel it and send it again (common rules).

## 5. Smoke: PASS (jobq jobs 2730-2733, AWS c6a.2xlarge, 2 rounds a fight, seed 3 / 103, kept mind K = 3)
- 2730 (cells a, b, worktree paper-e6, spot): kept mind lived vs MctsAiZoning and saved (`kept-k3.b4`); run_botrule.sh lived all 4 lives
  against EmcmAi, PyThunder and ERHEA_PI (12 files of 2 rounds); lib on / off against ERHEA_PI and TeraThunder (liboff rounds carry no
  `skill` record, libon do). The verdict script reads every file (after 7eb6338d: a first third shorter than one round no longer divides by 0;
  a crash fix before any result, no rule change).
- 2731 (c, paper-e6-stack, spot): tsW lived 2 fights, the mind kept (`keep-s3.tsW.b4`), no library carried.
- 2732 (d, paper-e6-rt, spot): newborn then second on the game's clock; ours 0 late (slowest 13 ms), ERHEA_PI 1.81% and 1.84% late
  (23.14's smoke: 2.43, 2.25%; its seeds 1.1-3.1%); end mind and library carried.
- 2733 (e, paper-e6-port, on-demand by jobq's overflow): PORT and PORT0 lived 2 lives each; life 2 began from each arm's end state
  (PORT0 kept its pinned settings: 16 kinds, 0 sleeps; PORT 18 kinds, 2 sleeps).
- Every machine file says `c6a.2xlarge` (8 vCPU, AMD EPYC 7R13).

## 6. Jobs (sent 2026-11-26 about 19:30 UTC; agent paper, 8 threads, --prefer aws, --prio 3; send script `full-submit.sh` = the commands of 1)
- a: 2734-2738 (seeds 36-40, kept minds 76-80; batch e6-table3; cap 2.0 USD each; PAPER_COMMIT=7eb6338d)
- b: 2739-2743 (seeds 41-45; batch e6-lib; cap 1.0)
- c: 2744-2746 (seeds 31-33; batch e6-reset; cap 3.0; PAPER_COMMIT=3a564de1)
- d: 2747-2751 (seeds 46-50; batch e6-rt; cap 1.5; PAPER_COMMIT=1af359b7)
- e: 2752-2756 (seeds 91-95; batch e6-port; cap 1.5; PAPER_COMMIT=4fd3f4f0)
- Caps 38 USD in all; expected about 5 USD spot (about 20 worst). A job placed on `gce` is cancelled and resent (none at send time).
- ETA: depends on AWS room shared with the other paper jobs; at 4-6 in parallel about 12-16 h wall, c (7 h a job) the longest.

## 7. How to read

On lab-server, after all batches are done (results land in each worktree's `native/results/fight/`):

    W=~/godGame/.claude/worktrees; python3 $W/paper-e6/native/fight/paper_e6_verdict.py \
      --a $W/paper-e6/native/results/fight/e6-table3 --b $W/paper-e6/native/results/fight/e6-lib \
      --c $W/paper-e6-stack/native/results/fight/e6-reset --cref $W/paper-e6-stack/native/results/fight/e6-stackW-ref \
      --d $W/paper-e6-rt/native/results/fight/e6-rt --e $W/paper-e6-port/native/results/fight/e6-port

`e6-stackW-ref` holds the stackW 31-33 round files of jobs 1403-1405 (copied unchanged from the laptop's `brain4-stack` worktree,
`native/results/fight/stack-ERHEA_PI/fresh-a-stackW-ERHEA_PI-s{31..733}.jsonl`). Then: the VERDICT lines into the paper's p0-runplan reads log
(via the lead), status sheet, board.

## 8. Result (read 2026-11-27 ~15:20 PKT, paper lead #6; full output native/results/fight/E6-VERDICT-1127.txt)
| comparison | W = last-third rounds won (of 34), mean [95% t] | verdict | predicted |
|---|---|---|---|
| A-kept-ERHEA_PI | +4.60 [-5.88, +15.08] | INCONCLUSIVE | INCONCLUSIVE |
| A-second-ERHEA_PI | +1.60 [-3.18, +6.38] | INCONCLUSIVE | INCONCLUSIVE |
| A-kept-PyThunder | +7.80 [+4.03, +11.57] (H +72.8 [+55.7, +89.9]) | **PASS** | PASS |
| A-second-PyThunder | +2.40 [-7.86, +12.66] | INCONCLUSIVE | INCONCLUSIVE |
| A-kept-EmcmAi | -4.20 [-16.78, +8.38] | INCONCLUSIVE | INCONCLUSIVE |
| A-second-EmcmAi | -2.00 [-7.55, +3.55] | INCONCLUSIVE | INCONCLUSIVE |
| B-ERHEA_PI (library on - off) | +22.40 [+13.95, +30.85] (H +301 [+185, +417]) | **PASS** | INCONCLUSIVE |
| B-TeraThunder | +4.80 [-4.00, +13.60] (H +132.7 [+3.7, +261.8]: H PASS, disagreement stated) | INCONCLUSIVE | INCONCLUSIVE (floor) |
| C (stack - reset, fights 2-8, t_2) | +3.29 [-7.89, +14.46] | INCONCLUSIVE | PASS (missed) |
| D (second - newborn, game clock) | +2.60 [-1.29, +6.49] | INCONCLUSIVE | INCONCLUSIVE |
| E1 (PORT - PORT0, life 1) | -4.40 [-13.07, +4.27] | INCONCLUSIVE | INCONCLUSIVE (lean negative) |
| E2 (PORT - PORT0, life 2) | +5.80 [-4.68, +16.28] | INCONCLUSIVE | INCONCLUSIVE |
Cells: ERHEA_PI kept/second/newborn2 AHEAD, newborn LEVEL; EmcmAi kept/second/newborn2 BEHIND; library off BEHIND on both bots;
d both AHEAD, bot late 1.2-1.7% of frames, ours 0%; c tsW seed 31 collapses (fights 4-7 34-56 rounds won). Machines all c6a.2xlarge
except e seed 94 (laptop host-laptop).
