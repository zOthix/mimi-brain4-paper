# Code and data for "Deployment-Time Plasticity and Experience-Driven Memory in a Compact Recurrent Reinforcement Learner: An Empirical Study with Pre-Specified Decision Rules"

The agent studied in the paper is called **Mimi**: a compact recurrent RL agent (a gated recurrent actor-critic with a
meta-learned initialisation, a small plastic parameter subset and experience-driven memories). The paper uses the name
Mimi throughout; in the code the agent library is `libbrain4` ("brain v4").

This repository holds the code and the result files behind the numbers reported in the paper: the agent library
(libbrain4, i.e. Mimi), the task suite and its scorer, the baselines, the pre-registered
decision rules, the result files with their verdicts, and the figure scripts.

Licence: **PolyForm Noncommercial 1.0.0** (`LICENSE`). Research, teaching and other non-commercial use are allowed.
Commercial use needs a separate licence from the authors.

Required Notice: Copyright (c) 2026 Rana Aitsam (K-hive Pvt Ltd) and Anab Batool Kazmi.

## Layout: one folder per measurement commit

The experiments were measured on several commits of one private research repository. Each table is tied to the commit on
which its numbers were measured, so this release keeps **one self-contained snapshot per measurement commit**. A snapshot
holds only the parts of `native/` that its experiment needs: the agent library, the task suite, the scripts, the rules and
the results. Scripts are run **from inside the snapshot folder** (they use paths such as `native/gym/...`). `PROVENANCE.md`
lists the original commit of every snapshot.

| folder | experiments | contents |
|---|---|---|
| `agent/` | E1, E2 (agent side), E5, E11, E15 | libbrain4 at the headline commit, the task suite (`native/gym`, with the 8 sealed blind families in `native/gym/blind` and their seal `SEAL.txt`), the 10 meta-trained minds (`native/minds`, `native/results/paper/e1/r*.b4`), every life file and verdict |
| `agent-current/` | E1-CURRENT | the later core (sense loop on, CPU raisings): the 10 minds c1-c10, lives, verdict |
| `baselines/` | E2 (baseline scores), E3, E4a-c, R1, R2 | PPO, recurrent PPO and RL2-style baselines (`native/bench_fair`, Stable-Baselines3), the failure-memory wrapper (`fmem.py`) and its unit test against the C header, scores, verdicts |
| `matches/` | E6, R3 | repeated fights in DareFightingICE through libbrain4 (`native/fight`), round files of every cell, verdicts; the cores of E6 cells a/b, d and e as patches in `cores/` |
| `fewshot/` | E8 | the Omniglot reader (`native/image/b4_omni.c`), the Vinyals splits, the three raised encoders (`w64.b4`), the reads, the prototypical-network baseline and its logs |
| `xland/` | E9c | the XLand-MiniGrid adapter and RL2 baseline (`native/bench/xland`), evaluation files, verdict |
| `rules/` | all | the pre-registration plan (`p0-runplan.md`); each experiment's own rule is in its snapshot's `native/findings/paper_*.md` |
| `followup-fmem2/` | Section 7.4 / Supplement S18 (follow-up, not pre-registered) | the revised failure memory (`brain4_fmem.h` v2: switches sa, pc, ad), its probe, runner and verdict reader, the lives of 6 minds x 3 blocks and the verdict; see its README |
| `figures/` | Figs. 1-6 | TikZ sources of the method figures, `make_data_figs.py` and the summary data it plots (`figures/data/*.json`) |

`native/findings/*.md` are the lab notes written while the experiments ran: the rule of each experiment (committed before
its first run), predictions, and what was read. They mention job numbers and machine types; host names were replaced
by neutral labels (`lab-server`, `aws-host-N`, `host-laptop`) and paths made relative for this release.

## Requirements

- Linux x86-64 (tested: Debian 12 / Ubuntu 22.04+ and Manjaro), gcc 12+ or clang 15+, CMake 3.16+, Python 3.10+ (standard
  library only for every verdict script).
- Optional: CUDA (nvcc) for GPU meta-training; OpenMP.
- Baselines (`baselines/`): `native/bench_fair/setup_env.sh` makes a venv with CPU torch, stable-baselines3 2.9.2,
  sb3-contrib 2.9.2, gymnasium.
- E6/R3: DareFightingICE 7.1 and the competition bots, fetched by `native/fight/setup_fice.sh` / `setup_bots.sh` from
  their public sources (not redistributed here). Java 17+.
- E8: Omniglot (Lake et al.), fetched and converted by `native/image/paper-e8-prep.py` (not redistributed).
- E9c: XLand-MiniGrid (JAX), from its public source.

## Build

```bash
cd agent
cmake -S native -B native/build/m9 -DCMAKE_BUILD_TYPE=Release
make -C native/build/m9 -j4 b4_gym_lib       # the task suite runner on libbrain4
```

The same two lines build every snapshot (`fewshot/` also has the target `b4_omni`; `matches/` needs `brain4_shared`).
The build uses `-ffp-contract=off` and no fast-math: CPU lives are bit-identical on one platform and build.

## Re-reading every verdict from the result files (minutes, no training)

Each command prints the table and the VERDICT line of its pre-registered rule.

| experiment | run from | command | expected (paper) |
|---|---|---|---|
| E1 | `agent/` | `python3 native/gym/paper-e1-verdict.py` | 0.498 (95% CI 0.480-0.515); PASS (the rule's baseline constant is the earlier 0.094; the E4a best, 0.0977, is printed by the E4 verdict) |
| E2 | `agent/` | `python3 native/gym/paper-e2-verdict.py` | agent 0.0672 vs best baseline (PPO) 0.0569; PASS (narrow) |
| E5 | `agent/` | `python3 native/gym/paper-e5-verdict.py` | a3 - a0 = +0.1810 (t9 CI +0.1684..+0.1936); PASS |
| E1-CURRENT | `agent-current/` | `python3 native/gym/paper-e1cur-verdict.py` | mean 0.4633 (CI 0.4448-0.4819); PASS |
| E3, E4 | `baselines/` | `python3 native/bench_fair/paper_e4_verdict.py`, `python3 native/bench_fair/paper_e3.py verdict` | E4a best PPO c14 0.0977; E3 PPO+memory 0.2708 |
| R1 | `baselines/` | `python3 native/bench_fair/paper_r1_verdict.py` | held-out best entry 0.0992; PASS (held-out, blind) |
| R2 | `baselines/` | `python3 native/bench_fair/paper_r2.py verdict` | best entry rppo+pathway 0.0847; PASS |
| E6 | `matches/` | `F=native/results/fight; python3 native/fight/paper_e6_verdict.py --a $F/e6-table3 --b $F/e6-lib --c $F/e6-reset --cref $F/e6-stackW-ref --d $F/e6-rt --e $F/e6-port` | A-kept-PyThunder +7.8 PASS, B-ERHEA_PI +22.4 PASS, the rest INCONCLUSIVE (same lines as `E6-VERDICT-1127.txt`) |
| R3 | `matches/` | `python3 native/fight/paper_e6_verdict.py --c native/results/fight/e6c2 --cref native/results/fight/e6c2 --seeds-c 51,52,53,54,55,56,57,58,59,60` | +3.64 [+2.29, +4.99]; PASS |
| E8 | `fewshot/` | `python3 native/image/paper-e8-verdict.py` | 5-way 1-shot 0.8832 vs protonet 0.9631; FAIL |
| E9c | `xland/` | `python3 native/bench/xland/paper_e9c_verdict.py` | B2 3.6561 vs RL2 5.3264, diff -1.670 [-2.056, -1.285]; FAIL |
| Follow-up (7.4) | `followup-fmem2/` | `python3 native/gym/fmem2-verdict.py` | blind 0.063 -> 0.118, +0.0552 (se 0.0017); held-out +0.0015 (se 0.0019); PASS |

The exact usage of each script is in its header comment; the "read" sections of `native/findings/paper_*.md` give the
command that produced the committed verdict.

## Reproducing lives (CPU, bit for bit)

The saved minds reproduce their deployment lives bit for bit on CPU. Smallest check (one held-out family, the headline mind, one fresh block, both arms; about 1 minute on 4 threads,
including the build):

```bash
cd agent
THREADS=4 FAMS=harlow TB=8710000 FMWAY=fm OUT=native/results/check bash native/gym/meta5-hold.sh live m3
for a in d dbe; do diff <(grep '^GYM harlow' native/results/check/m3_${a}_8710000.txt) \
                        <(grep '^GYM harlow' native/results/paper/e1/fm/m3_${a}_8710000.txt) && echo "$a SAME"; done
```

Expected: `d SAME`, `dbe SAME` (the `GYM harlow ...` lines `... 0.781 0.685 0.010` and `... 0.763 0.635 0.014`). The
script also prints an `INTERIM ... lives missing` line: that is the E1 interim reader noting the other minds were not
lived in this check.

Full E1 lives of one mind (ten families, three fresh blocks, with and without failure memory):
`bash native/gym/paper-e1.sh live m3` (about 2-4 h on 16 threads). E15's machine check:
`bash native/gym/paper-e1.sh repro` (must print `E15-CPU SAME`).

## Meta-training

`bash native/gym/paper-e1.sh raise NAME SEED0` meta-trains one mind (GPU when nvcc and a CUDA GPU are present, about
6-10 h; CPU is slower). Meta-training on GPU is not bit-reproducible (see the paper's reproducibility section); the minds
used in the paper are the files in this repository.

## Hardware used

CPU lives: AWS c6a/c7a instances (AMD EPYC), a 24-thread lab server and a laptop (Debian / Manjaro, gcc). GPU
meta-training: a laptop NVIDIA GPU and cloud GPUs. Baseline training: AWS CPU instances. Each result folder notes the
machine where that mattered (`machine-*.txt`, `*.lives-host.txt`).

## Not included (available from the authors on request)

- Baseline model checkpoints (240 Stable-Baselines3 `.zip` files of E3, E4a and R2 finals, about 2 GB): their scores are
  in the result JSON files.
- End-of-fight minds and skill libraries of E6/R3 (`*.b4`, `*.lib`), the E9c B2 minds, and the newborn files of E8.
- Raw files behind the figures that come from earlier development lines (`figures/data/*.json` name their sources).
- Public benchmarks and games (XLand-MiniGrid, Omniglot, DareFightingICE and the competition bots) are not
  redistributed; the setup scripts fetch them from their original sources.

## Citation

See `CITATION.cff`.
