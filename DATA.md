# Data

All result files are plain text, JSON or JSON lines, written by the scripts in the same snapshot. Every number in the
paper's tables is printed by the verdict script of its experiment from these files (README, "Re-reading every verdict").

## Agent lives (`agent/`, `agent-current/`): `native/results/paper/<exp>/<way>/<mind>_<arm>_<block>.txt`

- `<way>`: `fm` (failure memory on) or `nofm`; `<arm>`: `d` (in-life learning) or `dbe` (with the deployment arbiter);
  `<block>`: the seed block (fresh blocks 8710000, 8720000, 8730000; benchmark blocks 700000-720000).
- `SGL <family> <life seed> ... | <score>`: one life; the last field is that life's trials-to-criterion score.
- `GYMSCORE ... heldout <mean>`: the arm's pooled score on the block. `VERDICT.txt`: the verdict script's output.
- Minds: `native/minds/*.b4` and `native/results/paper/e1/r1..r6.b4` (with `.sha256`) are the ten E1 minds
  (m3 = `v4_meta3.b4`, born0 = `native/results/meta5/bodyborn/born0.b4`, m3s2/m3s3 = `v4_meta3_s2/_s3.b4`);
  `agent-current/native/results/paper/e1cur/c1..c10.b4` are the E1-CURRENT minds. `train_*.txt` are meta-training logs.
- `e2/`: the eight blind families (sealed hash: `native/gym/blind/SEAL.txt`), agent lives and the baselines' scores (`e2/base`).
- `e5/`: the pathway ablation arms a0-a6 (`native/findings/paper_e5.md`).

## Baselines (`baselines/native/results/bench_fair/paper/`)

- `e4a/`: successive-halving search (rungs) and finals (`final/final/<alg>_c<config>_s<seed>.json`: score per checkpoint
  and per family, det and sampled acts). `e4b/`: RL2 calibration, `e4c/`: clamped PPO.
- `e3/`: failure-memory gain search and finals. `r2/`: plastic-pathway baselines. `../../paper/r1/`: R1 re-scores.
- Model checkpoints are not included (README, "Not included").

## Fights (`matches/native/results/fight/<batch>/`)

- `fresh-a-<arm>-<bot>-s<seed>.jsonl`: one JSON line per round (rounds won, health); `.log`: the fight's log;
  `machine-s<seed>.txt`: the machine. Batches: `e6-table3` (cell a), `e6-lib` (b), `e6-reset` + `e6-stackW-ref` (c),
  `e6-rt` (d), `e6-port` (e), `e6c2` (R3). `E6-VERDICT-1127.txt`: the E6 verdict output.

## Few-shot (`fewshot/native/results/paper/e8/`)

- `i1..i3/`: the three encoder initialisations: `w64.b4` (raised encoder; md5 in `eye.md5`), `train.txt` (raising log),
  `read.txt` (all reads), `data.sha` (hashes of the prepared Omniglot files). `proto/`: prototypical-network logs and
  results (`pn_s<seed>_<side>.json`).

## XLand-MiniGrid (`xland/native/results/xland/paper-e9c-*/`)

- `eval_held_frozen.json`, `eval_held_live.json`, `eval_official_frozen.json`: evaluation returns; `raise.jsonl`: training log.

## Figures (`figures/data/*.json`)

Summary values plotted by `figures/make_data_figs.py`; each JSON names the result files it was extracted from.
