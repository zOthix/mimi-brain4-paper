#!/usr/bin/env bash
# Rule paper-e9c sender. Run from the paper-e9c worktree root (clean, committed). usage: paper_e9c_send.sh smoke|real
# Jobs copy native/ at launch; AWS copies have no .git: the commit travels as PAPER_COMMIT. Result dirs: native/results/xland/<arm>.
set -euo pipefail
MODE=${1:?smoke|real}; BQ=<runs-dir>/jobq
C=$(git rev-parse --short HEAD); git diff --quiet && git diff --cached --quiet || { echo "dirty tree"; exit 1; }
SET="cat=1,lr=0.003,fast=1,fastF=0,slowK=1,ent=0.005,ext=0"     # xland-2 B2, unchanged (jobq job 2172)
if [ "$MODE" = smoke ]; then
  $BQ submit --agent paper --label e9c-smoke-b2 --kind cpu --threads 16 --hours 0.5 --prefer aws --prio 3 --max-usd 0.4 --batch paper-e9c-smoke -- \
    env PAPER_COMMIT=$C XL_SEED=2 XL_N=64 bash native/bench/xland/run_xland.sh paper-e9c-smoke-B2 "$SET" 524288
  $BQ submit --agent paper --label e9c-smoke-rl2 --kind gpu --threads 4 --hours 0.4 --prefer aws --prio 3 --max-usd 0.5 --batch paper-e9c-smoke -- \
    env PAPER_COMMIT=$C RL2_ARGS="--train_seed 1" bash -c 'PATH=$HOME/.pyenv/versions/3.11.9/bin:$PATH exec bash native/bench/xland/rl2/run_rl2.sh paper-e9c-smoke-rl2 33554432'
else
  for s in 2 3 4 5; do
    $BQ submit --agent paper --label e9c-b2-s$s --kind cpu --threads 16 --hours 3.5 --prefer aws --prio 3 --max-usd 1.2 --batch paper-e9c -- \
      env PAPER_COMMIT=$C XL_SEED=$s bash native/bench/xland/run_xland.sh paper-e9c-B2-s$s "$SET" 40000000
  done
  for s in 1 2 3 4; do
    $BQ submit --agent paper --label e9c-rl2-s$s --kind gpu --threads 4 --hours 0.5 --prefer aws --prio 3 --max-usd 0.6 --batch paper-e9c -- \
      env PAPER_COMMIT=$C RL2_ARGS="--train_seed $s" bash -c 'PATH=$HOME/.pyenv/versions/3.11.9/bin:$PATH exec bash native/bench/xland/rl2/run_rl2.sh paper-e9c-rl2-s$s 67108864'
  done
fi
