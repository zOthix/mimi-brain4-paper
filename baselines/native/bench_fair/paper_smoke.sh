#!/bin/bash
# paper_smoke.sh -- tiny AWS smoke of the paper E3/E4 code: a final run with extra blocks + saved model, a tune run with the failure memory,
# a clamped PPO run, a short Duan run of each E4b config. Results native/results/bench_fair/paper/awssmoke/.
set -u; O=native/results/bench_fair/paper/awssmoke
bash native/bench_fair/paper_job.sh $O final 200000 100000,200000 "--blocks 8710000 --save_model 1 --n_eval 4 --life 2000" ppo:22:101 rl2na:16:101 || exit 1
bash native/bench_fair/paper_job.sh $O tune 100000 100000 "--fmem k=0.5 --n_eval 4 --life 2000" rl2na:16:1 rppo:14:1 || exit 1
bash native/bench_fair/paper_job.sh $O/clamp final 100000 100000 "--logstd_clamp=-5,1 --n_eval 4 --life 2000" ppo:22:101 || exit 1
V=${BENCH_VENV:-$HOME/bf-venv}; export DUAN_OUT=$O/duan
for c in 16 16na duan; do $V/bin/python native/bench_fair/duan.py rl2 bandit 100 5 64000 1 $c || exit 1; done
echo SMOKE-OK
