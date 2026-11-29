#!/bin/bash
# R2 smoke (paper worker #11): (1) bits: the new ho_run.py with no R2 flag re-scores ppo c14 s101 (E4a 77M) on bandit3 block 8710000 = E2's lives;
# (2) the pathway alone on cuereward (4 lives x 3000 thoughts); (3) rppo c14 with --fast trains 0.2M (tune mode) and saves, scored with --fast.
set -u
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V; native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
O=native/results/paper/r2smoke; mkdir -p $O; H=native/bench_fair/ho_run.py
$V/bin/python $H ppo 14 101 final 1 --score_model native/results/bench_fair/paper/e4a/final/final/models/ppo_c14_s101_77M.zip --fams bandit3 --blocks 8710000 --out $O/bits > $O/bits.log 2>&1 &
$V/bin/python $H ppo 14 1 tune 1 --zero_learner 1 --fast 1 --fams cuereward --n_eval 4 --life 3000 --out $O/zero > $O/zero.log 2>&1 &
$V/bin/python $H rppo 14 1 tune 200000 --fast eta=0.0025,sig=0.1 --n_eval 4 --life 3000 --ckpt 100000 --save_model 1 --out $O/train > $O/train.log 2>&1 &
wait; tail -n 2 $O/*.log
$V/bin/python - <<'PY'
import json
O = "native/results/paper/r2smoke"; ok = True
n = json.load(open(f"{O}/bits/final/score_ppo_c14_s101_77M.zip.json"))["blocks"]["8710000"]["lives"]["bandit3"]
o = json.load(open("native/results/paper/e2/base/ppo/final/score_ppo_c14_s101_77M.zip.json"))["blocks"]["8710000"]["lives"]["bandit3"]
print("bits", "SAME" if n == o else "DIFF"); ok &= n == o
z = json.load(open(f"{O}/zero/tune/zero_s1.json")); print("zero", z["blocks"]["500000"]["score"], z["fast"]); ok &= z["fast"]["eta"] == 0.0025
t = json.load(open(f"{O}/train/tune/rppo_c14_s1.json")); print("train", t["status"], t["paper"]["fast"], t["final"]["score"]); ok &= t["status"] == "done" and t["paper"]["fast"]["sig"] == 0.1
print("SMOKE", "PASS" if ok else "FAIL")
PY
