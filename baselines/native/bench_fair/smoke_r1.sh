#!/bin/bash
# R1 smoke (paper worker #11): ppo c14 s101 E4a 77M on ONE blind family (bandit3), block 8710000, full lives (32 x 12000), --sample 1.
# Pass = the det lives equal the stored E2 score file's bandit3 lives on block 8710000 exactly; and the sto read exists.
set -u
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
O=native/results/paper/r1/smoke; mkdir -p $O
for ALG in ppo rppo; do
$V/bin/python native/bench_fair/ho_run.py $ALG 14 101 final 1 --score_model native/results/bench_fair/paper/e4a/final/final/models/${ALG}_c14_s101_77M.zip \
  --fams bandit3 --blocks 8710000 --sample 1 --out $O/$ALG &
done; wait
$V/bin/python - <<'PY'
import json
ok=True
for alg in ("ppo","rppo"):
    n=json.load(open(f"native/results/paper/r1/smoke/{alg}/final/score_{alg}_c14_s101_77M.zip.json"))["blocks"]["8710000"]
    o=json.load(open(f"native/results/paper/e2/base/{alg}/final/score_{alg}_c14_s101_77M.zip.json"))["blocks"]["8710000"]
    same = n["lives"]["bandit3"] == o["lives"]["bandit3"]; ok &= same and "sto" in n
    print(alg, "det", n["per_family"]["bandit3"], "stored", o["per_family"]["bandit3"], "SAME" if same else "DIFF", "sto", n.get("sto",{}).get("per_family"))
print("SMOKE", "PASS" if ok else "FAIL")
PY
