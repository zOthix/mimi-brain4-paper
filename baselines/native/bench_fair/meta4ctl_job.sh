#!/bin/bash
# meta4ctl_job.sh -- control (not part of any selection rule): the tuned PPO c22 and RecurrentPPO c14 re-run in TUNE mode (7 tuning families -> 3 validation
# families, 5M thoughts, seeds 1-3) on the meta4 gym, so the RL^2 tuning grid (run on the meta4 gym) can be read against them on the same gym.
# Results: native/results/bench_fair/ho_meta4ctl/tune/<alg>_c<cid>_s<seed>.json. Run from the worktree root.
set -u
V=${BENCH_VENV:-$HOME/bf-venv}; export BENCH_VENV=$V
native/bench_fair/setup_env.sh || exit 1
export GYMENV_LIB=$PWD/native/bench_fair/libgymenv.so OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=(); for r in "rppo 14" "ppo 22"; do for s in 1 2 3; do $V/bin/python native/bench_fair/ho_run.py $r $s tune 5e6 --out native/results/bench_fair/ho_meta4ctl & pids+=($!); done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; echo "== done $(date) rc=$rc"; exit $rc
