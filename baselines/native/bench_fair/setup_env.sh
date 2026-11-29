#!/bin/bash
# Build libgymenv.so and a python venv with SB3 + sb3-contrib + MinAtar (CPU torch). Run from the worktree root. Idempotent. Prints the python to use as PY=...
set -e
BF=native/bench_fair; V=${BENCH_VENV:-$HOME/bf-venv}
SUDO=$(command -v sudo || true)
if ! command -v gcc >/dev/null; then $SUDO apt-get update -qq && $SUDO apt-get install -y -qq gcc >/dev/null; fi
gcc -O2 -shared -fPIC -I native/gym -I native/src -o $BF/libgymenv.so $BF/gymenv.c native/gym/gym.c native/gym/gym_blind.c native/gym/blind/families.c -lm
if [ ! -x $V/bin/python ]; then
  rm -rf $V
  python3 -m venv $V 2>/dev/null && [ -x $V/bin/pip ] || { rm -rf $V; $SUDO apt-get update -qq >/dev/null 2>&1; $SUDO apt-get install -y -qq python3-venv python3-full python3-pip >/dev/null 2>&1; python3 -m venv $V 2>/dev/null && [ -x $V/bin/pip ] || { rm -rf $V; python3 -m venv --without-pip $V && { curl -sS https://bootstrap.pypa.io/get-pip.py | $V/bin/python - -q; } || { rm -rf $V; python3 -m pip install -q --break-system-packages virtualenv; python3 -m virtualenv -q $V; }; }; }
  $V/bin/pip install -q --upgrade pip
  $V/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  $V/bin/pip install -q "stable-baselines3==2.9.2" "sb3-contrib==2.9.2" MinAtar gymnasium numpy
fi
$V/bin/python -c "import torch,stable_baselines3,sb3_contrib,minatar;print('env ok',torch.__version__,stable_baselines3.__version__)"
