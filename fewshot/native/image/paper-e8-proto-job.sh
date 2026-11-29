#!/bin/bash
# Rule paper-e8 (c): one protonet training+read. usage: SIDE=14|28 SEED=n SHOTS=1,5 [EPISODES=12000] [OUTN=name] native/image/paper-e8-proto-job.sh   (worktree root; CPU torch venv as bench_fair/setup_env.sh)
set -u; SIDE=${SIDE:?}; SEED=${SEED:?}; SHOTS=${SHOTS:-1,5}; EP=${EPISODES:-12000}; T=${THREADS:-16}; O=${O:-native/results/paper/e8/proto}; mkdir -p $O
for f in native/image/data/background.bin native/image/data/vinyals_test.bin; do [ -s $f ] || { echo "missing input $f"; exit 66; }; done
V=${PN_VENV:-$HOME/pn-venv}
if [ ! -x $V/bin/python ] || ! $V/bin/python -c "import torch,numpy" 2>/dev/null; then rm -rf $V; python3 -m venv $V 2>/dev/null && [ -x $V/bin/pip ] || { rm -rf $V; sudo -n apt-get update -qq >/dev/null 2>&1; sudo -n apt-get install -y -qq python3-venv python3-full python3-pip >/dev/null 2>&1; python3 -m venv $V; }
  $V/bin/pip install -q --upgrade pip && $V/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && $V/bin/pip install -q numpy || exit 1; fi
$V/bin/python -c "import torch;print('env ok',torch.__version__,'host',__import__('socket').gethostname())"
OUT=$O/${OUTN:-pn_s${SEED}_${SIDE}}.json
OMP_NUM_THREADS=$T $V/bin/python native/image/paper-e8-protonet.py --bg native/image/data/background.bin --test native/image/data/vinyals_test.bin --side $SIDE --seed $SEED --out $OUT --episodes $EP --shots $SHOTS || exit 2
[ -s $OUT ] || { echo "VERDICT INCONCLUSIVE paper-e8 protonet output missing $OUT"; exit 3; }; grep -h -o '"5_1": {[^}]*}' $OUT
