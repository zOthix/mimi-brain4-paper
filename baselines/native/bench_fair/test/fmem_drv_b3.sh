#!/bin/bash
# Prove fmem.py b3=1 == the current core's brain4_fmem.h (allround, B3 fix) and b3 absent == the old header (unchanged test).
set -e
cd ~/godGame/.claude/worktrees/paper-e34
T=$(mktemp -d); git -C ~/godGame show origin/playmix-brain4-allround:native/src/brain4_fmem.h > $T/brain4_fmem.h
git -C ~/godGame show origin/playmix-brain4-allround:native/src/brain4_pmath.h > $T/brain4_pmath.h
echo "header sha $(sha256sum $T/brain4_fmem.h | cut -c1-16) from allround $(git -C ~/godGame rev-parse --short origin/playmix-brain4-allround)"
PY=${PY:-python3}
FMEM_HDR_DIR=$T FMEM_B3=1 $PY native/bench_fair/test/test_fmem.py
echo "---- old header, b3 absent (must be the old PASS):"
$PY native/bench_fair/test/test_fmem.py
