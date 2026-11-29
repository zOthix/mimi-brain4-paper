#!/bin/bash
set -e
W=/tmp/e11f; rm -rf $W; mkdir -p $W/native
R=$HOME/godGame/.claude/worktrees/paper-e1/native
cp -r $R/src $R/gym $R/cuda $R/examples $R/tests $R/fuzz $R/CMakeLists.txt $W/native/ 2>/dev/null || true
cp -r $R/minds $W/native/minds
rm -rf $W/native/gym/*.sh 2>/dev/null || true
python3 /tmp/patch.py $W/native
cd $W
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release > /dev/null
make -C native/build -j2 b4_gym_lib 2>&1 | tail -2
