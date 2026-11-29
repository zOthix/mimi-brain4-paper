#!/bin/bash
# Paper E11 (no rule: a measurement for the Reproducibility section): wall time per thought and peak memory of one benchmark life
# process on ONE thread, the headline mind m3 (native/minds/v4_meta3.b4), ways d and dbe in one call, with (fm) and without (nofm)
# the failure memory. NT lives a family x the held-out ten x 12,000 thoughts x 2 ways, block 700000 (already lived; scores here are
# not results). Wall includes the gym's own step. Output: native/results/paper/e11/time-<host>/time.txt
E=native/results/paper/e11/time-$(hostname); mkdir -p $E; NT=${NT:-4}
echo "== host $(hostname) cpu '$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')' nproc $(nproc) commit ${PAPER_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null)}" | tee $E/time.txt
cmake -S native -B native/build/m9 -DCMAKE_BUILD_TYPE=Release > /dev/null && make -C native/build/m9 -j$(nproc) b4_gym_lib 2>&1 | tail -1   # built before the clock (meta5-hold.sh re-checks it: a no-op of seconds inside the timed call)
for FW in nofm fm; do
  python3 - "$E" "$FW" "$NT" <<'PY' | tee -a $E/time.txt
import os, resource, subprocess, sys, time
E, FW, NT = sys.argv[1], sys.argv[2], int(sys.argv[3])
env = dict(os.environ, FMWAY=FW, TB="700000", NT=str(NT), THREADS="1", OUT=f"{E}/{FW}")
t = time.time(); r = subprocess.run(["bash", "native/gym/meta5-hold.sh", "live", "m3"], env=env, capture_output=True, text=True); w = time.time() - t
th = NT * 10 * 12000 * 2; rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
print(f"E11-TIME {FW} rc {r.returncode} thoughts {th} wall_s {w:.1f} ms_per_thought {1000*w/th:.4f} peak_rss_MB {rss:.1f} (max over child processes so far)")
PY
done
ls -l native/minds/v4_meta3.b4 | awk '{print "E11-MIND bytes", $5}' | tee -a $E/time.txt
