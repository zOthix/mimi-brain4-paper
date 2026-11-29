#!/usr/bin/env python3
"""Paper E3 unit test (run BEFORE any E3 run): the Python port fmem.py against the C header native/src/brain4_fmem.h on the same recorded
obs / reward / act stream. The stream is lived closed-loop through Brain Gym with the PORT in the loop (random and sticky acts, so walls,
felt losses and pays all happen), recorded, then replayed through the C header by fmem_drv.c. PASS = every act within 1e-5 and the same
per-life counters (still, paid, failed, biased, evicted), for each settings text below. usage (worktree root): bf-venv python test_fmem.py"""
import os, sys, struct, subprocess, tempfile, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H))
from gymbandit import GymLife
import fmem
FAMS = "maze detour watermaze nav forage bandit gonogo tool harlow probreversal".split()
SETS = ["pos=0,keep=1,slots=65536,k=1.5", "pos=0,keep=1,slots=65536,k=0.5", "pos=0,keep=1,slots=65536,k=3", "-", "slots=16,k=1.5", "pos=1,keep=0.99,slots=64,k=1"]
TOL, LIVES, T = 1e-5, 2, 3000
root = os.path.abspath(os.path.join(H, "../../.."))
exe = os.path.join(tempfile.mkdtemp(), "fmem_drv")
HDR = os.environ.get("FMEM_HDR_DIR") or os.path.join(root, "native/src"); B3 = int(os.environ.get("FMEM_B3", "0"))   # B3 run: the current core's header + b3=1
print("header", os.path.join(HDR, "brain4_fmem.h"), "b3", B3, flush=True)
subprocess.check_call(["gcc", "-O2", "-I", HDR, "-I", os.path.join(root, "native/src"), "-o", exe, os.path.join(H, "fmem_drv.c"), "-lm"])
ok_all = True
for st in SETS:
    s = fmem.default_set(); s["skip"] = (1 << 6) | (1 << 7)
    if st != "-": fmem.parse(s, st)
    if B3: s["b3"] = 1
    fm = fmem.FMem(24, 3, s); rng = np.random.default_rng(12345); rec = bytearray(); apy = []; us = []; cnt = []
    for fi, fam in enumerate(FAMS):
        for life in range(LIVES):
            env = GymLife(fam=fam, life=T); env.reset(seed=900000 + 10 * fi + life); fm.reset(); rew = 0.0; u = rng.uniform(-1, 1, 3).astype(np.float32)
            for t in range(T):
                if rng.random() < 0.15: u = rng.uniform(-1, 1, 3).astype(np.float32)      # sticky acts: runs into walls happen
                if rng.random() < 0.05: u = (np.sign(rng.uniform(-1, 1, 3)) * rng.uniform(0, 0.25, 3)).astype(np.float32)   # small acts too
                x = env._o(); a = fm.map(x, rew, u)
                rec += struct.pack("<i", int(t == 0)) + x.astype("<f4").tobytes() + struct.pack("<f", rew) + u.astype("<f4").tobytes(); apy.append(a.copy()); us.append(u.copy())
                _, rew, *_ = env.step(a)
            cnt.append((fm.nStill, fm.nPaid, fm.nFail, fm.nBias, fm.nEvict))
    fi_ = exe + ".in"; fo = exe + ".out"; open(fi_, "wb").write(bytes(rec))
    p = subprocess.run([exe, st, fi_, fo], capture_output=True, text=True, check=True)
    ac = np.fromfile(fo, "<f4").reshape(-1, 3); apy = np.array(apy, np.float32)
    cc = [tuple(int(w) for w in l.split()[3::2]) for l in p.stdout.split("\n") if l.startswith("LIFE")]
    d = float(np.abs(ac - apy).max()); nd = int((np.abs(ac - apy) > TOL).any(1).sum()); same_cnt = cc == cnt
    tot = np.array(cnt).sum(0); ok = d <= TOL and same_cnt and len(ac) == len(apy); ok_all &= ok
    print(f"{'OK  ' if ok else 'FAIL'} settings {st:34s} records {len(apy)} max|a_c - a_py| {d:.2e} over-tol {nd} counters-equal {same_cnt} "
          f"(still {tot[0]} paid {tot[1]} failed {tot[2]} biased {tot[3]} evicted {tot[4]}; acts leaned {int((apy != np.array(us)).any(1).sum())})")
print("VERDICT", "PASS" if ok_all else "FAIL", "fmem.py matches brain4_fmem.h to", TOL)
sys.exit(0 if ok_all else 1)
