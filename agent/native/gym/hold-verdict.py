#!/usr/bin/env python3
"""Meta5 section 20: v4_meta3's recipe on other raisings, the benchmark's lives. usage: hold-verdict.py DIR [interim]
Rule (written before the launch): each NEW raising (m3s2, m3s3) has its held-out 10 (mean of the 3 blocks) no more than 0.03 below v4_meta3's
own in the same way of living (D then EVO + thaw 0.4391; D + thaw 0.4175: the bench-fair files) and at 0.25 or more (tuned PPO at 77M: 0.076).
PASS: all four. FAIL: a new raising is more than 0.03 below in the headline way (dbe) or under 0.25. INCONCLUSIVE: only in the way d, or lives missing."""
import sys, re, glob, math, os
R = sys.argv[1]; interim = len(sys.argv) > 2
REF = {"dbe": [0.4385, 0.4204, 0.4584], "d": [0.4138, 0.4314, 0.4073]}; TB = ["700000", "710000", "720000"]; PPO = 0.076; TOL = 0.03; FLOOR = 0.25
def mean(x): return sum(x) / len(x)
def sd(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")
def read(m, w):
    xs, fam = [], {}
    for b in TB:
        f = f"{R}/{m}_{w}_{b}.txt"
        if not os.path.exists(f): return None, None
        t = open(f).read(); g = re.search(r"GYMSCORE train \S+ heldout (\S+)", t)
        if not g: return None, None
        xs.append(float(g.group(1)))
        for l in t.splitlines():
            p = l.split()
            if p and p[0] == "GYM": fam.setdefault(p[1], []).append(float(p[10]))
    return xs, {k: mean(v) for k, v in fam.items()}
names = sorted({re.match(r"(.+)_(d|dbe)_\d+\.txt$", os.path.basename(f)).group(1) for f in glob.glob(f"{R}/*_7?0000.txt")})
got = {}
for m in names:
    for w in ("dbe", "d"):
        xs, fam = read(m, w)
        if xs is None: continue
        got[m, w] = (xs, fam)
        print(f"TABLE {m} {w}: {mean(xs):.4f} (blocks {' '.join('%.4f' % x for x in xs)}; se over blocks {sd(xs) / math.sqrt(3):.4f}) vs v4_meta3 {mean(REF[w]):.4f}: {mean(xs) - mean(REF[w]):+.4f} | " + " ".join(f"{k} {v:.2f}" for k, v in fam.items()))
for w in ("dbe", "d"):
    if ("m3", w) in got:
        same = all(abs(a - b) < 5e-5 for a, b in zip(got["m3", w][0], REF[w]))
        print(f"CONTROL m3 {w}: {'the same as the benchmark files to the 4th digit' if same else 'NOT the benchmark numbers ' + str(REF[w]) + ': compare the raisings to this control, on this machine'}")
new = ["m3s2", "m3s3"]; miss = [(m, w) for m in new for w in ("dbe", "d") if (m, w) not in got]
for w in ("dbe", "d"):
    for label, ms in (("three raisings (v4_meta3, m3s2, m3s3)", new), ("four raisings (with born0, seed0 410000)", new + ["born0"])):
        if any((m, w) not in got for m in ms): continue
        xs = [mean(REF[w])] + [mean(got[m, w][0]) for m in ms]
        print(f"MEAN {w} {label}: {mean(xs):.3f}, sd between raisings {sd(xs):.3f}, se {sd(xs) / math.sqrt(len(xs)):.3f}, range {min(xs):.3f}-{max(xs):.3f}; tuned PPO at 77M {PPO}: {mean(xs) / PPO:.1f} times")
if miss: print(("INTERIM" if interim else "VERDICT INCONCLUSIVE") + f" recipe-holds lives missing: {miss}"); sys.exit(0)
d = {(m, w): mean(got[m, w][0]) - mean(REF[w]) for m in new for w in ("dbe", "d")}; lo = min(mean(got[m, w][0]) for m in new for w in ("dbe", "d"))
num = " ".join(f"{m}/{w} {mean(got[m, w][0]):.3f} ({d[m, w]:+.3f})" for m in new for w in ("dbe", "d"))
v = "PASS" if all(x >= -TOL for x in d.values()) and lo >= FLOOR else "FAIL" if lo < FLOOR or any(d[m, "dbe"] < -TOL for m in new) else "INCONCLUSIVE"
up = [k for k, x in d.items() if x > TOL]
print(("INTERIM " if interim else "VERDICT ") + f"{v} recipe-holds {num} | v4_meta3 dbe {mean(REF['dbe']):.3f} d {mean(REF['d']):.3f}; lowest {lo:.3f} (floor {FLOOR}, tuned PPO {PPO})" + (f"; more than {TOL} ABOVE v4_meta3: {up}" if up else ""))
