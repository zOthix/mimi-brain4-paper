#!/usr/bin/env python3
"""Meta5 section 21: self-imitation in life (the default since 2026-11-17) on the benchmark's lives, three raisings of v4_meta3's recipe.
usage: holdsil-verdict.py DIR_SIL [DIR_NOSIL] [interim]   (DIR_NOSIL: section 20's files, for the families; the held-out numbers are written below)
Rule (written before the launch): SIL holds on the benchmark if the mean over the three raisings (m3, m3s2, m3s3) of the held-out 10
(each the mean of blocks 700000, 710000, 720000) is above section 20's (dbe 0.432, d 0.416) in BOTH ways, and at least 2 of the 3
raisings are up in each way. FAIL: the mean gain is 0 or less in the headline way (dbe), or fewer than 2 of 3 up in it.
INCONCLUSIVE: the headline way passes and the way d does not. born0 (seed0 410000) is given, not in the rule."""
import sys, re, os, math
args = [a for a in sys.argv[1:] if a != "interim"]; interim = "interim" in sys.argv[1:]
R = args[0]; R0 = args[1] if len(args) > 1 else None; TB = ["700000", "710000", "720000"]; RULE = ["m3", "m3s2", "m3s3"]; ALL = RULE + ["born0"]
REF = {"dbe": {"m3": [0.4385, 0.4204, 0.4584], "m3s2": [0.3823, 0.4056, 0.4067], "m3s3": [0.4694, 0.4519, 0.4569], "born0": [0.4145, 0.4126, 0.4125]},
       "d": {"m3": [0.4138, 0.4314, 0.4073], "m3s2": [0.3949, 0.4035, 0.3871], "m3s3": [0.4297, 0.4391, 0.4403], "born0": [0.4195, 0.4044, 0.3966]}}  # section 20 (no SIL)
def mean(x): return sum(x) / len(x)
def sd(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")
def read(d, m, w):
    xs, fam = [], {}
    for b in TB:
        f = f"{d}/{m}_{w}_{b}.txt"
        if not d or not os.path.exists(f): return None, None
        t = open(f).read(); g = re.search(r"GYMSCORE train \S+ heldout (\S+)", t)
        if not g: return None, None
        xs.append(float(g.group(1)))
        for l in t.splitlines():
            p = l.split()
            if p and p[0] == "GYM": fam.setdefault(p[1], []).append(float(p[10]))
    return xs, {k: mean(v) for k, v in fam.items()}
got, gain, miss = {}, {}, []
for w in ("dbe", "d"):
    for m in ALL:
        xs, fam = read(R, m, w)
        if xs is None: miss.append((m, w)); continue
        got[m, w] = xs; ref = REF[w][m]; dl = [a - b for a, b in zip(xs, ref)]; gain[m, w] = mean(dl)
        _, f0 = read(R0, m, w)
        fams = " ".join(f"{k} {f0[k]:.2f}>{v:.2f}" if f0 and k in f0 else f"{k} {v:.2f}" for k, v in fam.items())
        print(f"TABLE {m} {w}: SIL {mean(xs):.4f} (blocks {' '.join('%.4f' % x for x in xs)}) vs no SIL {mean(ref):.4f}: {mean(dl):+.4f} (paired se over blocks {sd(dl) / math.sqrt(3):.4f}; up in {sum(x > 0 for x in dl)} of 3 blocks) | families no SIL>SIL: {fams}")
for w in ("dbe", "d"):
    if all((m, w) in got for m in RULE):
        a = [mean(got[m, w]) for m in RULE]; b = [mean(REF[w][m]) for m in RULE]
        print(f"MEAN {w} three raisings: SIL {mean(a):.3f} (sd between raisings {sd(a):.3f}) vs no SIL {mean(b):.3f} (sd {sd(b):.3f}): {mean(a) - mean(b):+.4f}; raisings up {sum(gain[m, w] > 0 for m in RULE)} of 3; gains {' '.join('%s %+.4f' % (m, gain[m, w]) for m in RULE)}"
              + (f"; four raisings (with born0) SIL {mean(a + [mean(got['born0', w])]):.3f} vs {mean(b + [mean(REF[w]['born0'])]):.3f}" if ("born0", w) in got else ""))
need = [(m, w) for m in RULE for w in ("dbe", "d") if (m, w) not in got]
if need: print(("INTERIM" if interim else "VERDICT INCONCLUSIVE") + f" sil-bench lives missing: {need}"); sys.exit(0)
ok = {w: mean([gain[m, w] for m in RULE]) > 0 and sum(gain[m, w] > 0 for m in RULE) >= 2 for w in ("dbe", "d")}
v = "PASS" if ok["dbe"] and ok["d"] else "FAIL" if not ok["dbe"] else "INCONCLUSIVE"
num = " ".join(f"{w} {mean([mean(got[m, w]) for m in RULE]):.3f} vs {mean([mean(REF[w][m]) for m in RULE]):.3f} ({mean([gain[m, w] for m in RULE]):+.4f}, {sum(gain[m, w] > 0 for m in RULE)}/3 up)" for w in ("dbe", "d"))
print(("INTERIM " if interim else "VERDICT ") + f"{v} sil-bench {num}")
