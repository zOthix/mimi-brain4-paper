#!/usr/bin/env python3
# Rule fmem2 (native/findings/brain_v4_failmem.md s.FM2, written before any life). usage: fmem2-verdict.py [smoke|interim]
# Per mind m (E1-CURRENT's c1..c6) and arm: B = mean over the fresh blocks of the blind 8's mean efficiency (GYM field 10); H = mean over the blocks of GYMSCORE heldout (held-out ten).
# Arms on the held-out ten: fm and nofm are E1-CURRENT's own files (rule 14: reused, same bits checked by fmem2.sh bits), 'all' is new.
# Candidate arm P = saad (sa+ad; amended s.17.2 before the full read: pc costs the held-out ten on c1, read as its own arm).
# PASS: blind  mean(B_P - B_fm) > 2 se (paired over minds)  AND  held-out  mean(H_all - H_fm) > -2 se  AND  maze and detour each  mean(eff_all - eff_fm) > -2 se.
# FAIL: mean(B_all - B_fm) <= 0, or any held-out check below -2 se.  Else INCONCLUSIVE.  Reported: nofm, the single switches on the blind 8, per family.
import sys, os, math, glob
R = "native/results/fmem2"; FRESH = ["8710000", "8720000", "8730000"]
HO = "harlow maze probreversal distract tool detour watermaze observe bandit4 context".split()
BL = "bandit3 cuemap5 relevantfeature delaymatch hiddengoal cuecorner sequence4 linearrule".split()
mode = sys.argv[1] if len(sys.argv) > 1 else "final"
MINDS = ["c1"] if mode == "smoke" else ["c%d" % i for i in range(1, 7)]
BLOCKS = ["8710000"] if mode == "smoke" else FRESH
def read(fn, fams):
    if not os.path.exists(fn): return None
    g = {}; h = None
    for l in open(fn):
        p = l.split()
        if len(p) > 10 and p[0] == "GYM" and p[1] in fams: g[p[1]] = float(p[10])
        if p and p[0] == "GYMSCORE": h = float(p[p.index("heldout") + 1])
    return (g, h) if len(g) == len(fams) else None
def folder(suite, arm): return "%s/e1cur/%s" % (R, arm) if suite == "ho" and arm in ("fm", "nofm") else "%s/%s/%s" % (R, suite, arm)
def mind(suite, arm, m):  # per family mean over blocks, and the suite score
    fams = HO if suite == "ho" else BL; rs = [read("%s/%s_dbe_%s.txt" % (folder(suite, arm), m, b), fams) for b in BLOCKS]
    if any(r is None for r in rs): return None
    fam = {f: sum(r[0][f] for r in rs) / len(rs) for f in fams}
    score = sum(r[1] for r in rs) / len(rs) if suite == "ho" else sum(fam.values()) / len(fams)
    return fam, score
def ms(xs):
    n = len(xs); m = sum(xs) / n; se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan"); return m, se
def table(suite, arms):
    fams = HO if suite == "ho" else BL; out = {}
    print("== %s (way dbe, minds %s, blocks %s)" % (suite, " ".join(MINDS), " ".join(BLOCKS)))
    print("%-8s %s  score" % ("arm", " ".join("%8s" % f[:8] for f in fams)))
    for a in arms:
        got = [mind(suite, a, m) for m in MINDS]
        if any(g is None for g in got): print("%-8s (missing: %s)" % (a, " ".join(m for m, g in zip(MINDS, got) if g is None))); continue
        out[a] = got; print("%-8s %s  %.4f" % (a, " ".join("%8.3f" % (sum(g[0][f] for g in got) / len(got)) for f in fams), sum(g[1] for g in got) / len(got)))
    return out
bl = table("blind", ["nofm", "fm", "sa", "pc", "ad", "saad", "all"]); ho = table("ho", ["nofm", "fm", "sa", "pc", "ad", "saad", "all"])
def diff(t, a, b, key=None):
    if a not in t or b not in t: return None
    xs = [(x[0][key] - y[0][key]) if key else (x[1] - y[1]) for x, y in zip(t[a], t[b])]; return ms(xs)
for a in ["sa", "pc", "ad", "saad", "all"]:
    d = diff(bl, a, "fm"); d2 = diff(bl, a, "nofm")
    if d: print("BLIND %s - fm %+.4f (se %.4f)   %s - nofm %+.4f (se %.4f)" % (a, d[0], d[1], a, d2[0], d2[1]))
for a in ["saad", "pc", "all", "sa", "ad"]:
    for k in [None, "maze", "detour", "distract", "context"]:
        d = diff(ho, a, "fm", k)
        if d: print("HO %s - fm %s %+.4f (se %.4f)" % (a, k or "score", d[0], d[1]))
P = "saad"  # the candidate (s.17.2 amendment, before any full-run life: pc is read as its own arm, a specialist)
if mode == "smoke": print("SMOKE (one mind, one block: no verdict)"); sys.exit(0)
dB = diff(bl, P, "fm"); dH = [diff(ho, P, "fm", k) for k in [None, "maze", "detour"]]
if dB is None or any(d is None for d in dH): print("VERDICT INCONCLUSIVE fmem2 lives missing"); sys.exit(0)
hoOK = all(d[0] > -2 * d[1] for d in dH); hoBad = any(d[0] <= -2 * d[1] for d in dH)
if dB[0] > 2 * dB[1] and hoOK: v = "PASS"
elif dB[0] <= 0 or hoBad: v = "FAIL"
else: v = "INCONCLUSIVE"
print("%s %s fmem2 blind %+.4f (se %.4f) held-out %+.4f (se %.4f) maze %+.4f (%.4f) detour %+.4f (%.4f)" % ("INTERIM" if mode == "interim" else "VERDICT", v, dB[0], dB[1], dH[0][0], dH[0][1], dH[1][0], dH[1][1], dH[2][0], dH[2][1]))
