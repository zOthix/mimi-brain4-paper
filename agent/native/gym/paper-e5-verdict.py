#!/usr/bin/env python3
"""Paper E5 pathway ablation verdict (rule paper-e5, native/findings/paper_e5.md). Written 2026-11-27 BEFORE any E5 life; not to be changed after.
usage: paper-e5-verdict.py [interim]          stdlib only.
Lives: native/results/paper/e5/<mind>_<arm>_<block>.txt for arms a0 a1 a2 a3 a5 a6; arm a4 = E1's native/results/paper/e1/nofm/<mind>_d_<block>.txt.
Minds: E1's ten raisings m3 born0 m3s2 m3s3 r1..r6 (all kept). Blocks: 8710000 8720000 8730000. Families: E1's held-out ten.
Score of (mind, arm) = mean over the 3 blocks of the file's "GYMSCORE ... heldout X" (= the mean over the ten families' efficiency, field 10
of each "GYM <family>" line, zero-based; checked here to 1e-3). Per family: mean over blocks of that family's efficiency.
PRIMARY (H3b, the only confirmatory test): paired differences d_i = score(a3, i) - score(a0, i) over the ten raisings; mean, sd, 95% t_9 CI.
  PASS  : CI lower end > 0 AND mean d > h, where h = half-width of a3's own between-raising 95% t_9 interval (t_9 * sd(a3) / sqrt(10)).
  WEAK  : CI lower end > 0 but mean d <= h (a3 better, by less than the between-run interval).
  FAIL  : CI lower end <= 0.
  INCONCLUSIVE: lives missing.
SECONDARY (exploratory, reported whatever the primary): each arm minus a3, paired over raisings, mean and 95% t_9 CI and two-sided paired-t p,
Holm-adjusted over the five contrasts (a0 a1 a2 a4 a5 a6 minus a3 are six; a0-a3 is the primary, so Holm runs over a1 a2 a4 a5 a6); and the
same paired differences per family (no adjustment, descriptive)."""
import sys, os, re, math
interim = "interim" in sys.argv[1:]
R = os.environ.get("E5R", "native/results/paper/e5"); E1 = "native/results/paper/e1/nofm"
MINDS = ["m3", "born0", "m3s2", "m3s3", "r1", "r2", "r3", "r4", "r5", "r6"]; BLOCKS = ["8710000", "8720000", "8730000"]
FAMS = ["harlow", "maze", "probreversal", "distract", "tool", "detour", "watermaze", "observe", "bandit4", "context"]
ARMS = ["a0", "a1", "a2", "a3", "a4", "a5", "a6"]
NAME = {"a0": "recurrent state only (lr=0)", "a1": "fast maps only", "a2": "input unfreezing only", "a3": "fast maps + unfreezing (reference)",
        "a4": "a3 + self-imitation (E1 d lives)", "a5": "a3, head switching off", "a6": "a3, all slow weights learning"}
def betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    def cf(a, b, x):
        tiny = 1e-300; qab, qap, qam = a + b, a + 1, a - 1; c = 1.0; d = 1 - qab * x / qap; d = tiny if abs(d) < tiny else d; d = 1 / d; h = d
        for m in range(1, 400):
            m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = tiny if abs(d) < tiny else d; c = 1 + aa / c; c = tiny if abs(c) < tiny else c; d = 1 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = tiny if abs(d) < tiny else d; c = 1 + aa / c; c = tiny if abs(c) < tiny else c; d = 1 / d; de = d * c; h *= de
            if abs(de - 1) < 1e-14: break
        return h
    if x < (a + 1) / (a + b + 2): return math.exp(lb) * cf(a, b, x) / a
    return 1 - math.exp(lb) * cf(b, a, 1 - x) / b
def tcdf(t, df): p = 0.5 * betai(df / 2, 0.5, df / (df + t * t)); return 1 - p if t > 0 else p
def tq(p, df):
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if tcdf(mid, df) < p: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def mean(x): return sum(x) / len(x)
def sd(x): m = mean(x); return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))
def ci(x):
    n = len(x); m = mean(x); s = sd(x); h = tq(0.975, n - 1) * s / math.sqrt(n)
    t = m / (s / math.sqrt(n)) if s > 0 else (math.inf if m > 0 else -math.inf if m < 0 else 0.0)
    p = 2 * (1 - tcdf(abs(t), n - 1)) if math.isfinite(t) else 0.0
    return m, s, m - h, m + h, h, p
def path(m, a, b): return os.path.join(E1, "%s_d_%s.txt" % (m, b)) if a == "a4" else os.path.join(R, "%s_%s_%s.txt" % (m, a, b))
def read(f):
    if not os.path.exists(f): return None
    t = open(f).read(); g = re.search(r"GYMSCORE train \S+ heldout (\S+)", t)
    if not g: return None
    fam = {}
    for l in t.split("\n"):
        w = l.split()
        if len(w) > 10 and w[0] == "GYM" and w[1] in FAMS: fam[w[1]] = float(w[10])
    if len(fam) != len(FAMS): return None
    s = float(g.group(1))
    if abs(s - mean(list(fam.values()))) > 1e-3: sys.exit("GYMSCORE %s != family mean %s in %s" % (s, mean(list(fam.values())), f))
    return s, fam
score, famsc, missing = {}, {}, []
for a in ARMS:
    for m in MINDS:
        v = [read(path(m, a, b)) for b in BLOCKS]
        if any(x is None for x in v): missing += [path(m, a, b) for b, x in zip(BLOCKS, v) if x is None]; continue
        score[a, m] = mean([x[0] for x in v]); famsc[a, m] = {f: mean([x[1][f] for x in v]) for f in FAMS}
if missing:
    have = sorted({(a, m) for (a, m) in score})
    print("INTERIM paper-e5: %d of %d (arm, raising) cells complete; %d life files missing (first: %s)" % (len(have), len(ARMS) * len(MINDS), len(missing), missing[0]))
    print("VERDICT INCONCLUSIVE paper-e5 waiting (%d life files missing)" % len(missing)); sys.exit(0)
print("arm  mean   sd     95% t9 CI          (pooled over 3 fresh blocks x 10 held-out families; 10 raisings; nofm, way D)")
for a in ARMS:
    m, s, lo, hi, h, _ = ci([score[a, x] for x in MINDS])
    print("%s  %.4f %.4f [%.4f, %.4f]  %s   per raising %s" % (a, m, s, lo, hi, NAME[a], " ".join("%.4f" % score[a, x] for x in MINDS)))
d = [score["a3", x] - score["a0", x] for x in MINDS]; m, s, lo, hi, _, p = ci(d)
h3 = ci([score["a3", x] for x in MINDS])[4]
v = "PASS" if lo > 0 and m > h3 else "WEAK" if lo > 0 else "FAIL"
print("PRIMARY a3 - a0: mean %+.4f sd %.4f 95%% t9 CI [%+.4f, %+.4f] p %.2g; a3 between-raising half-width h %.4f" % (m, s, lo, hi, p, h3))
print("SECONDARY (exploratory) arm - a3, paired over raisings; Holm over a1 a2 a4 a5 a6:")
rows = []
for a in ["a1", "a2", "a4", "a5", "a6"]:
    rows.append((a,) + ci([score[a, x] - score["a3", x] for x in MINDS]))
order = sorted(rows, key=lambda r: r[6]); k = len(order); adj = {}; run = 0.0
for i, r in enumerate(order): run = max(run, min(1.0, (k - i) * r[6])); adj[r[0]] = run
m0 = ci([score["a0", x] - score["a3", x] for x in MINDS]); print("  a0 - a3 %+.4f [%+.4f, %+.4f] (the primary, sign flipped)" % (m0[0], m0[2], m0[3]))
for r in rows: print("  %s - a3 %+.4f [%+.4f, %+.4f] p %.2g Holm %.2g   %s" % (r[0], r[1], r[3], r[4], r[6], adj[r[0]], NAME[r[0]]))
print("PER FAMILY (descriptive) arm - a3 mean [95% t9 CI]:")
for f in FAMS:
    cells = []
    for a in ["a0", "a1", "a2", "a4", "a5", "a6"]:
        q = ci([famsc[a, x][f] - famsc["a3", x][f] for x in MINDS]); cells.append("%s %+.3f [%+.3f,%+.3f]" % (a, q[0], q[2], q[3]))
    print("  %-12s a3 %.3f | %s" % (f, mean([famsc["a3", x][f] for x in MINDS]), " | ".join(cells)))
print("VERDICT %s paper-e5 H3b a3 %.4f vs a0 %.4f (paired diff %+.4f, 95%% t9 CI [%+.4f, %+.4f], margin h %.4f; 10 raisings)" % (
    v, mean([score["a3", x] for x in MINDS]), mean([score["a0", x] for x in MINDS]), m, lo, hi, h3))
