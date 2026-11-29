"""Rule paper-e9c (native/findings/paper_e9c.md), read mechanically. stdlib only (no scipy on lab-server).
usage: python3 paper_e9c_verdict.py [results dir]     (default native/results/xland next to this repo)
B2 score  : eval_held_frozen.json "returns_mean" of each run's dir (512 held-out rulesets, 10 episodes summed, slow weights frozen).
RL2 score : first line of rl2_eval.jsonl with "transitions" >= 40,000,000 (the 67.1M point), key "eval/returns_mean".
Seed 1 of each side = the existing xland-2 runs (dirs xland2-B2, xland2-rl2ep); new runs: paper-e9c-B2-s2..s5, paper-e9c-rl2-s1..s4."""
import json, math, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "xland")
B2_DIRS = ["xland2-B2"] + ["paper-e9c-B2-s%d" % s for s in (2, 3, 4, 5)]
RL_DIRS = ["xland2-rl2ep"] + ["paper-e9c-rl2-s%d" % s for s in (1, 2, 3, 4)]
def betai(a, b, x):  # regularized incomplete beta, continued fraction (Numerical Recipes)
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    def cf(a, b, x):
        tiny = 1e-300; qab, qap, qam = a + b, a + 1, a - 1
        c = 1.0; d = 1 - qab * x / qap; d = tiny if abs(d) < tiny else d; d = 1 / d; h = d
        for m in range(1, 400):
            m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = tiny if abs(d) < tiny else d; c = 1 + aa / c; c = tiny if abs(c) < tiny else c; d = 1 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = tiny if abs(d) < tiny else d; c = 1 + aa / c; c = tiny if abs(c) < tiny else c; d = 1 / d; de = d * c; h *= de
            if abs(de - 1) < 1e-14: break
        return h
    if x < (a + 1) / (a + b + 2): return math.exp(lb) * cf(a, b, x) / a
    return 1 - math.exp(lb) * cf(b, a, 1 - x) / b
def tcdf(t, df):
    p = 0.5 * betai(df / 2, 0.5, df / (df + t * t)); return 1 - p if t > 0 else p
def tq(p, df):  # quantile by bisection
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if tcdf(mid, df) < p: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def b2(d):
    f = os.path.join(R, d, "eval_held_frozen.json")
    return json.load(open(f))["returns_mean"] if os.path.exists(f) else None
def rl(d):
    f = os.path.join(R, d, "rl2_eval.jsonl")
    if not os.path.exists(f): return None
    for l in open(f):
        q = json.loads(l)
        if q["transitions"] >= 40_000_000: return q["eval/returns_mean"]
    return None
def stats(name, xs):
    n = len(xs); m = sum(xs) / n; v = sum((x - m) ** 2 for x in xs) / (n - 1); sd = math.sqrt(v); h = tq(0.975, n - 1) * sd / math.sqrt(n)
    print("%s n=%d values %s mean %.4f sd %.4f 95%% t(%d) CI [%.4f, %.4f]" % (name, n, " ".join("%.4f" % x for x in xs), m, sd, n - 1, m - h, m + h))
    return m, v, n
a = [b2(d) for d in B2_DIRS]; b = [rl(d) for d in RL_DIRS]
missing = [d for d, x in zip(B2_DIRS + RL_DIRS, a + b) if x is None]
if missing:
    print("missing: %s" % " ".join(missing))
    print("VERDICT INCONCLUSIVE paper-e9c waiting (%d of 10 runs missing)" % len(missing)); sys.exit(0)
ma, va, na = stats("B2 ", a); mb, vb, nb = stats("RL2", b)
d = ma - mb; sa, sb = va / na, vb / nb; se = math.sqrt(sa + sb)
df = (sa + sb) ** 2 / (sa ** 2 / (na - 1) + sb ** 2 / (nb - 1)); h = tq(0.975, df) * se
lo, hi = d - h, d + h
print("difference B2 - RL2 = %+.4f  Welch se %.4f df %.2f  95%% CI [%+.4f, %+.4f]" % (d, se, df, lo, hi))
v = "PASS" if lo > 0 else "FAIL" if hi < 0 else "INCONCLUSIVE"
print("VERDICT %s paper-e9c B2 %.4f vs RL2 %.4f (5 seeds a side; diff %+.4f, Welch 95%% CI [%+.4f, %+.4f])" % (v, ma, mb, d, lo, hi))
