#!/usr/bin/env python3
"""Paper E1-CURRENT verdict (rule paper-e1cur = rule paper-e1 unchanged, on the current core: allround BATCH 4 4716503e, CPU raisings). Written BEFORE any E1-CURRENT run.
Minds c1..c10 = the same ten raising seeds as E1 (c1 400000 ~ m3, c2 410000 ~ born0, c3 460000 ~ m3s2, c4 480000 ~ m3s3, c5..c10 = 8100000 8200000 8300000 8400000 8500000 8800000 ~ E1's r1..r6), CPU-raised on Debian, every one kept.
Original text of the E1 verdict follows. (rule paper-e1, written in ~/brain-grants/paper/review-2026-11-25/p0-runplan.md BEFORE any E1 run; not to be changed after).
usage: paper-e1-verdict.py [interim]
Minds: the ten raisings of v4_meta3's recipe: the four on record (m3 400000, born0 410000, m3s2 460000, m3s3 480000; none was chosen)
and six new on fresh seeds (r1..r6 = 8100000 8200000 8300000 8400000 8500000 8800000), every one kept whatever it scores.
Headline way: dbe with the failure memory (fm) = Table 2's "+ failure memory". Primary blocks: FRESH 8710000 8720000 8730000.
PASS: the 95% t interval (t_9) of the ten raisings' mean (each raising = its mean over the three fresh blocks) has its lower end above the
best tuned baseline at 77M steps (BASE below; replaced by E4's finals on the same fresh blocks when they exist, the rule unchanged), AND
every raising is above it. FAIL: the lower end is at or below it. INCONCLUSIVE: lower end above, but a raising at or below it; or lives missing.
Reported whatever the verdict: mean, s.d., 95% CI; IQM over (raising x family) with a stratified bootstrap 95% CI (10,000 resamples of
raisings within each family, seed 1); per family; the same without the store (nofm: the matched no-memory comparison of E3); the benchmark
blocks (700000-720000) for all ten; probability of improvement over each baseline's seeds (P(raising > seed), ties 1/2)."""
import sys, os, re, json, glob, math, random
interim = "interim" in sys.argv[1:]
R = "native/results/paper/e1cur"; FRESH = ["8710000", "8720000", "8730000"]; BENCH = ["700000", "710000", "720000"]
MINDS = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10"]
BASE = {"PPO c22": 0.076, "RecurrentPPO c14": 0.089, "RL2 no act input c16": 0.094}  # 77M, block 700000, 10 seeds each (bench_fair.md)
BASE_SEEDS = {"RecurrentPPO c14": "rppo_c14", "RL2 no act input c16": "rl2na_c16", "PPO c22": "ppo_c22"}
T9 = 2.262
def mean(x): return sum(x) / len(x)
def sd(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")
def read(fw, m, w, blocks):
    xs, fam = [], {}
    for b in blocks:
        f = f"{R}/{fw}/{m}_{w}_{b}.txt"
        if not os.path.exists(f): return None, None
        t = open(f).read(); g = re.search(r"GYMSCORE train \S+ heldout (\S+)", t)
        if not g: return None, None
        xs.append(float(g.group(1)))
        for l in t.splitlines():
            p = l.split()
            if p and p[0] == "GYM": fam.setdefault(p[1], []).append(float(p[10]))
    return xs, {k: mean(v) for k, v in fam.items()}
def iqm(v):
    v = sorted(v); n = len(v); lo, hi = int(math.floor(n * 0.25)), int(math.ceil(n * 0.75)); return mean(v[lo:hi])
def boot_iqm(famtab, minds, n=10000):
    rnd = random.Random(1); fams = sorted(famtab[minds[0]]); out = []
    for _ in range(n):
        pick = [rnd.choice(minds) for _ in minds]
        out.append(iqm([famtab[m][f] for f in fams for m in pick]))
    out.sort(); return out[int(0.025 * n)], out[int(0.975 * n)]
def seeds(name):
    xs = []
    for d in ("ho/final", "ho_dup/final"):
        for f in sorted(glob.glob(f"native/results/bench_fair/{d}/{name}_s1*.json")):
            j = json.load(open(f)); c = j.get("ckpts", {}).get("77000000")
            if c and not j.get("nan_guard_crash"): xs.append(c["score"])
    return xs
res = {}
for fw in ("fm", "nofm"):
    for blocks, tag in ((FRESH, "fresh"), (BENCH, "bench")):
        got, fams = {}, {}
        for m in MINDS:
            xs, fm = read(fw, m, "dbe", blocks)
            if xs is not None: got[m] = mean(xs); fams[m] = fm
        res[fw, tag] = (got, fams)
        if got:
            v = list(got.values()); n = len(v); ci = T9 if n == 10 else float("nan")
            line = f"TABLE {fw} dbe {tag} blocks: n={n} mean {mean(v):.4f} sd {sd(v):.4f}" + (f" 95% CI {mean(v) - T9 * sd(v) / math.sqrt(n):.4f}-{mean(v) + T9 * sd(v) / math.sqrt(n):.4f}" if n == 10 else "")
            line += " | " + " ".join(f"{m} {x:.4f}" for m, x in got.items())
            if n >= 3:
                pooled = [fams[m][f] for m in got for f in fams[m]]; lo, hi = boot_iqm(fams, list(got))
                line += f" | IQM {iqm(pooled):.4f} (stratified bootstrap 95% {lo:.4f}-{hi:.4f})"
            print(line)
            if n >= 2:
                fl = sorted(next(iter(fams.values())))
                print(f"FAMILIES {fw} {tag}: " + " ".join(f"{f} {mean([fams[m][f] for m in got]):.3f}" for f in fl))
got, _ = res["fm", "fresh"]
if got: print(f"COMPARE (report only, not part of the rule) E1 original core e002b2bc GPU-raised: fm/dbe fresh 0.4977 (sd 0.0245), nofm 0.4386; this run: fm {mean(list(got.values())):.4f}" + (f", nofm {mean(list(res['nofm', 'fresh'][0].values())):.4f}" if res["nofm", "fresh"][0] else ""))
for b, name in BASE_SEEDS.items():
    s = seeds(name)
    if got and s:
        pi = mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in got.values() for y in s])
        print(f"PROB-IMPROVEMENT fm/dbe fresh vs {b} ({len(s)} seeds at 77M, block 700000): {pi:.3f}")
    elif got: print(f"PROB-IMPROVEMENT vs {b}: seed files not in this tree (mean {BASE[b]} only)")
if len(got) < 10:
    print(("INTERIM" if interim else "VERDICT INCONCLUSIVE") + f" paper-e1 raisings lived on fresh blocks: {len(got)} of 10 ({' '.join(m for m in MINDS if m not in got)} missing)"); sys.exit(0)
v = list(got.values()); best = max(BASE.values()); bname = max(BASE, key=BASE.get); lo = mean(v) - T9 * sd(v) / math.sqrt(10)
allabove = all(x > best for x in v)
verdict = "PASS" if lo > best and allabove else "FAIL" if lo <= best else "INCONCLUSIVE"
print(("INTERIM " if interim else "VERDICT ") + f"{verdict} paper-e1 ten raisings fm/dbe fresh {mean(v):.3f} (sd {sd(v):.3f}, 95% CI {lo:.3f}-{mean(v) + T9 * sd(v) / math.sqrt(10):.3f}) vs best tuned baseline {bname} {best:.3f}; lowest raising {min(v):.3f}; {mean(v) / best:.1f}x")
