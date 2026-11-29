#!/usr/bin/env python3
"""Paper E2 verdict (rule paper-e2, ~/brain-grants/paper/review-2026-11-25/p0-runplan.md "E2 blind task families": "as paper-e1 on the 8
families, pooled and per family"). Written 2026-11-27 BEFORE any E2 life of a mind or a baseline; not to be changed after.
usage: paper-e2-verdict.py [interim]
Families: the 8 sealed blind families (native/gym/blind/SEAL.txt, families.c sha256 9d5db5af...), written blind to the results by a separate
process: bandit3 cuemap5 relevantfeature delaymatch hiddengoal cuecorner sequence4 linearrule.
Minds: E1's ten raisings (m3 born0 m3s2 m3s3 r1..r6), every one kept. Headline way: dbe with the failure memory (fm), as paper-e1.
Blocks: E1's fresh blocks 8710000 8720000 8730000 (32 lives a family, 12,000 thoughts). Files: native/results/paper/e2/{fm,nofm}/<mind>_dbe_<block>.txt
(per-family lines "GYM <name> ..." with the efficiency in field 10; GYMSCORE heldout is -1 for these families, so it is not read).
Pooled score of a raising = mean over the 3 blocks of the mean over the 8 families. Per-family score = mean over the 3 blocks.
Baselines: E4's saved final models (10 seeds of each tuned algorithm), scored on the same 8 families and blocks with deterministic acts
(ho_run.py --score_model ... --fams <the 8> --blocks 8710000,8720000,8730000); files native/results/paper/e2/base/<alg>/score_*.json (one per seed;
the 'score' field = deterministic acts, as every baseline row of Table 2). A seed's pooled score = mean over blocks of its block 'score';
per family = mean over blocks of per_family. Best tuned baseline = the algorithm with the highest seed mean (pooled; and separately per family).
PASS (pooled, the headline): the 95% t interval (t_9) of the ten raisings' pooled mean has its lower end above the best tuned baseline's mean on
the same families and blocks, AND every raising is above it. FAIL: the lower end is at or below it. INCONCLUSIVE: lower end above, but a raising at
or below it; or lives or baselines missing.
Per family: the same test on each family separately (its best baseline that family), reported as each family's verdict and k of 8 PASS; the
pooled verdict is the rule's headline and the per-family ones do not change it.
Reported whatever the verdict: mean, s.d., 95% CI; IQM over (raising x family) with a stratified bootstrap 95% CI (10,000 resamples of raisings
within each family, seed 1); per family; nofm the same way; probability of improvement over each baseline's seeds (P(raising > seed), ties 1/2).
Caveat printed beside the per-family lines (INTEGRATION.md): a constant all-zero act scores 0.276 on bandit3 and 0.127 on cuemap5 (random about 0
on all 8), so on those two a learner collapsed onto a constant act can score above zero by the luck of the draw.
Prediction (written 2026-11-27 by paper lead #3, before any life): pooled PASS, with a lower mean than on the held-out ten; per family not
predicted (the families are unknown to us by design)."""
import sys, os, re, json, glob, math, random
interim = "interim" in sys.argv[1:]
R = "native/results/paper/e2"; FRESH = ["8710000", "8720000", "8730000"]
FAMS = ["bandit3", "cuemap5", "relevantfeature", "delaymatch", "hiddengoal", "cuecorner", "sequence4", "linearrule"]
CONST0 = {"bandit3": 0.2764, "cuemap5": 0.1267, "sequence4": 0.0139}   # all-zero act, INTEGRATION.md (others 0.000x)
MINDS = ["m3", "born0", "m3s2", "m3s3", "r1", "r2", "r3", "r4", "r5", "r6"]
T9 = 2.262
def mean(x): return sum(x) / len(x)
def sd(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")
def ci(v): h = T9 * sd(v) / math.sqrt(len(v)); return mean(v) - h, mean(v) + h
def read(fw, m):
    per = {f: [] for f in FAMS}
    for b in FRESH:
        fn = f"{R}/{fw}/{m}_dbe_{b}.txt"
        if not os.path.exists(fn): return None
        got = {}
        for l in open(fn).read().splitlines():
            p = l.split()
            if len(p) > 10 and p[0] == "GYM" and p[1] in per: got[p[1]] = float(p[10])
        if set(got) != set(FAMS): return None
        for f in FAMS: per[f].append(got[f])
    return {f: mean(v) for f, v in per.items()}
def iqm(v):
    v = sorted(v); n = len(v); lo, hi = int(math.floor(n * 0.25)), int(math.ceil(n * 0.75)); return mean(v[lo:hi])
def boot_iqm(famtab, minds, n=10000):
    rnd = random.Random(1); out = []
    for _ in range(n):
        pick = [rnd.choice(minds) for _ in minds]
        out.append(iqm([famtab[m][f] for f in FAMS for m in pick]))
    out.sort(); return out[int(0.025 * n)], out[int(0.975 * n)]
def baselines():
    out = {}
    for d in sorted(glob.glob(f"{R}/base/*/")):
        alg = os.path.basename(d.rstrip("/")); seeds = []
        for fn in sorted(glob.glob(f"{d}**/score_*.json", recursive=True)):
            j = json.load(open(fn)); bl = j.get("blocks", {})
            if sorted(bl) != sorted(FRESH) or sorted(j.get("fams", [])) != sorted(FAMS): print(f"SKIP baseline file (blocks or families differ): {fn}"); continue
            seeds.append(dict(pooled=mean([bl[b]["score"] for b in FRESH]),
                              fam={f: mean([bl[b]["per_family"][f] for b in FRESH]) for f in FAMS}, file=fn))
        if seeds: out[alg] = seeds
    return out
def verdict(v, best):
    lo, _ = ci(v); allabove = all(x > best for x in v)
    return "PASS" if lo > best and allabove else "FAIL" if lo <= best else "INCONCLUSIVE"
res = {}
for fw in ("fm", "nofm"):
    got = {m: r for m in MINDS for r in [read(fw, m)] if r is not None}; res[fw] = got
    if not got: print(f"TABLE {fw} dbe blind fresh: no lives yet"); continue
    pooled = {m: mean(list(r.values())) for m, r in got.items()}; v = list(pooled.values()); n = len(v)
    line = f"TABLE {fw} dbe blind fresh: n={n} mean {mean(v):.4f} sd {sd(v):.4f}" + (" 95%% CI %.4f-%.4f" % ci(v) if n == 10 else "")
    line += " | " + " ".join(f"{m} {x:.4f}" for m, x in pooled.items())
    if n >= 3:
        lo, hi = boot_iqm(got, list(got)); line += f" | IQM {iqm([got[m][f] for m in got for f in FAMS]):.4f} (stratified bootstrap 95% {lo:.4f}-{hi:.4f})"
    print(line)
    print(f"FAMILIES {fw}: " + " ".join(f"{f} {mean([got[m][f] for m in got]):.3f}" for f in FAMS))
B = baselines()
for alg, s in B.items():
    p = [x["pooled"] for x in s]
    print(f"BASELINE {alg}: {len(s)} seeds pooled mean {mean(p):.4f}" + (f" se {sd(p) / math.sqrt(len(p)):.4f}" if len(p) > 1 else "") +
          " | " + " ".join(f"{f} {mean([x['fam'][f] for x in s]):.3f}" for f in FAMS))
print("CAVEAT all-zero act scores (no learner): " + " ".join(f"{f} {c:.3f}" for f, c in CONST0.items()) + "; random about 0 on all 8")
got = res.get("fm", {})
pooled = {m: mean(list(r.values())) for m, r in got.items()}
for alg, s in B.items():
    if pooled:
        pi = mean([1.0 if x > y["pooled"] else 0.5 if x == y["pooled"] else 0.0 for x in pooled.values() for y in s])
        print(f"PROB-IMPROVEMENT fm/dbe blind vs {alg} ({len(s)} seeds): {pi:.3f}")
missing = [m for m in MINDS if m not in got]
if missing or not B:
    why = (f"raisings lived: {len(got)} of 10 ({' '.join(missing)} missing)" if missing else "") + ("; " if missing and not B else "") + ("no baseline score files" if not B else "")
    print(("INTERIM" if interim else "VERDICT INCONCLUSIVE") + f" paper-e2 {why}"); sys.exit(0)
v = list(pooled.values()); bmean = {a: mean([x["pooled"] for x in s]) for a, s in B.items()}; bname = max(bmean, key=bmean.get); best = bmean[bname]
lo, hi = ci(v); vd = verdict(v, best)
k = 0
for f in FAMS:
    fv = [got[m][f] for m in MINDS]; fb = {a: mean([x["fam"][f] for x in s]) for a, s in B.items()}; fn = max(fb, key=fb.get)
    fvd = verdict(fv, fb[fn]); k += fvd == "PASS"; flo, fhi = ci(fv)
    print(f"FAMILY {f}: {fvd} ten raisings {mean(fv):.3f} (95% CI {flo:.3f}-{fhi:.3f}, lowest {min(fv):.3f}) vs best baseline {fn} {fb[fn]:.3f}" +
          (f"  [all-zero act scores {CONST0[f]:.3f} here]" if f in CONST0 else ""))
print(f"PER-FAMILY PASS {k} of 8 (reported; the pooled verdict is the headline)")
print(("INTERIM " if interim else "VERDICT ") + f"{vd} paper-e2 ten raisings fm/dbe on the 8 blind families {mean(v):.3f} (sd {sd(v):.3f}, 95% CI {lo:.3f}-{hi:.3f}) vs best tuned baseline {bname} {best:.3f}; lowest raising {min(v):.3f}")
