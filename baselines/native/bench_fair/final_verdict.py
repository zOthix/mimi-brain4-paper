#!/usr/bin/env python3
"""Final verdict (pre-registered in native/findings/bench_fair.md, section 'Finals'). usage: final_verdict.py [results_dir]
Baselines: ho/final/{ppo_c22,rppo_c14}_s101..110.json, held-out-ten 'eff' mean at checkpoints 10M 30M 77M 100M 300M (77M = v4_meta3's own raising experience, 300M = the upper matched budget).
Brain v4: v4final/{dbe,d}_<block>.txt (CONFIRMED mind v4_meta3) (any later brain: add to the tuple list), GYMSCORE heldout per fresh block of lives.
Rule per (v4 entry, baseline, budget): d = v4 - baseline; se = sqrt(se_v4^2 + se_base^2) (se_v4 over the 3 life blocks; se_base over the 10 training seeds).
PASS: d > 2 se. FAIL: d < -2 se. INCONCLUSIVE otherwise, and INCONCLUSIVE whenever fewer than MIN_SEEDS (8) of the 10 baseline seeds have a score at that checkpoint
(a crashed/missing seed is excluded, never scored 0). Caveat printed with every line: v4 has ONE raised mind (its se is over life blocks, not training seeds)."""
import sys, os, re, json, glob, math, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "native/results/bench_fair"
MIN_SEEDS, NSEEDS = 8, 10
CK = ["10000000", "30000000", "77000000", "100000000", "300000000"]
def mse(x): x = np.array(x, float); return (float("nan"), float("nan"), 0) if len(x) == 0 else (x.mean(), x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan"), len(x))
base = {}
for alg, cid in (("ppo", 22), ("rppo", 14)):
    rows = {k: [] for k in CK}; per = {}
    fs = {os.path.basename(x) for x in glob.glob(f"{R}/ho/final/{alg}_c{cid}_s*.json") + glob.glob(f"{R}/ho_dup/final/{alg}_c{cid}_s*.json")}
    for f in sorted(f"{R}/ho/final/{b}" if os.path.exists(f"{R}/ho/final/{b}") else f"{R}/ho_dup/final/{b}" for b in fs):
        j = json.load(open(f)); ck = dict(j.get("ckpts") or {})
        # a duplicate of the same seed (same code and protocol, another machine; ho_dup/) fills only checkpoints the primary lacks
        fd = f.replace("/ho/final/", "/ho_dup/final/")
        if fd != f and os.path.exists(fd):
            jd = json.load(open(fd)); add = {k: v for k, v in (jd.get("ckpts") or {}).items() if k not in ck}; ck.update(add)
            if add: print(f"NOTE {alg} seed {j['seed']}: checkpoints {sorted(int(x) // 10**6 for x in add)}M taken from its duplicate run (ho_dup)")
            if "final" not in j and "final" in jd: j["final"] = jd["final"]
        # a crashed or unfinished seed is EXCLUDED at every checkpoint it has no score for (never scored 0); checkpoints it reached before the crash count
        if "error" in j: print(f"NOTE {alg} seed {j['seed']} crashed after {j.get('steps_done', '?')} steps: {j['error'][:120]} (excluded where it has no score; kept checkpoints: {sorted(int(x) // 10**6 for x in ck) or 'none'})")
        elif j.get("status") == "running": print(f"NOTE {alg} seed {j['seed']} still running (checkpoints so far: {sorted(int(x) // 10**6 for x in ck) or 'none'})")
        if j.get("nan_skips"): print(f"NOTE {alg} seed {j['seed']}: NaN guard skipped {j['nan_skips']} of {j.get('updates', '?')} updates ({j.get('nan_guard', '')[:80]})")
        for k in CK:
            c = ck.get(k) or ck.get(str(int(float(k))))
            if c: rows[k].append(c["score"])
        if "final" in j:
            for fam, v in j["final"]["per_family"].items(): per.setdefault(fam, []).append(v)
    base[alg] = (rows, per)
v4 = {}
for name, pat in (("v4_meta3 D-then-EVO + thaw (CONFIRMED)", "dbe"), ("v4_meta3 D + thaw (CONFIRMED)", "d")):
    xs = []; p0 = None
    for f in sorted(glob.glob(f"{R}/v4final/{pat}_7*.txt")):
        m = re.search(r"GYMSCORE train \S+ heldout (\S+)", open(f).read())
        if m: xs.append(float(m.group(1)))
        if f.endswith("_700000.txt") and m: p0 = float(m.group(1))
    v4[name] = (xs, p0)
print("TABLE held-out ten, eff (mean, se, n)")
for alg, (rows, per) in base.items():
    print(f"TABLE {alg} tuned: " + "  ".join(f"{int(k)//10**6}M {m:.3f}+-{s:.3f} (n={n})" for k in CK for m, s, n in [mse(rows[k])] if n))
for name, (xs, p0) in v4.items():
    if xs: m, s, n = mse(xs); print(f"TABLE {name}: {m:.3f}+-{s:.3f} over {n} life blocks (32 lives a family each); the baselines' own lives (block 700000): {p0}")
print("CURVE sample efficiency (score vs env steps): baselines above; v4_meta3 was raised on about 77M thoughts, so its single point sits at 77M")
for alg, (rows, per) in base.items():
    if per: print(f"FAMILIES {alg} 300M: " + " ".join(f"{f} {np.mean(v):.2f}" for f, v in per.items()))
CAV = "v4 = one raised mind, se over life blocks not training seeds; v4 settings hand-picked/evolved on validation (tuned too); baselines tuned on 3 validation families at 5M steps, not at 300M"
for name, (xs, p0) in v4.items():
    if len(xs) < 2: continue
    mv, sv, _ = mse(xs)
    for alg, (rows, per) in base.items():
        for k in ("77000000", "300000000"):
            if len(rows[k]) < MIN_SEEDS:
                print(f"VERDICT INCONCLUSIVE v4-vs-{alg}-tuned@{int(k)//10**6}M [{name}] only {len(rows[k])} of {NSEEDS} baseline seeds have a score here (need {MIN_SEEDS}); no comparison"); continue
            mb, sb, nb = mse(rows[k]); d = mv - mb; se = math.hypot(sv, sb)
            v = "PASS" if d > 2 * se else "FAIL" if d < -2 * se else "INCONCLUSIVE"
            print(f"VERDICT {v} v4-vs-{alg}-tuned@{int(k)//10**6}M [{name}] v4 {mv:.3f}+-{sv:.3f} baseline {mb:.3f}+-{sb:.3f} (n={nb}) diff {d:+.3f} se {se:.3f} ({d/se:+.1f} se) | {CAV}")
