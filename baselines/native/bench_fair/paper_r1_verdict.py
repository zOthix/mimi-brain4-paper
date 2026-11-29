#!/usr/bin/env python3
"""Paper advised run R1 verdict (rule paper-r1, native/findings/paper_advised_runs.md; written 2026-11-28 by paper worker #11 BEFORE any R1 job).
usage (paper-e34 worktree root): paper_r1_verdict.py [interim]
Reads native/results/paper/r1/<set>/<alg>/final/score_<alg>_c<cid>_s<seed>_77M.zip.json (paper_r1score.sh), checks the det read life for life
against the stored reads, and re-applies the E1 / E2 tests with each baseline's entry = max(det, sampled). Ours: the ten raisings' values from
the E1 / E2 VERDICT.txt TABLE lines on branch origin/paper-e1 (fm/dbe, fresh blocks)."""
import os, sys, re, json, math, subprocess
interim = "interim" in sys.argv[1:]
R = "native/results/paper/r1"; P = "native/results/bench_fair/paper"; E2B = "native/results/paper/e2/base"
FRESH = ["8710000", "8720000", "8730000"]; SEEDS = range(101, 111); ALGS = [("ppo", 14), ("rppo", 14), ("rl2na", 0)]
SETS = ["e4a-held", "e4a-blind", "e3-held", "e3-blind"]; T9 = 2.262
def mean(x): return sum(x) / len(x)
def sd(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")
def se(x): return sd(x) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
def ours(path, tag):
    txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../agent", path)).read()
    line = next(l for l in txt.splitlines() if l.startswith(f"TABLE {tag}"))
    return [float(x) for x in re.findall(r"(?:m3|born0|m3s2|m3s3|r\d) (\d\.\d+)", line.split("|")[1])]
def stored(st, alg, cid, s):
    """the stored det read {block: lives} for the bits check, or None (e3-blind has none)"""
    if st in ("e4a-held", "e3-held"):
        o = json.load(open(f"{P}/{st.split('-')[0]}/final/final/{alg}_c{cid}_s{s}.json")); return {b: v["lives"] for b, v in o["ckpts"]["77000000"]["blocks"].items()}
    if st == "e4a-blind":
        o = json.load(open(f"{E2B}/{alg}/final/score_{alg}_c{cid}_s{s}_77M.zip.json")); return {b: v["lives"] for b, v in o["blocks"].items()}
    return None
tab = {}; bits_bad = []; missing = []
for st in SETS:
    for alg, cid in ALGS:
        rows = []
        for s in SEEDS:
            fn = f"{R}/{st}/{alg}/final/score_{alg}_c{cid}_s{s}_77M.zip.json"
            if not os.path.exists(fn): missing.append(f"{st}/{alg}/s{s}"); continue
            j = json.load(open(fn)); bl = j["blocks"]
            if sorted(bl) != FRESH or "sto" not in bl[FRESH[0]]: missing.append(f"{st}/{alg}/s{s}(incomplete)"); continue
            ref = stored(st, alg, cid, s)
            if ref is not None and any(bl[b]["lives"] != ref[b] for b in FRESH): bits_bad.append(f"{st}/{alg}/s{s}")
            det = mean([bl[b]["score"] for b in FRESH]); sto = mean([bl[b]["sto"]["score"] for b in FRESH])
            fams = list(bl[FRESH[0]]["per_family"])
            pf = {m: {f: mean([(bl[b] if m == "det" else bl[b]["sto"])["per_family"][f] for b in FRESH]) for f in fams} for m in ("det", "sto")}
            rows.append(dict(seed=s, det=det, sto=sto, pf=pf))
        tab[(st, alg)] = rows
print(f"== paper-r1 {'INTERIM ' if interim else ''}read: {sum(len(v) for v in tab.values())} of 120 model reads; missing {len(missing)}" + (f" ({' '.join(missing[:12])}{' ...' if len(missing) > 12 else ''})" if missing else ""))
print("BITS " + ("PASS: every stored det read equal life for life" if not bits_bad else f"FAIL: det differs from the stored read in {len(bits_bad)}: {' '.join(bits_bad)}"))
for st in SETS:
    for alg, cid in ALGS:
        r = tab[(st, alg)]
        if not r: continue
        d = [x["det"] for x in r]; s_ = [x["sto"] for x in r]; dd = [x["sto"] - x["det"] for x in r]
        fams = list(r[0]["pf"]["det"])
        print(f"TABLE {st} {alg} c{cid}: n={len(r)} det {mean(d):.4f} (se {se(d):.4f}) | sampled {mean(s_):.4f} (se {se(s_):.4f}) | sampled-det {mean(dd):+.4f} (se {se(dd):.4f}) | entry {max(mean(d), mean(s_)):.4f}")
        print(f"  FAMILIES {st} {alg} det/sampled: " + " ".join(f"{f} {mean([x['pf']['det'][f] for x in r]):.3f}/{mean([x['pf']['sto'][f] for x in r]):.3f}" for f in fams))
def test(name, v, src, ents):
    lo = mean(v) - T9 * sd(v) / math.sqrt(len(v)); best_alg, best = max(ents.items(), key=lambda kv: kv[1])
    vd = "PASS" if lo > best and min(v) > best else ("FAIL" if lo <= best else "INCONCLUSIVE")
    return vd, f"{name}: ten raisings {src} {mean(v):.4f} (95% CI lower {lo:.4f}, lowest {min(v):.4f}) vs best baseline entry max(det,sampled) {best_alg} {best:.4f}"
def entries(st):
    e = {}
    for alg, cid in ALGS:
        r = tab[(st, alg)]
        if len(r) == 10: e[alg] = max(mean([x["det"] for x in r]), mean([x["sto"] for x in r]))
    return e
e1 = ours("native/results/paper/e1/VERDICT.txt", "fm dbe fresh blocks"); e2 = ours("native/results/paper/e2/VERDICT.txt", "fm dbe blind fresh")
assert len(e1) == 10 and len(e2) == 10, (e1, e2)
out = []
for st, v, src, rule in (("e4a-held", e1, "E1 fm/dbe held-out ten", "held"), ("e4a-blind", e2, "E2 fm/dbe blind 8", "blind"),
                          ("e3-held", e1, "E1 fm/dbe held-out ten (vs baselines + failure memory)", "e3-held"), ("e3-blind", e2, "E2 fm/dbe blind 8 (vs baselines + failure memory)", "e3-blind")):
    ents = entries(st)
    if len(ents) < 3: out.append(("INCONCLUSIVE", rule, f"{st}: baselines missing ({len(ents)} of 3 complete)")); continue
    vd, txt = test(st, v, src, ents); out.append((vd, rule, txt))
pre = "INTERIM" if interim or missing else "VERDICT"
if bits_bad: print(f"{pre} INCONCLUSIVE paper-r1 (bits): det read differs from the stored read in {len(bits_bad)} model reads; no further read")
else:
    for vd, rule, txt in out: print(f"{pre} {vd} paper-r1 {rule} {txt}" + ("" if rule in ("held", "blind") else " [secondary]"))
