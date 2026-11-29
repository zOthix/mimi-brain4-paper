#!/usr/bin/env python3
"""Paper advised run R2: baselines with a matched plastic pathway (rule paper-r2, native/findings/paper_advised_runs.md; written 2026-11-28 by
paper worker #11 BEFORE any R2 run). The pathway: fastmap.py (ho_run.py --fast). usage (paper-e34 worktree root):
  paper_r2.py pick [--write]   the search (tune mode, 5M, seeds 1-3, scored det on the 3 validation families, block 500000) -> paper/r2/pick.json
  paper_r2.py verdict          the finals (77M, seeds 101-110) re-scored det + sampled on the held-out ten and the blind 8 -> rule paper-r2
Search grid: eta in ETAS (0.3, 1, 3, 10 x ours 0.0025) x sig in SIGS, per algorithm (ppo c14, rppo c14 = the E4a winners). Pick per
algorithm: the highest mean over the 3 seeds (crashed/missing = 0); ties to the smaller se, then to the defaults (eta 0.0025, sig 0.1), then the
smaller eta. If a pick sits on the top eta edge, pick prints EDGE and the extension row (eta 0.075) is run before any final (stage r2x).
The pathway alone (a learner that sends 0; no training): the same grid on the validation families (paper/r2/zero/tune/zero_*.json), the same
pick rule, then scored on the held-out ten and the blind 8 (secondary row)."""
import os, sys, re, json, math, glob, subprocess
P = "native/results/bench_fair/paper"; R2 = f"{P}/r2"; FRESH = ["8710000", "8720000", "8730000"]; T9 = 2.262
ETAS = [0.00075, 0.0025, 0.0075, 0.025]; EXT = [0.075]; SIGS = [0.1, 0.3]; ALGS = [("ppo", 14), ("rppo", 14)]
def mean(x): return sum(x) / len(x)
def sd(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")
def se(x): return sd(x) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
def tag(eta, sig): return f"eta{eta:g}_sig{sig:g}"
def pick():
    out = {}; etas = ETAS + [e for e in EXT if glob.glob(f"{R2}/{tag(e, SIGS[0])}/tune/*.json")]
    for alg, cid in ALGS:
        rows = []
        for eta in etas:
            for sig in SIGS:
                x = []; n = 0
                for s in (1, 2, 3):
                    f = f"{R2}/{tag(eta, sig)}/tune/{alg}_c{cid}_s{s}.json"; j = json.load(open(f)) if os.path.exists(f) else {}
                    ok = j.get("status") == "done" and int(j.get("budget", 0)) == 5000000 and (j.get("paper") or {}).get("fast", {}).get("eta") == eta and j["paper"]["fast"]["sig"] == sig
                    n += ok; x.append(j["final"]["score"] if ok else 0.0)
                rows.append(dict(eta=eta, sig=sig, mean=mean(x), se=se(x), n=n, seeds=x))
        rk = sorted(rows, key=lambda r: (-r["mean"], r["se"], (r["eta"], r["sig"]) != (0.0025, 0.1), r["eta"]))
        print(f"== {alg} c{cid} + plastic pathway, 5M validation: " + "; ".join(f"eta={r['eta']:g} sig={r['sig']:g} {r['mean']:.4f} (se {r['se']:.4f}, n={r['n']})" for r in rows) + f" -> eta={rk[0]['eta']:g} sig={rk[0]['sig']:g}")
        edge = rk[0]["eta"] == max(etas) and max(etas) < max(EXT)
        if edge: print(f"EDGE {alg}: the pick is on the top eta edge {rk[0]['eta']:g}: run stage r2x (eta {EXT[0]:g}) and pick again")
        out[alg] = dict(cid=cid, eta=rk[0]["eta"], sig=rk[0]["sig"], edge=edge, missing=sum(3 - r["n"] for r in rows), table=rows)
    zr = []
    for eta in etas:
        for sig in SIGS:
            f = f"{R2}/zero/{tag(eta, sig)}/tune/zero_s1.json"
            if os.path.exists(f): zr.append(dict(eta=eta, sig=sig, score=json.load(open(f))["blocks"]["500000"]["score"]))
    if zr:
        zk = sorted(zr, key=lambda r: (-r["score"], (r["eta"], r["sig"]) != (0.0025, 0.1), r["eta"]))
        print("== pathway alone (learner sends 0), validation 32 lives: " + "; ".join(f"eta={r['eta']:g} sig={r['sig']:g} {r['score']:.4f}" for r in zr) + f" -> eta={zk[0]['eta']:g} sig={zk[0]['sig']:g}")
        out["zero"] = dict(eta=zk[0]["eta"], sig=zk[0]["sig"], edge=zk[0]["eta"] == max(etas) and max(etas) < max(EXT), table=zr)
    return out
def ours(path, tagl):
    txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../agent", path)).read()
    line = next(l for l in txt.splitlines() if l.startswith(f"TABLE {tagl}"))
    return [float(x) for x in re.findall(r"(?:m3|born0|m3s2|m3s3|r\d) (\d\.\d+)", line.split("|")[1])]
def verdict():
    pk = json.load(open(f"{R2}/pick.json")); bits = []; res = {}
    for suite in ("held", "blind"):
        for alg, cid in ALGS:
            rows = []
            for s in range(101, 111):
                f = f"{R2}/score/{suite}/{alg}/final/score_{alg}_c{cid}_s{s}_77M.zip.json"
                if not os.path.exists(f): continue
                bl = json.load(open(f))["blocks"]
                if sorted(bl) != FRESH or "sto" not in bl[FRESH[0]]: continue
                if suite == "held":
                    tr = json.load(open(f"{R2}/final/final/{alg}_c{cid}_s{s}.json"))["ckpts"]["77000000"]["blocks"]
                    if any(bl[b]["lives"] != tr[b]["lives"] for b in FRESH): bits.append(f"{alg}/s{s}")
                rows.append(dict(det=mean([bl[b]["score"] for b in FRESH]), sto=mean([bl[b]["sto"]["score"] for b in FRESH]),
                                 pf={f_: mean([bl[b]["per_family"][f_] for b in FRESH]) for f_ in bl[FRESH[0]]["per_family"]}))
            res[(suite, alg)] = rows
            if rows:
                d = [r["det"] for r in rows]; st = [r["sto"] for r in rows]
                print(f"TABLE r2 {suite} {alg} c{cid} + pathway eta={pk[alg]['eta']:g} sig={pk[alg]['sig']:g}: n={len(rows)} det {mean(d):.4f} (se {se(d):.4f}) sampled {mean(st):.4f} (se {se(st):.4f})")
                print(f"  FAMILIES r2 {suite} {alg} det: " + " ".join(f"{k} {mean([r['pf'][k] for r in rows]):.3f}" for k in rows[0]["pf"]))
        z = f"{R2}/score/{suite}/zero/final/zero_s1.json"
        if os.path.exists(z):
            bl = json.load(open(z))["blocks"]; zs = mean([bl[b]["score"] for b in FRESH]) if sorted(bl) == FRESH else None
            res[(suite, "zero")] = zs; print(f"TABLE r2 {suite} pathway alone eta={pk['zero']['eta']:g} sig={pk['zero']['sig']:g}: {zs:.4f} (32 lives x 3 blocks)" if zs is not None else f"TABLE r2 {suite} pathway alone: blocks missing")
    print("BITS " + ("PASS: held-out det re-score equal to the in-training block read, life for life" if not bits else "FAIL: " + " ".join(bits)))
    e1 = ours("native/results/paper/e1/VERDICT.txt", "fm dbe fresh blocks"); e2 = ours("native/results/paper/e2/VERDICT.txt", "fm dbe blind fresh")
    for suite, v, name in (("held", e1, "E1 fm/dbe held-out ten"), ("blind", e2, "E2 fm/dbe blind 8")):
        lo = mean(v) - T9 * sd(v) / math.sqrt(len(v)); ent = {}
        for alg, cid in ALGS:
            r = res.get((suite, alg), [])
            if len(r) < 10: continue
            d = [x["det"] for x in r]; st = [x["sto"] for x in r]; m = d if mean(d) >= mean(st) else st; ent[alg] = (mean(m), se(m))
        pre = "VERDICT" if suite == "held" else "SECONDARY"
        if len(ent) < 2 or bits: print(f"{pre} INCONCLUSIVE paper-r2 {suite}: " + ("bits differ" if bits else f"finals missing ({len(ent)} of 2 complete)")); continue
        ba, (bm, bse) = max(ent.items(), key=lambda kv: kv[1][0]); thr = bm + 2 * bse
        vd = "PASS" if lo > thr else ("FAIL" if mean(v) < bm else "INCONCLUSIVE")
        zs = res.get((suite, "zero"))
        print(f"{pre} {vd} paper-r2 {suite}: ten raisings {name} {mean(v):.4f} (95% CI lower {lo:.4f}) vs best plastic baseline {ba}+pathway entry max(det,sampled) {bm:.4f} + 2 se {thr:.4f}"
              + (f"; pathway alone {zs:.4f} ({'below' if zs is not None and lo > zs else 'NOT below'} our lower CI)" if zs is not None else ""))
if __name__ == "__main__":
    if sys.argv[1] == "pick":
        o = pick()
        if "--write" in sys.argv:
            if any(v.get("missing") for k, v in o.items() if k != "zero") or any(v.get("edge") for v in o.values()) or "zero" not in o: sys.exit("pick: runs missing, zero rows missing, or an EDGE: nothing written")
            json.dump(o, open(f"{R2}/pick.json", "w"), indent=1); print("written", f"{R2}/pick.json")
    else: verdict()
