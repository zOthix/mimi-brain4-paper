#!/usr/bin/env python3
"""Paper E3: the baselines with the same failure memory (rule paper-e3, ~/brain-grants/paper/review-2026-11-25/p0-runplan.md section E3,
written before any E3 run; this script was committed on branch paper-e34 BEFORE the E3 search and finals were sent).
usage (worktree root):  paper_e3.py pick [--write]     the search -> the k per algorithm (paper/e3/pick.json)
                        paper_e3.py verdict            the finals -> rule paper-e3
The memory: fmem.py, the bit-exact Python port of native/src/brain4_fmem.h (unit test native/bench_fair/test/test_fmem.py: max |a_C - a_py| = 0),
recipe pos=0, keep=1, slots=65536, q=10, skip senses 6 and 7, as native/gym/b4_gym.c sets it up; reset every life; between the learner's act
and the task in training and in scoring (ho_run.py --fmem k=K).
Learners: for each algorithm (ppo, rppo, rl2na) the E4(a) halving winner (paper/e4a/final.json: config and, for rl2na, action mode), so the
memory-off arm is exactly E4(a)'s finals (same config, same seeds 101-110, same blocks).
Search: k in {0.5, 1.5, 3} x 3 seeds (1, 2, 3) at 5M, tune mode (7 tuning families, scored on the 3 validation families), paper/e3/k<K>/tune/.
  Pick per algorithm: the highest mean over the 3 seeds (crashed/missing = 0), the winner's action mode for rl2na; ties to the smaller se,
  then to k = 1.5 (the recipe), then the smaller k. Nothing is written while a run is missing.
Finals: the picked k, seeds 101-110, final mode to 77M, scored on block 700000 and the fresh blocks 8710000 8720000 8730000, models saved:
  paper/e3/final/final/<alg>_c<cid>_s<seed>.json.
Rule paper-e3 (verbatim from the plan): per algorithm, memory-on vs the same algorithm's E4/bench_fair final on the same blocks:
  "the memory helps any learner" if its gain exceeds 2 se; "the learner wins without the memory" if v4 nofm (E1) is above every
  memory-wrapped baseline by more than 2 se.
Applied as: a seed's score = its mean over the three fresh blocks at 77M (block 700000 reported beside); gain d = mean(on) - mean(off) over
  the seeds, se = sqrt(se_on^2 + se_off^2) (seeds independent); per algorithm HELPS if d > 2 se, HURTS if d < -2 se, else NO-CLEAR-GAIN; the
  sentence "the memory helps any learner" only if all three HELP (otherwise the algorithms where it does are named). v4 nofm = E1's ten
  raisings, way dbe, no store, each the mean of the three fresh blocks (native/results/paper/e1/nofm on paper-e1); se = sd / sqrt(n);
  "the learner wins without the memory" if v4 nofm - every memory-wrapped baseline > 2 se (se = sqrt(se_v4^2 + se_base^2)).
  Fewer than 8 of 10 seeds in an arm (or fewer than 10 E1 raisings) -> INCONCLUSIVE for the lines that need it.
Prediction (from the plan): baselines gain a little on maze/detour, and all stay under 0.2."""
import os, sys, re, json, math, subprocess, numpy as np
R = "native/results/bench_fair"; P = f"{R}/paper"; KS = (0.5, 1.5, 3.0); SEEDS = (1, 2, 3); MIN = 8
FRESH = ("8710000", "8720000", "8730000"); E1 = "native/results/paper/e1/nofm"
E1_MINDS = ["m3", "born0", "m3s2", "m3s3", "r1", "r2", "r3", "r4", "r5", "r6"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_e4_verdict import final_rows, show, mse


def winners():
    return {alg: v["next"][0] for alg, v in json.load(open(f"{P}/e4a/final.json")).items()}


def kname(k): return f"k{k:g}"


def pick():
    out, complete = {}, True
    for alg, w in winners().items():
        rows = []
        for k in KS:
            x, n = [], 0
            for s in SEEDS:
                f = f"{P}/e3/{kname(k)}/tune/{alg}_c{w['cid']}_s{s}.json"; j = json.load(open(f)) if os.path.exists(f) else {}
                ok = j.get("status") == "done" and int(j.get("budget", 0)) == 5000000 and (j.get("paper") or {}).get("fmem", {}).get("k") == k; n += ok
                x.append((j["final"]["score"] if w["mode"] == "det" else j["final"]["sto"]["score"]) if ok else 0.0)
            m, se, _ = mse(x); rows.append(dict(k=k, mean=m, se=se, n=n, seeds=x))
            if n < 3: complete = False
        rk = sorted(rows, key=lambda r: (-r["mean"], r["se"], r["k"] != 1.5, r["k"]))
        print(f"== {alg} c{w['cid']}/{w['mode']} with the failure memory, 5M validation: " + "; ".join(f"k={r['k']:g} {r['mean']:.4f} (se {r['se']:.4f}, n={r['n']})" for r in rows) + f" -> k={rk[0]['k']:g}")
        out[alg] = dict(cid=w["cid"], mode=w["mode"], k=rk[0]["k"], table=rows)
    if "--write" in sys.argv:
        if not complete: print("NOT written: the search is incomplete"); sys.exit(1)
        json.dump(out, open(f"{P}/e3/pick.json", "w"), indent=1); print("written", f"{P}/e3/pick.json")


def e1_nofm():
    def text(f):
        if os.path.exists(f): return open(f).read()
        try: return open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../agent", f)).read()
        except Exception: return None
    got = {}
    for m in E1_MINDS:
        xs = []
        for b in FRESH:
            t = text(f"{E1}/{m}_dbe_{b}.txt"); g = t and re.search(r"GYMSCORE train \S+ heldout (\S+)", t)
            if not g: break
            xs.append(float(g.group(1)))
        if len(xs) == 3: got[m] = float(np.mean(xs))
    return got


def verdict():
    pk = json.load(open(f"{P}/e3/pick.json")); res, helps = {}, []
    for alg, p in pk.items():
        on = final_rows(f"{P}/e3/final/final", alg, p["cid"], p["mode"]); off = final_rows(f"{P}/e4a/final/final", alg, p["cid"], p["mode"])
        a = show(f"E3 {alg} c{p['cid']}/{p['mode']} + failure memory k={p['k']:g}", on); b = show(f"E4a {alg} c{p['cid']}/{p['mode']} no memory", off)
        if not a or not b or a[2] < MIN or b[2] < MIN: print(f"VERDICT INCONCLUSIVE paper-e3 {alg}: seeds on {a[2] if a else 0}, off {b[2] if b else 0} (need {MIN} each)"); continue
        d = a[0] - b[0]; se = math.hypot(a[1], b[1]); v = "HELPS" if d > 2 * se else "HURTS" if d < -2 * se else "NO-CLEAR-GAIN"; res[alg] = a
        if v == "HELPS": helps.append(alg)
        print(f"VERDICT {v} paper-e3 {alg}: with memory {a[0]:.4f} (se {a[1]:.4f}) vs without {b[0]:.4f} (se {b[1]:.4f}): gain {d:+.4f} ({d / se:+.1f} se)")
        fams = sorted(next(iter(on.values()))["fam"]); print(f"GAIN-BY-FAMILY {alg}: " + " ".join(f"{f} {np.mean([r['fam'][f] for r in on.values()]) - np.mean([r['fam'][f] for r in off.values()]):+.3f}" for f in fams))
    if len(res) == 3: print("VERDICT " + ("CLAIM the memory helps any learner (all three HELP)" if len(helps) == 3 else f"NO-CLAIM 'helps any learner': it helps {', '.join(helps) or 'none'} of ppo, rppo, rl2na"))
    v4 = e1_nofm()
    if len(v4) < 10: print(f"VERDICT INCONCLUSIVE paper-e3 learner-without-memory: E1 nofm has {len(v4)} of 10 raisings on the fresh blocks"); return
    mv, sv, _ = mse(list(v4.values())); print(f"TABLE v4 nofm (E1, ten raisings, dbe, fresh blocks): {mv:.4f} (se {sv:.4f})")
    if len(res) < 3: print("VERDICT INCONCLUSIVE paper-e3 learner-without-memory: not every memory-wrapped baseline is complete"); return
    zs = {alg: (mv - a[0]) / math.hypot(sv, a[1]) for alg, a in res.items()}
    print(("VERDICT CLAIM the learner wins without the memory" if all(z > 2 for z in zs.values()) else "VERDICT NO-CLAIM the learner wins without the memory")
          + ": v4 nofm minus each memory-wrapped baseline " + ", ".join(f"{alg} {mv - res[alg][0]:+.4f} ({z:+.1f} se)" for alg, z in zs.items()))
    print("PREDICTION all memory-wrapped baselines under 0.2: " + ("held" if all(a[0] < 0.2 for a in res.values()) else "FAILED"))


if __name__ == "__main__":
    {"pick": pick, "verdict": verdict}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
