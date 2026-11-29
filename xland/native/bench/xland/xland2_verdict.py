"""Rule xland-2 (native/findings/brain_v4_benchmark.md s.12), read mechanically. usage: python3 xland2_verdict.py [results dir]"""
import json, os, sys, math
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "xland")
def ev(arm, k):
    f = os.path.join(R, arm, f"eval_{k}.json")
    return json.load(open(f)) if os.path.exists(f) else None
def cmp(name, a, b):  # a vs b on held-out frozen
    d = a["returns_mean"] - b["returns_mean"]; se = math.hypot(a["returns_se"], b["returns_se"])
    print("VERDICT %s xland-2-%s %.4f vs %.4f (diff %+.4f, %.1f se)" % ("BETTER" if d > 2 * se else "WORSE" if d < -2 * se else "LEVEL", name, a["returns_mean"], b["returns_mean"], d, d / se))
def rise(name, e):
    if not e or "per_life_episode" not in e: print("VERDICT INCONCLUSIVE xland-2-%s no per-life episodes" % name); return
    x = np.array(e["per_life_episode"]); dl = x[:, 5:10].mean(1) - x[:, 0]; m = dl.mean(); se = dl.std(ddof=1) / math.sqrt(len(dl))
    print("VERDICT %s xland-2-%s episodes 6-10 minus episode 1: %+.4f (%.1f se; ep1 %.3f, ep6-10 %.3f)" % ("RISES" if m > 2 * se else "FALLS" if m < -2 * se else "FLAT", name, m, m / se, x[:, 0].mean(), x[:, 5:10].mean()))
B1 = ev("xland1-B", "held_frozen"); B2 = ev("xland2-B2", "held_frozen"); E2 = ev("xland2-E2", "held_frozen"); E2c = ev("xland2-E2", "held_frozen_clearepisode")
for n, e in (("B2", B2), ("E2", E2), ("E2 cleared", E2c)):
    if e: print(n, "%.3f±%.3f p20 %.3f per-episode %s" % (e["returns_mean"], e["returns_se"], e["returns_20percentile"], " ".join("%.3f" % v for v in e["per_episode_mean"])))
if B2 and B1: cmp("dclip(B2-vs-xland1B)", B2, B1)
if B2 and E2: cmp("fast(E2-vs-B2)", E2, B2)
rise("perEp-B2", B2); rise("perEp-E2", E2); rise("perEp-E2cleared", E2c)
if not (B2 and E2): print("VERDICT INCONCLUSIVE xland-2-rl2 waiting for both arms"); sys.exit(0)
def pick(arm):
    rows = [json.loads(l) for l in open(os.path.join(R, arm, "raise.jsonl")) if l.startswith("{") and '"stretch"' in l]
    return sum(r["ret_per_ep"] for r in rows[-10:]) / len(rows[-10:])
pb, pe = pick("xland2-B2"), pick("xland2-E2"); best, e = ("xland2-E2", E2) if pe > pb + 0.005 else ("xland2-B2", B2)
print("pick: B2 %.4f E2 %.4f -> %s" % (pb, pe, best))
src = os.path.join(R, "xland2-rl2ep", "rl2_eval.jsonl"); pts = [json.loads(l) for l in open(src)] if os.path.exists(src) else []
p = next((q for q in pts if q["transitions"] >= 40_000_000), None)
if p and "eval/returns_se" in p: rm, rse, how = p["eval/returns_mean"], p["eval/returns_se"], "its own se"
else: rm, rse, how = 5.6168193817, e["returns_se"], "xland-1's RL^2, se taken as ours"
d = e["returns_mean"] - rm; se = math.hypot(e["returns_se"], rse)
print("VERDICT %s xland-2-rl2 %s %.4f vs RL^2 %.4f ± %.4f (%s; diff %+.4f, %.1f se)" % ("PASS" if d > 2 * se else "FAIL" if d < -2 * se else "INCONCLUSIVE", best, e["returns_mean"], rm, rse, how, d, d / se))
if p and "eval/per_episode" in p: print("RL^2 per-episode at %.1fM: %s" % (p["transitions"] / 1e6, " ".join("%.3f" % v for v in p["eval/per_episode"])))
