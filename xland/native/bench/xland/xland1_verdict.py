"""Rule xland-1 (native/findings/brain_v4_benchmark.md s.6), read mechanically. usage: python3 xland1_verdict.py [results dir]
Arm for the headline: highest mean solved_share over its last 10 raising stretches (training rulesets only), chosen before any eval."""
import json, os, sys, math
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "xland")
RAND = 0.17550637638487387  # random reference, held-out, published protocol (results/xland/random/eval_split0.2.json)
arms = {}
for a in ("B", "C", "D"):
    d = os.path.join(R, "xland1-" + a)
    try: rows = [json.loads(l) for l in open(os.path.join(d, "raise.jsonl")) if l.startswith("{")]
    except OSError: continue
    ev = {k: json.load(open(os.path.join(d, f"eval_{k}.json"))) for k in ("held_frozen", "held_live", "official_frozen") if os.path.exists(os.path.join(d, f"eval_{k}.json"))}
    arms[a] = dict(pick=sum(r["solved_share"] for r in rows[-10:]) / max(1, len(rows[-10:])), steps=rows[-1]["steps"] if rows else 0, ev=ev)
for a, x in arms.items():
    print(a, "raised %.1fM" % (x["steps"] / 1e6), "pick %.3f" % x["pick"], " ".join("%s %.3f±%.3f p20 %.3f" % (k, v["returns_mean"], v["returns_se"], v["returns_20percentile"]) for k, v in x["ev"].items()))
done = {a: x for a, x in arms.items() if "held_frozen" in x["ev"] and x["steps"] >= 40_000_000}
if len(done) < 3: print("VERDICT INCONCLUSIVE xland-1-part1 waiting: %d of 3 arms finished" % len(done)); sys.exit(0)
best = max(done, key=lambda a: done[a]["pick"]); e = done[best]["ev"]["held_frozen"]
se = math.hypot(e["returns_se"], 0.018241721201994347); d = e["returns_mean"] - RAND
print("VERDICT %s xland-1-part1 arm %s held-out frozen %.4f vs random %.4f (+%.4f, %.1f se)" % ("PASS" if d >= 0.10 and d > 5 * se else "FAIL", best, e["returns_mean"], RAND, d, d / se))
rl = os.path.join(R, "xland1-rl2", "rl2_eval.jsonl")
pts = [json.loads(l) for l in open(rl)] if os.path.exists(rl) else []
p = next((q for q in pts if q["transitions"] >= 40_000_000), None)
if not p: print("VERDICT INCONCLUSIVE xland-1-part2 waiting for RL^2's first evaluation past 40M"); sys.exit(0)
# RL^2's evaluation prints no se; its 512 lives' spread is taken as ours (stated in the verdict); the rule's 2 se is of the difference
diff = e["returns_mean"] - p["eval/returns_mean"]; sed = math.sqrt(2) * e["returns_se"]
v = "PASS" if diff > 2 * sed else "FAIL" if diff < -2 * sed else "INCONCLUSIVE"
print("VERDICT %s xland-1-part2 arm %s %.4f vs RL^2 %.4f at %.1fM steps (diff %+.4f, %.1f se; RL^2 se taken equal to ours)" % (v, best, e["returns_mean"], p["eval/returns_mean"], p["transitions"] / 1e6, diff, diff / sed))
