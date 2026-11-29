#!/usr/bin/env python3
"""native/findings/brain_v4_skill.md, the rule skill-fight, from run_skill.sh's lives (fresh-a-ARM-OPP-sSEED.jsonl, a line a round).
usage: fice_skill_verdict.py native/results/fight/BATCH [OPP]
For each arm and seed: the health difference a round over rounds 1-100, 101-200, 201-300 and 101-300, the share of rounds won by
third, L (the last third less the first), how alike the moves of one block of 50 rounds are to the next block's (the cosine of the
two shares of the 16 moves: style kept), the share of thoughts on the block's three most used moves, and for the arms with the
library how often a champion was replaced or crowned a round and the share of thoughts it drove."""
import glob, json, math, os, re, sys
d = sys.argv[1]; opp = sys.argv[2] if len(sys.argv) > 2 else "PyRandom"
def mean(x): return sum(x) / len(x) if x else float("nan")
def se(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float("nan")
def cos(a, b):
    na, nb = math.sqrt(sum(v * v for v in a)), math.sqrt(sum(v * v for v in b)); return sum(x * y for x, y in zip(a, b)) / (na * nb) if na > 0 and nb > 0 else float("nan")
L = {}
for f in sorted(glob.glob(os.path.join(d, "fresh-a-*-%s-s*.jsonl" % opp))):
    m = re.match(r"fresh-a-(.+)-%s-s(\d+)\.jsonl$" % opp, os.path.basename(f)); r = [json.loads(l) for l in open(f) if l.strip()]
    if not m or len(r) < 30: continue
    n = len(r); t = n // 3; x = [v["diff"] for v in r]; w = [v["win"] for v in r]; blocks = []
    for i in range(0, n - n % 50 if n >= 100 else n, 50 if n >= 100 else max(1, n // 4)):
        mv = [0] * len(r[0]["moves"])
        for v in r[i:i + (50 if n >= 100 else max(1, n // 4))]:
            for q in range(len(mv)): mv[q] += v["moves"][q]
        blocks.append(mv)
    alike = [cos(blocks[i], blocks[i + 1]) for i in range(len(blocks) - 1)]; top3 = [sum(sorted(b)[-3:]) / max(1, sum(b)) for b in blocks]
    e = dict(n=n, d1=mean(x[:t]), d2=mean(x[t:2 * t]), d3=mean(x[2 * t:]), late=mean(x[t:]), all=mean(x), w1=mean(w[:t]), w2=mean(w[t:2 * t]), w3=mean(w[2 * t:]), alike=mean(alike), alikeLate=mean(alike[len(alike) // 2:]), top3=mean(top3), top3Late=mean(top3[len(top3) // 2:]))
    e["L"] = e["d3"] - e["d1"]
    if "skill" in r[-1]:
        s = r[-1]["skill"]; e["changes"] = (s["switches"] + s["crowned"]) / n; e["driven"] = s["driven"] / max(1, s["thoughts"]); e["kinds"] = s["kinds"]; e["champions"] = r[-1].get("champions", "")
        half = r[n // 2 - 1]["skill"]; e["changesLate"] = (s["switches"] + s["crowned"] - half["switches"] - half["crowned"]) / (n - n // 2)
        # style against reward, within the life: blocks of 25 rounds, champion changes in the block against its mean health difference
        bx, by = [], []; prev = 0
        for i in range(25, n + 1, 25):
            c = r[i - 1]["skill"]["switches"] + r[i - 1]["skill"]["crowned"]; bx.append(c - prev); prev = c; by.append(mean(x[i - 25:i]))
        mx, my = mean(bx), mean(by); sx = math.sqrt(sum((v - mx) ** 2 for v in bx)); sy = math.sqrt(sum((v - my) ** 2 for v in by))
        e["corr"] = sum((a - mx) * (b - my) for a, b in zip(bx, by)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")
    L.setdefault(m.group(1), {})[int(m.group(2))] = e
arms = sorted(L); print("opponent", opp)
print("| arm | seed | rounds | diff 1st third | 2nd | 3rd | L (3rd - 1st) | diff from the 2nd third on | won 1st, 2nd, 3rd | blocks alike (late) | top 3 moves' share (late) | champion changes a round (2nd half) | driven | kinds | changes against diff, r |"); print("|---|" + "---|" * 14)
for a in arms:
    for s in sorted(L[a]):
        e = L[a][s]; print("| %s | %d | %d | %+.1f | %+.1f | %+.1f | %+.1f | %+.1f | %.2f %.2f %.2f | %.3f (%.3f) | %.2f (%.2f) | %s | %s | %s | %s |" % (a, s, e["n"], e["d1"], e["d2"], e["d3"], e["L"], e["late"], e["w1"], e["w2"], e["w3"], e["alike"], e["alikeLate"], e["top3"], e["top3Late"],
            "%.3f (%.3f)" % (e["changes"], e["changesLate"]) if "changes" in e else "-", "%.2f" % e["driven"] if "driven" in e else "-", e.get("kinds", "-"), "%+.2f" % e["corr"] if "corr" in e else "-"))
    v = list(L[a].values()); print("| %s | mean | | %+.1f | %+.1f | %+.1f | %+.1f (se %.1f) | %+.1f (se %.1f) | %.2f %.2f %.2f | %.3f | %.2f | | | | |" % (a, mean([e["d1"] for e in v]), mean([e["d2"] for e in v]), mean([e["d3"] for e in v]), mean([e["L"] for e in v]), se([e["L"] for e in v]), mean([e["late"] for e in v]), se([e["late"] for e in v]), mean([e["w1"] for e in v]), mean([e["w2"] for e in v]), mean([e["w3"] for e in v]), mean([e["alike"] for e in v]), mean([e["top3"] for e in v])))
if "cat" in L:
    for a in arms:
        if a == "cat": continue
        seeds = sorted(set(L[a]) & set(L["cat"]))
        if not seeds: continue
        def rule(name, key, both=True):
            dd = [L[a][s][key] - L["cat"][s][key] for s in seeds]; up = sum(1 for v in dd if v > 0); dn = sum(1 for v in dd if v < 0)
            print("VERDICT %s skill-fight %s %s against cat: %+.2f (se %.2f) by seed %s" % ("BETTER" if up == len(dd) else "WORSE" if dn == len(dd) else "NO DIFFERENCE SHOWN", name, a, mean(dd), se(dd), " ".join("%+.2f" % v for v in dd)))
        rule("a late health difference (from the 2nd third on)", "late"); rule("c style kept (blocks of 50 rounds alike)", "alike")
        Ls = [L[a][s]["L"] for s in seeds]; print("VERDICT %s skill-fight b builds up %s: L %+.1f (se %.1f) by seed %s" % ("PASS" if all(v > 0 for v in Ls) else "FAIL", a, mean(Ls), se(Ls), " ".join("%+.1f" % v for v in Ls)))
    Ls = [L["cat"][s]["L"] for s in sorted(L["cat"])]; print("(cat alone: L %+.1f by seed %s)" % (mean(Ls), " ".join("%+.1f" % v for v in Ls)))
for a in arms:
    for s in sorted(L[a]):
        if L[a][s].get("champions"): print("CHAMPIONS %s seed %d at the end: %s" % (a, s, L[a][s]["champions"][:400]))
