#!/usr/bin/env python3
"""native/findings/brain_v4_skill.md section 17, the rule skill-fight-seen, from run_skill.sh's lives (fresh-a-ARM-OPP-sSEED.jsonl).
usage: fice_seen_verdict.py native/results/fight/BATCH [OPP]
Per arm and seed: the health difference a round by third and from the 2nd third on, rounds won, what was seen; then the pairs
m (tsW against ts: the move set), o (tsoW against tsW: seen skills), c (tsocW against tsoW: counters), each by seed."""
import glob, json, os, re, sys
d = sys.argv[1]; opp = sys.argv[2] if len(sys.argv) > 2 else "MctsAiZoning"
def mean(x): return sum(x) / len(x) if x else float("nan")
L = {}
for f in sorted(glob.glob(os.path.join(d, "fresh-a-*-%s-s*.jsonl" % opp))):
    m = re.match(r"fresh-a-(.+)-%s-s(\d+)\.jsonl$" % opp, os.path.basename(f)); r = [json.loads(l) for l in open(f) if l.strip()]
    if not m or len(r) < 90: print("(short or unread: %s, %d rounds)" % (os.path.basename(f), len(r))); continue
    n = len(r); t = n // 3; x = [v["diff"] for v in r]; w = [v["win"] for v in r]; s = r[-1].get("skill", {})
    L.setdefault(m.group(1), {})[int(m.group(2))] = dict(n=n, d=[mean(x[:t]), mean(x[t:2 * t]), mean(x[2 * t:])], late=mean(x[t:]), wl=mean(w[t:]), w=[mean(w[:t]), mean(w[t:2 * t]), mean(w[2 * t:])],
        seen=s.get("seen", 0), kept=s.get("seen_kept", 0), told=sum(v.get("opp_told", 0) for v in r), th=sum(v["thoughts"] for v in r), champions=r[-1].get("champions", ""))
print("opponent", opp); print("| arm | seed | rounds | diff by third | from the 2nd third on | won by third | won from the 2nd third on | thoughts | their acts told | seen runs judged | seen kept as skills |"); print("|---|" + "---|" * 10)
for a in sorted(L):
    for s in sorted(L[a]):
        e = L[a][s]; print("| %s | %d | %d | %+.0f %+.0f %+.0f | %+.1f | %.2f %.2f %.2f | %.2f | %d | %d | %d | %d |" % (a, s, e["n"], *e["d"], e["late"], *e["w"], e["wl"], e["th"], e["told"], e["seen"], e["kept"]))
def pair(name, a, b, thr):
    if a not in L or b not in L: return
    seeds = sorted(set(L[a]) & set(L[b]))
    if len(seeds) < 2: print("VERDICT INCONCLUSIVE skill-fight-seen %s: fewer than 2 seeds with both arms" % name); return
    dd = [L[a][s]["late"] - L[b][s]["late"] for s in seeds]
    v = "BETTER" if all(x >= thr for x in dd) else "WORSE" if all(x <= -thr for x in dd) else "NOT-SHOWN"
    print("VERDICT %s skill-fight-seen %s (%s against %s, health a round from the 2nd third on, %d or more in every seed): %s (seeds %s)" % (v, name, a, b, thr, " ".join("%+.1f" % x for x in dd), " ".join(map(str, seeds))))
pair("m the move set", "tsW", "ts", 40); pair("o seen skills", "tsoW", "tsW", 30); pair("c counters", "tsocW", "tsoW", 30); pair("oc seen skills and counters", "tsocW", "tsW", 30)
for a in sorted(L):
    if len(L[a]) >= 2 and all(e["late"] >= 0 and e["wl"] >= 0.5 for e in L[a].values()): print("HOLDS-ITS-OWN %s against %s: from the 2nd third on not behind in health and half the rounds won, in every seed" % (a, opp))
for a in sorted(L):
    for s in sorted(L[a]):
        if L[a][s]["champions"]: print("BEST %s seed %d at the end: %s" % (a, s, L[a][s]["champions"][:300]))
