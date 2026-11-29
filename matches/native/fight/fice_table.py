#!/usr/bin/env python3
"""The FightingICE tables and verdicts (native/findings/brain_fightingice.md, section 3: the rules were written before any life was read).
usage: fice_table.py native/results/fight/BATCH [BATCH2 ...]
A life is one .jsonl (agent-obs[-extra]-OPP-sSEED.jsonl), a line a round. Per arm and opponent: lives, share of rounds won, mean
health difference at a round's end (mine - theirs, of 400), the same over each half of the life; standard errors are between lives."""
import glob, json, math, os, re, sys

def mean(x): return sum(x) / len(x)
def se(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float("nan")

lives = {}
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        m = re.match(r"(.+)-([A-Za-z0-9]+)-s(\d+)\.jsonl$", os.path.basename(f))
        if not m: continue
        r = [json.loads(l) for l in open(f) if l.strip()]
        if not r: continue
        h = len(r) // 2
        lives.setdefault((m.group(2), m.group(1)), {})[int(m.group(3))] = dict(n=len(r), win=mean([x["win"] for x in r]), diff=mean([x["diff"] for x in r]),
            d1=mean([x["diff"] for x in r[:h]]) if h else float("nan"), d2=mean([x["diff"] for x in r[h:]]), th=mean([x["thoughts"] for x in r]))
opps = sorted({k[0] for k in lives})
for opp in opps:
    print("\n## against %s\n" % opp)
    print("| arm | lives | rounds | won | health difference | first half | second half | thoughts a round |"); print("|---|---|---|---|---|---|---|---|")
    for (o, arm), L in sorted(lives.items()):
        if o != opp: continue
        v = list(L.values())
        print("| %s | %d | %d | %.2f (%.2f) | %+.0f (%.0f) | %+.0f | %+.0f | %.0f |" % (arm, len(v), sum(x["n"] for x in v), mean([x["win"] for x in v]), se([x["win"] for x in v]),
              mean([x["diff"] for x in v]), se([x["diff"] for x in v]), mean([x["d1"] for x in v]), mean([x["d2"] for x in v]), mean([x["th"] for x in v])))

def paired(rule, opp, a, b, key="diff"):
    """b against a, paired by seed: PASS when ahead by 2 standard errors and in every seed; FAIL the mirror; else INCONCLUSIVE."""
    A, B = lives.get((opp, a)), lives.get((opp, b))
    if not A or not B: return
    s = sorted(set(A) & set(B)); d = [B[q][key] - A[q][key] for q in s]
    if len(d) < 2: print("VERDICT INCONCLUSIVE %s %s: %s against %s: %d seeds" % (rule, opp, b, a, len(d))); return
    m, e = mean(d), se(d); v = "PASS" if m >= 2 * e and all(x > 0 for x in d) else "FAIL" if m <= -2 * e and all(x < 0 for x in d) else "INCONCLUSIVE"
    print("VERDICT %s %s %s: %s against %s: %+.1f (se %.1f; by seed %s)" % (v, rule, opp, b, a, m, e, " ".join("%+.0f" % x for x in d)))

print()
for opp in opps:
    for ag in ("mind", "fresh"):
        paired("fight-sight", opp, ag + "-a", ag + "-b")
        paired("fight-blind", opp, "rand-a", ag + "-c")
        paired("fight-floor", opp, "rand-a", ag + "-a")
        paired("fight-delay", opp, ag + "-a", ag + "-a-nodelay")
    for (o, arm), L in sorted(lives.items()):
        if o != opp or arm.startswith("rand"): continue
        d = [x["d2"] - x["d1"] for x in L.values()]
        if len(d) < 2: continue
        m, e = mean(d), se(d); v = "PASS" if m >= 2 * e and all(x > 0 for x in d) else "FAIL" if m <= -2 * e and all(x < 0 for x in d) else "INCONCLUSIVE"
        print("VERDICT %s fight-learn %s: %s second half against first: %+.1f (se %.1f; by life %s)" % (v, opp, arm, m, e, " ".join("%+.0f" % x for x in d)))
