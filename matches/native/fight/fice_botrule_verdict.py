#!/usr/bin/env python3
# The rule skill-fight-bot (native/findings/brain_v4_skill.md, section 23.3), from the round records run_botrule.sh left.
# usage: fice_botrule_verdict.py DIR OPP SEEDS (as 18,19,20; one seed prints its lives only)
import json, os, sys
D, opp = sys.argv[1], sys.argv[2]; seeds = [int(x) for x in sys.argv[3].split(",")]
def mean(x): return sum(x) / len(x) if x else float("nan")
def life(tag, s):
    p = f"{D}/fresh-a-{tag}-{opp}-s{s}.jsonl"
    if not os.path.exists(p): return None
    r = [json.loads(x) for x in open(p)]; r = [v for v in r if "diff" in v]; n = len(r); t = n // 3
    if not n: return None
    d = [v["diff"] for v in r]
    return dict(n=n, first=mean(d[:t]), mid=mean(d[t:2 * t]), last=mean(d[2 * t:]), all=mean(d), won=sum(v["win"] > 0 for v in r), wonlast=sum(v["win"] > 0 for v in r[2 * t:]), nlast=n - 2 * t)
print("| seed | life | rounds | won | health a round: first third | middle | last | all | won in the last third |"); print("|---|---|---|---|---|---|---|---|---|"); T = {}
for s in seeds:
    for tag, sd in (("newborn", s), ("kept", s), ("second", s + 100), ("newborn2", s + 100)):
        v = life(tag, sd); T[(s, tag)] = v
        if v: print(f"| {s} | {tag} | {v['n']} | {v['won']} | {v['first']:+.1f} | {v['mid']:+.1f} | {v['last']:+.1f} | {v['all']:+.1f} | {v['wonlast']} of {v['nlast']} |")
if len(seeds) < 3: sys.exit(0)
def rule(name, d, what):
    if len(d) < len(seeds): print(f"VERDICT INCONCLUSIVE skill-fight-bot {name}: lives missing"); return
    v = "BETTER" if sum(x >= 30 for x in d) >= 2 and min(d) >= 0 else "WORSE" if sum(x <= -30 for x in d) >= 2 and max(d) <= 0 else "NOT-SHOWN"
    print(f"VERDICT {v} skill-fight-bot {name} ({what}; 30 or more in two seeds of three, none under): " + " ".join(f"{x:+.1f}" for x in d))
ok = lambda *tags: [s for s in seeds if all(T[(s, t)] for t in tags)]
rule("a: learns within a fight", [T[(s, "newborn")]["last"] - T[(s, "newborn")]["first"] for s in ok("newborn")], "a newborn's last third less its first third")
rule("b: the mind carried from another bot", [T[(s, "kept")]["first"] - T[(s, "newborn")]["first"] for s in ok("kept", "newborn")], "kept against newborn, first third")
rule("c: a second life against the same bot", [T[(s, "second")]["first"] - T[(s, "newborn2")]["first"] for s in ok("second", "newborn2")], "second against newborn2, first third")
L = [T[(s, "second")] for s in ok("second")]
if len(L) < len(seeds): print("VERDICT INCONCLUSIVE skill-fight-bot d: lives missing")
else:
    w = sum(v["all"] > 0 and v["won"] * 2 >= v["n"] for v in L); c = sum(v["all"] >= -50 for v in L)
    print(f"VERDICT {'WINS' if w >= 2 else 'CLOSE' if c >= 2 else 'LOSES'} skill-fight-bot d: the second life against {opp} (WINS: health a round over 0 and half the rounds won, in two seeds of three; CLOSE: -50 or over in two): " + " ".join(f"{v['all']:+.1f} ({v['won']} of {v['n']})" for v in L))
# the rule skill-fight-winner (section 23.5): a fight is WON by its last third (health a round over 0 and half its rounds won), in two seeds of three
for tag in ("kept", "newborn", "second"):
    L = [T[(s, tag)] for s in ok(tag)]
    if len(L) < len(seeds): print(f"VERDICT INCONCLUSIVE skill-fight-winner {tag}: lives missing"); continue
    w = sum(v["last"] > 0 and v["wonlast"] * 2 >= v["nlast"] for v in L)
    print(f"VERDICT {'WINS' if w >= 2 else 'NOT-WON'} skill-fight-winner {tag} against {opp}, the last third (health a round, rounds won): " + " ".join(f"{v['last']:+.1f} ({v['wonlast']} of {v['nlast']})" for v in L))
