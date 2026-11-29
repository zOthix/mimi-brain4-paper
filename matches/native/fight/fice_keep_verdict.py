#!/usr/bin/env python3
# The rule skill-fight-keep (native/findings/brain_v4_skill.md, section 22), from the round records run_keep.sh left.
# usage: fice_keep_verdict.py DIR [OPP] [SEEDS, as 14,15,16]
import json, os, sys
D = sys.argv[1]; opp = sys.argv[2] if len(sys.argv) > 2 else "MctsAiZoning"; seeds = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "14,15,16").split(",")]
def mean(x): return sum(x) / len(x) if x else float("nan")
def life(tag, s):
    p = f"{D}/fresh-a-{tag}-{opp}-s{s}.jsonl"
    if not os.path.exists(p): return None
    r = [json.loads(x) for x in open(p)]; r = [v for v in r if "diff" in v]; t = len(r) // 3
    if not r: return None
    return dict(n=len(r), first=mean([v["diff"] for v in r[:t]]), rest=mean([v["diff"] for v in r[t:]]), won1=mean([v["win"] for v in r[:t]]), thoughts0=r[0].get("skill", {}).get("thoughts"))
print("| seed | life | rounds | health a round, first third | later | won, first third |"); print("|---|---|---|---|---|---|"); T = {}
for s in seeds:
    for tag, sd in (("life1", s), ("both", s + 100), ("mind", s + 100), ("fresh", s + 100)):
        v = life(tag, sd); T[(s, tag)] = v
        if v: print(f"| {s} | {tag} | {v['n']} | {v['first']:+.1f} | {v['rest']:+.1f} | {v['won1']:.2f} |")
def pair(name, a, b):
    d = [T[(s, a)]["first"] - T[(s, b)]["first"] for s in seeds if T[(s, a)] and T[(s, b)]]
    if len(d) < len(seeds): print(f"VERDICT INCONCLUSIVE skill-fight-keep {name}: lives missing"); return
    v = "BETTER" if sum(x >= 30 for x in d) >= 2 and min(d) >= 0 else "WORSE" if sum(x <= -30 for x in d) >= 2 and max(d) <= 0 else "NOT-SHOWN"
    print(f"VERDICT {v} skill-fight-keep {name} ({a} against {b}, health a round in the first third; 30 or more in two seeds of three, none under): " + " ".join(f"{x:+.1f}" for x in d))
pair("the library carried", "both", "mind"); pair("a kept life", "both", "fresh"); pair("the mind carried", "mind", "fresh")
for s in seeds:
    b = T[(s, "both")]
    if b: print(f"check seed {s}: the kept library's thoughts at the second life's first round {b['thoughts0']} (must be over the first life's own first round)")
