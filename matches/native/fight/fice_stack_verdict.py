#!/usr/bin/env python3
"""The rule skill-fight-stack (native/findings/brain_v4_stack.md). usage: fice_stack_verdict.py DIR OPP LIVES SEED[,SEED..] ARMS...
An arm STACKS against a bot if, in 2 of 3 seeds (every seed given, if fewer), the least-squares slope of rounds won over the lives is over 0
AND the mean first third (health a round) of the last two lives is over the first life's first third."""
import json, os, sys
D, opp, L = sys.argv[1], sys.argv[2], int(sys.argv[3]); seeds = [int(x) for x in sys.argv[4].split(",")]; arms = sys.argv[5:]
m = lambda q: sum(v["diff"] for v in q) / max(1, len(q))
for a in arms:
    ok = 0; n = 0
    for S in seeds:
        R = []
        for l in range(L):
            p = f"{D}/fresh-a-{a}-{opp}-s{S + 100 * l}.jsonl"; R.append([json.loads(x) for x in open(p)] if os.path.exists(p) else [])
        if not all(R): print(f"{opp} {a} s{S}: lives missing {[l + 1 for l in range(L) if not R[l]]}"); continue
        won = [sum(v["win"] > 0 for v in r) for r in R]; f3 = [m(r[:len(r) // 3]) for r in R]; l3 = [m(r[-(len(r) // 3):]) for r in R]
        xb = (L - 1) / 2; slope = sum((i - xb) * (w - sum(won) / L) for i, w in enumerate(won)) / sum((i - xb) ** 2 for i in range(L))
        late = (f3[-1] + f3[-2]) / 2; drop = sum(f3[l] - l3[l - 1] for l in range(1, L)) / (L - 1); good = slope > 0 and late > f3[0]; ok += good; n += 1
        print(f"{opp} {a} s{S}: won {won} slope {slope:+.2f}; first thirds {' '.join('%+.0f' % x for x in f3)}; last two lives' first third {late:+.0f} against life 1's {f3[0]:+.0f}; "
              f"mean step at a fight's start (first third less the fight before's last third) {drop:+.0f}: {'yes' if good else 'no'}")
    if n: print(f"skill-fight-stack {opp} {a}: {'STACKS' if ok >= min(2, n) and n >= min(3, len(seeds)) else 'NOT-SHOWN'} ({ok} of {n} seeds)")
