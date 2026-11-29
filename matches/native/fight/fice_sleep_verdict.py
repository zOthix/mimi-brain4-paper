#!/usr/bin/env python3
"""The rule skill-fight-sleep (native/findings/brain_v4_stack.md). usage: fice_sleep_verdict.py DIR OPP LIVES SEED[,SEED..] [BASE ARM]
(BASE ARM: stackW sleepW; with stackW needW it is the rule skill-fight-need.) Pair: ARM less BASE (sleepW less stackW), health a round. BETTER (WORSE) against a bot: over fights 2 to LIVES the pair is over 0 (under 0) in every seed given
and its mean over the seeds is at least 20 health a round. CONSOLIDATED: the same on the mind-alone fight after the last one (alone_ARM)."""
import json, os, re, sys
D, opp, L = sys.argv[1], sys.argv[2], int(sys.argv[3]); seeds = [int(x) for x in sys.argv[4].split(",")]; BASE, ARM = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else ("stackW", "sleepW"); RULE = "skill-fight-sleep" if ARM == "sleepW" else "skill-fight-need" if ARM == "needW" else "pair-" + ARM
m = lambda q: sum(v["diff"] for v in q) / max(1, len(q))
def life(a, s):
    p = f"{D}/fresh-a-{a}-{opp}-s{s}.jsonl"; return [json.loads(x) for x in open(p)] if os.path.exists(p) else []
def word(d):
    if len(d) < len(seeds) or not d: return "NOT-READ (lives missing)"
    mean = sum(d) / len(d); return "BETTER" if all(x > 0 for x in d) and mean >= 20 else "WORSE" if all(x < 0 for x in d) and mean <= -20 else "NO-DIFFERENCE-SHOWN"
pair, alone = [], []
for S in seeds:
    R = {a: [life(a, S + 100 * l) for l in range(L)] for a in (BASE, ARM)}
    if not all(all(R[a]) for a in R): print(f"{opp} s{S}: lives missing"); continue
    byf = [m(R[ARM][l]) - m(R[BASE][l]) for l in range(L)]; d = sum(byf[1:]) / (L - 1); pair.append(d)
    f3 = [m(R[ARM][l][:len(R[ARM][l]) // 3]) - m(R[BASE][l][:len(R[BASE][l]) // 3]) for l in range(1, L)]
    sl = []
    for l in range(L):
        t = open(f"{D}/fresh-a-{ARM}-{opp}-s{S + 100 * l}.log").read() if os.path.exists(f"{D}/fresh-a-{ARM}-{opp}-s{S + 100 * l}.log") else ""; q = re.findall(r"SLEEPS (\d+) dreams (\d+)(?: kinds \d+ splits (\d+) merges (\d+) leaves (\d+))?", t); sl.append(tuple(x for x in q[-1] if x != "") if q else ("?",))
    print(f"{opp} s{S}: each arm's health a round by fight: {BASE} {' '.join('%+.0f' % m(r) for r in R[BASE])} | {ARM} {' '.join('%+.0f' % m(r) for r in R[ARM])}")
    print(f"{opp} s{S}: pair {ARM} less {BASE} by fight {' '.join('%+.0f' % x for x in byf)}; fights 2 to {L}: {d:+.0f}; on the first third of fights 2 to {L}: {sum(f3) / len(f3):+.0f}; sleeps, dreams (splits, merges, kinds in use) so far at each fight's end: {' '.join(','.join(x) for x in sl)}")
    A = {a: life("alone_" + a, S + 900) for a in R}
    if all(A.values()): alone.append(m(A[ARM]) - m(A[BASE])); print(f"{opp} s{S}: the mind alone after fight {L} ({len(A[ARM])} rounds): {BASE} {m(A[BASE]):+.0f} won {sum(v['win'] > 0 for v in A[BASE])}, {ARM} {m(A[ARM]):+.0f} won {sum(v['win'] > 0 for v in A[ARM])}; pair {alone[-1]:+.0f}")
print(f"{RULE} {opp}: with the library {word(pair)} ({' '.join('%+.0f' % x for x in pair)}); the mind alone {word(alone).replace('BETTER', 'CONSOLIDATED')} ({' '.join('%+.0f' % x for x in alone)})")
