#!/usr/bin/env python3
# The rule skill-fight-continue (native/findings/brain_v4_skill.md, 23.9). usage: fice_continue_verdict.py DIR BOT SEEDS (comma list; life 2 is seed + 100)
import sys, json, os
d, bot, seeds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
def load(tag, s):
    p = os.path.join(d, "fresh-a-%s-%s-s%d.jsonl" % (tag, bot, s)); return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def thirds(r):
    n = len(r); k = n // 3; out = []
    for a, b in ((0, k), (k, 2 * k), (2 * k, n)):
        x = r[a:b]; out.append((sum(q["diff"] for q in x) / max(len(x), 1), sum(q["win"] for q in x), len(x)))
    return out
print("| seed | life | rounds | won | health a round: 1st third | middle | last | won in first third |\n|---|---|---|---|---|---|---|---|")
res = []
for s in seeds:
    for tag, sd in (("kept", s), ("cont", s + 100), ("newb", s + 100)):
        r = load(tag, sd)
        if not r: print("| %d | %s | missing |" % (s, tag)); continue
        t = thirds(r); print("| %d | %s | %d | %d | %+.1f | %+.1f | %+.1f | %d of %d |" % (s, tag, len(r), sum(q["win"] for q in r), t[0][0], t[1][0], t[2][0], t[0][1], t[0][2]))
        if tag == "cont": res.append(t[0][0] > 0 and t[0][1] * 2 >= t[0][2])
n = sum(res); print("VERDICT %s skill-fight-continue against %s: first third ahead (health a round over 0 and half its rounds won) in %d of %d seeds (WINS needs 2 of 3)" % ("WINS" if n >= 2 else "NOT-WON", bot, n, len(res)))
