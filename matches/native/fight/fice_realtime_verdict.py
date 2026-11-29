#!/usr/bin/env python3
# The rule skill-fight-realtime (native/findings/brain_v4_skill.md, 23.10). usage: fice_realtime_verdict.py DIR BOT SEEDS (comma list; second is seed + 100)
import sys, json, os
d, bot, seeds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
def rounds(tag, s):
    p = os.path.join(d, "fresh-a-%s-%s-s%d.jsonl" % (tag, bot, s)); return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def rt(tag, s, p):
    f = os.path.join(d, "rt-%s-s%d-p%d.json" % (tag, s, p))
    if not os.path.exists(f): return None
    j = json.load(open(f)); return j["late"] / max(j["calls"], 1), j
print("| seed | life | rounds won | last third: health a round | won | last 3 rounds: health a round | won | late rate ours | bot's | bot's max ms |\n|---|---|---|---|---|---|---|---|---|---|")
res = {"newborn": [], "second": []}
for s in seeds:
    for tag, sd in (("newborn", s), ("second", s + 100)):
        r = rounds(tag, sd)
        if not r: print("| %d | %s | missing |" % (s, tag)); continue
        n = len(r); k = n - max(n // 3, 1); l3 = r[k:]; e3 = r[-3:]
        d3 = sum(q["diff"] for q in l3) / len(l3); w3 = sum(q["win"] for q in l3)
        a = rt(tag, sd, 1); b = rt(tag, sd, 2)
        ok = a is not None and b is not None and a[0] <= 0.01 and b[0] <= 0.01
        print("| %d | %s | %d of %d | %+.1f | %d of %d | %+.1f | %d of 3 | %s | %s | %s |" % (s, tag, sum(q["win"] for q in r), n, d3, w3, len(l3), sum(q["diff"] for q in e3) / 3, sum(q["win"] for q in e3),
              "%.2f%%" % (100 * a[0]) if a else "none", "%.2f%%" % (100 * b[0]) if b else "none", "%.0f" % b[1]["max_ms"] if b else "-"))
        res[tag].append((d3 > 0 and w3 * 2 >= len(l3), ok))
for tag, v in res.items():
    won = sum(1 for x, ok in v if x and ok); ahead = sum(1 for x, ok in v if x); fair = sum(1 for x, ok in v if ok)
    print("VERDICT %s skill-fight-realtime %s against %s: last third ahead and half won in %d of %d seeds; of those, with both late rates at or under 1%%: %d (WINS needs 2 of 3 with the rates in); seeds with both rates in: %d" % ("WINS" if won >= 2 else "NOT-WON", tag, bot, ahead, len(v), won, fair))
