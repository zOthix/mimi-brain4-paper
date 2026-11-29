#!/usr/bin/env python3
"""Rule paper-e8 verdict (native/findings/paper_e8.md). usage: paper-e8-verdict.py [ROOT=native/results/paper/e8]
Reads ROOT/i1..i3/read.txt (ours) and ROOT/proto/pn_s1..3_14.json (protonet at 14 x 14), ROOT/proto/pn_s1_28.json (sanity). Prints per-cell tables and one VERDICT line."""
import sys, json, os, math, re
root = sys.argv[1] if len(sys.argv) > 1 else "native/results/paper/e8"; T2 = 4.302653; cells = ["5_1", "5_5", "20_1", "20_5"]
def stats(ms, ses):  # ms: per-init (or per-seed) means, ses: their problem se
    n = len(ms); m = sum(ms) / n; sd = math.sqrt(sum((x - m) ** 2 for x in ms) / (n - 1)) if n > 1 else float("nan")
    return m, sd, T2 * sd / math.sqrt(n), 1.96 * math.sqrt(sum(s * s for s in ses)) / n  # mean, sd, half-width over inits (t_2), half-width over problems (1.96 se of the average)
ours = {c: ([], []) for c in cells}; lake = ([], []); inits = 0
for i in (1, 2, 3):
    p = f"{root}/i{i}/read.txt"
    if not os.path.exists(p): continue
    inits += 1
    for l in open(p):
        t = l.split(" ", 1)[0]; mm = re.search(r"right ([0-9.]+) se ([0-9.]+)", l)
        if not mm: continue
        r, se = float(mm.group(1)), float(mm.group(2))
        if t.startswith("vin_"): ours[t[4:]][0].append(r); ours[t[4:]][1].append(se)
        if t == "lake_20_1": lake[0].append(r); lake[1].append(se)
pn = {c: ([], []) for c in cells}; pns = 0
for s in (1, 2, 3):
    p = f"{root}/proto/pn_s{s}_14.json"
    if os.path.exists(p):
        pns += 1; d = json.load(open(p))
        for c in cells: pn[c][0].append(d["cells"][c]["right"]); pn[c][1].append(d["cells"][c]["se"])
sane = None; p = f"{root}/proto/pn_s1_28.json"
if os.path.exists(p): sane = json.load(open(p))["cells"]["5_1"]["right"]
print(f"inits {inits}, protonet seeds {pns}\ncell | ours mean (sd over inits; 95% t_2 +-; problems 95% +-) | protonet 14x14 same | gap")
for c in cells:
    if len(ours[c][0]) >= 2 and len(pn[c][0]) >= 2:
        a = stats(*ours[c]); b = stats(*pn[c]); w, k = c.split("_")
        print(f"{w}-way {k}-shot | {a[0]:.4f} ({a[1]:.4f}; {a[2]:.4f}; {a[3]:.4f}) | {b[0]:.4f} ({b[1]:.4f}; {b[2]:.4f}; {b[3]:.4f}) | {a[0] - b[0]:+.4f}")
if len(lake[0]) >= 1: a = stats(*lake); print(f"Lake 20 runs, 20-way 1-shot within alphabet: ours accuracy {a[0]:.4f} (error {1 - a[0]:.4f}) per init {[round(x, 4) for x in lake[0]]}")
if inits < 3 or pns < 3 or sane is None or len(ours["5_1"][0]) < 3: print(f"VERDICT INCONCLUSIVE paper-e8: incomplete (inits {inits}, protonet seeds {pns}, sanity {'yes' if sane is not None else 'no'})"); sys.exit(0)
if sane < 0.95: print(f"VERDICT INCONCLUSIVE paper-e8: protonet 28 x 28 sanity read {sane:.4f} under 0.95 (published 0.988), the baseline is suspect"); sys.exit(0)
a = stats(*ours["5_1"]); b = stats(*pn["5_1"]); lo = b[0] - max(b[2], b[3])
v = "PASS" if a[0] >= lo else "FAIL"
print(f"VERDICT {v} paper-e8: our 5-way 1-shot mean over 3 inits {a[0]:.4f} vs protonet 14x14 mean {b[0]:.4f}, its 95% CI lower end {lo:.4f} (wider of t_2 over its 3 seeds {b[2]:.4f} and problems {b[3]:.4f}); gap {a[0] - b[0]:+.4f}; protonet 28x28 sanity {sane:.4f}")
