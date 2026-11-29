#!/usr/bin/env python3
"""Rule paper-e6 (libbrain4 paper, item E6: FightingICE seeds, ablations and machine control). Written 2026-11-26 before any life of it.
The rule in full is native/findings/paper_e6.md on branch paper-e6; this docstring is its verdict part, verbatim.

Every fight: 100 rounds, ZEN v ZEN, DareFightingICE 7.1, the game waiting for both players (input-sync), except cell d (the game's clock).
Per fight: LAST THIRD = rounds 2*(n//3)+1 .. n (rounds 67-100 of 100, 34 rounds; the paper's definition and Table 3's "of 34").
  W = rounds won in the last third (win == 1; a draw, win 0.5, is not won: bug B5), H = mean health difference a round in the last third.
Per comparison: the paired difference over seeds of W (primary) and of H (secondary), mean and 95% t interval (t_{n-1}, n seeds).
  PASS if the interval of W is above 0, FAIL if below 0, INCONCLUSIVE otherwise or if any planned seed is missing. H gets its own word,
  printed beside it (a secondary read; a disagreement with W is said, never used to change the word).
Comparisons (primary verdict lines):
  A-kept-BOT    kept - newborn, seeds 36-40 (game seed S), BOT in ERHEA_PI, PyThunder, EmcmAi  (cell a)
  A-second-BOT  second - newborn2, game seed S+100 (Table 3's "second" against a newborn on the same seed)  (cell a)
  B-BOT         library on - off, newborn, seeds 41-45, BOT in ERHEA_PI, TeraThunder  (cell b)
  C             stack - reset over fights 2-8 (per seed the mean of W over fights 2-8), seeds 31-33; stack = stackW of rule
                skill-fight-stack 31-33 (jobs 1403-1405), reset = tsW lived now  (cell c)
  D             second - newborn on the game's clock against ERHEA_PI, seeds 46-50  (cell d)
  E1, E2        PORT - PORT0 in life 1 (seed S) and life 2 (seed S+100, mind and library kept), seeds 91-95  (cell e)
Per cell (beside the comparisons): mean W and H with their t intervals; AHEAD if H's interval is above 0, BEHIND if below, LEVEL otherwise.
Also printed, no verdict: whole-fight rounds won; cell c's least-squares slope of rounds won over the 8 fights and the published pair
(first third of fights 2-8, health a round); cell d's late rates, the bot's mean and slowest frame, and each seed's machine type;
(f) 3-round matches cut from every fight (rounds 1-3, 4-6, ..., 97-99; a match is won with 2 or more of its 3 rounds won): the first match
and the share of the 11 matches inside the last third (rounds 67-99) won, per cell: a secondary read only.
usage: paper_e6_verdict.py [--a DIR] [--b DIR] [--c DIR --cref DIR] [--d DIR] [--e DIR] [--rounds N] [--seeds-a 36,..] ...
"""
import argparse, json, math, os, glob

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}
ap = argparse.ArgumentParser()
for k in "a b c cref d e".split(): ap.add_argument("--" + k)
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--seeds-a", default="36,37,38,39,40"); ap.add_argument("--seeds-b", default="41,42,43,44,45")
ap.add_argument("--seeds-c", default="31,32,33"); ap.add_argument("--seeds-d", default="46,47,48,49,50")
ap.add_argument("--seeds-e", default="91,92,93,94,95")
A = ap.parse_args(); R = A.rounds
sl = lambda s: [int(x) for x in s.split(",")]

def load(p):
    if not p or not os.path.exists(p): return None
    r = [json.loads(x) for x in open(p) if x.strip()]; r = [v for v in r if "diff" in v]
    return r if len(r) == R else None          # a fight counts only whole

def third(r):
    k = 2 * (len(r) // 3); L = r[k:]
    return dict(W=sum(v["win"] >= 1 for v in L), H=sum(v["diff"] for v in L) / len(L), nl=len(L), won=sum(v["win"] >= 1 for v in r),
                F=sum(v["diff"] for v in r[:max(len(r) // 3, 1)]) / max(len(r) // 3, 1), r=r)

def ci(x):
    n = len(x)
    if n < 2: return (float("nan"),) * 3
    m = sum(x) / n; sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1)); h = T975.get(n - 1, 1.96) * sd / math.sqrt(n)
    return m, m - h, m + h

def word(x, n_planned):
    if len(x) < n_planned: return "INCONCLUSIVE"
    m, lo, hi = ci(x)
    return "PASS" if lo > 0 else "FAIL" if hi < 0 else "INCONCLUSIVE"

def fmt(x):
    m, lo, hi = ci(x); return f"mean {m:+.2f} [{lo:+.2f}, {hi:+.2f}]" if len(x) > 1 else "n<2"

CELLS = {}   # name -> list of third() dicts, per seed (None when missing)
def cell(name, lives): CELLS[name] = lives

def compare(name, on, off, n_planned, what):
    pairs = [(a, b) for a, b in zip(on, off) if a and b]
    dW = [a["W"] - b["W"] for a, b in pairs]; dH = [a["H"] - b["H"] for a, b in pairs]
    wW, wH = word(dW, n_planned), word(dH, n_planned)
    miss = "" if len(pairs) == n_planned else f"; seeds missing: {n_planned - len(pairs)} of {n_planned}"
    print(f"  per seed dW: {' '.join(f'{v:+.1f}' for v in dW)}   dH: {' '.join(f'{v:+.1f}' for v in dH)}")
    print(f"VERDICT {wW} paper-e6 {name} ({what}): last-third rounds won {fmt(dW)}; secondary health a round {fmt(dH)} -> {wH}"
          + (" (H disagrees with W)" if wH != wW and "INCONCLUSIVE" not in (wH, wW) else "") + miss)

def matches(r):
    m = [sum(v["win"] >= 1 for v in r[i:i + 3]) >= 2 for i in range(0, 99, 3)]
    return m[0], sum(m[22:33]) / 11.0                                    # match 23 = rounds 67-69 ... match 33 = rounds 97-99

def table(rows):
    print("| cell | seed | rounds won | last third won (of 34) | last third health a round | first third health | first 3-round match | last-third matches won |")
    print("|---|---|---|---|---|---|---|---|")
    for name, s, v in rows:
        if v is None: print(f"| {name} | {s} | missing |"); continue
        f0, fl = matches(v["r"])
        print(f"| {name} | {s} | {v['won']} | {v['W']} | {v['H']:+.1f} | {v['F']:+.1f} | {'won' if f0 else 'lost'} | {fl:.2f} |")

def cellreads(names):
    for n in names:
        L = [v for v in CELLS[n] if v]; W = [v["W"] for v in L]; H = [v["H"] for v in L]
        m, lo, hi = ci(H); w = "AHEAD" if lo > 0 else "BEHIND" if hi < 0 else "LEVEL"
        fm = [matches(v["r"]) for v in L]
        print(f"CELL {n}: {len(L)} of {len(CELLS[n])} seeds; last-third won {fmt(W)} of 34; health {fmt(H)} -> {w}; "
              f"(f) first match won {sum(a for a, b in fm)} of {len(fm)}, last-third matches won {sum(b for a, b in fm) / max(len(fm), 1):.2f}")

def machine(d, tag):
    p = os.path.join(d, f"machine-{tag}.txt")
    if not os.path.exists(p): return "?"
    t = dict(l.strip().split("=", 1) for l in open(p) if "=" in l); return t.get("type", "?")

if A.a:
    S = sl(A.seeds_a); print(f"\n## cell a: Table 3 cells on fresh seeds {S} (dir {A.a})")
    for bot in ("ERHEA_PI", "PyThunder", "EmcmAi"):
        lives = {t: [third(x) if (x := load(f"{A.a}/fresh-a-{t}-{bot}-s{s + (100 if t in ('second', 'newborn2') else 0)}.jsonl")) else None for s in S]
                 for t in ("newborn", "kept", "second", "newborn2")}
        for t, L in lives.items(): cell(f"a {bot} {t}", L)
        table([(f"{bot} {t}", s + (100 if t in ("second", "newborn2") else 0), v) for t in lives for s, v in zip(S, lives[t])])
        print("  machines: " + " ".join(f"s{s}:{machine(A.a, f's{s}')}" for s in S))
        compare(f"A-kept-{bot}", lives["kept"], lives["newborn"], len(S), "kept - newborn, game seed S")
        compare(f"A-second-{bot}", lives["second"], lives["newborn2"], len(S), "second - newborn2, game seed S+100")
        cellreads([f"a {bot} {t}" for t in lives])
if A.b:
    S = sl(A.seeds_b); print(f"\n## cell b: library on / off, newborn, seeds {S} (dir {A.b})")
    for bot in ("ERHEA_PI", "TeraThunder"):
        lives = {t: [third(x) if (x := load(f"{A.b}/fresh-a-{t}-{bot}-s{s}.jsonl")) else None for s in S] for t in ("libon", "liboff")}
        for t, L in lives.items(): cell(f"b {bot} {t}", L)
        table([(f"{bot} {t}", s, v) for t in lives for s, v in zip(S, lives[t])])
        print("  machines: " + " ".join(f"s{s}:{machine(A.b, f's{s}')}" for s in S))
        compare(f"B-{bot}", lives["libon"], lives["liboff"], len(S), "library on - off")
        cellreads([f"b {bot} {t}" for t in lives])
if A.c:
    S = sl(A.seeds_c); print(f"\n## cell c: reset library (tsW, dir {A.c}) against stackW (dir {A.cref}), 8 fights, seeds {S}")
    agg = {"stackW": [], "tsW": []}
    for arm, d in (("stackW", A.cref), ("tsW", A.c)):
        for s in S:
            f = [load(f"{d}/fresh-a-{arm}-ERHEA_PI-s{s + 100 * l}.jsonl") for l in range(8)]
            if not all(f): print(f"| {arm} | {s} | fights missing: {sum(x is None for x in f)} |"); agg[arm].append(None); continue
            t = [third(x) for x in f]; won = [v["won"] for v in t]; xm = 4.5
            slope = sum((i + 1 - xm) * (w - sum(won) / 8) for i, w in enumerate(won)) / sum((i + 1 - xm) ** 2 for i in range(8))
            agg[arm].append(dict(W=sum(v["W"] for v in t[1:]) / 7, H=sum(v["H"] for v in t[1:]) / 7, F=sum(v["F"] for v in t[1:]) / 7, won=won, slope=slope))
            print(f"| {arm} | {s} | rounds won fights 1-8: {' '.join(map(str, won))} | slope {slope:+.2f} | fights 2-8 mean last third won {agg[arm][-1]['W']:.1f} of 34, health {agg[arm][-1]['H']:+.1f}, first third {agg[arm][-1]['F']:+.1f} |")
    compare("C", agg["stackW"], agg["tsW"], len(S), "stack - reset, mean over fights 2-8")
    pr = [a["F"] - b["F"] for a, b in zip(agg["stackW"], agg["tsW"]) if a and b]
    print(f"  (published pair, no verdict) first third of fights 2-8, stack - reset: {' '.join(f'{v:+.1f}' for v in pr)}")
if A.d:
    S = sl(A.seeds_d); print(f"\n## cell d: ERHEA_PI on the game's clock, seeds {S} (dir {A.d})")
    lives = {t: [third(x) if (x := load(f"{A.d}/fresh-a-{t}-ERHEA_PI-s{s + (100 if t == 'second' else 0)}.jsonl")) else None for s in S] for t in ("newborn", "second")}
    for t, L in lives.items(): cell(f"d {t}", L)
    table([(f"rt {t}", s + (100 if t == "second" else 0), v) for t in lives for s, v in zip(S, lives[t])])
    print("| seed | life | machine | late ours | late bot | bot mean ms a frame | bot slowest ms |\n|---|---|---|---|---|---|---|")
    for s in S:
        for t, sd in (("newborn", s), ("second", s + 100)):
            q = {}
            for p in (1, 2):
                f = os.path.join(A.d, f"rt-{t}-s{sd}-p{p}.json"); q[p] = json.load(open(f)) if os.path.exists(f) else None
            lr = lambda j: f"{100 * j['late'] / max(j['calls'], 1):.2f}%" if j else "none"
            print(f"| {s} | {t} | {machine(A.d, f's{s}')} | {lr(q[1])} | {lr(q[2])} | {q[2]['mean_ms']:.2f} | {q[2]['max_ms']:.0f} |" if q[2] else f"| {s} | {t} | {machine(A.d, f's{s}')} | {lr(q[1])} | none | - | - |")
    compare("D", lives["second"], lives["newborn"], len(S), "second - newborn, the game's clock")
    ok = [i for i, s in enumerate(S) if machine(A.d, f"s{s}") == "c6a.2xlarge"]
    if len(ok) < len(S):
        print(f"  seeds not on c6a.2xlarge: {[S[i] for i in range(len(S)) if i not in ok]}; the same read on c6a.2xlarge seeds only:")
        compare("D-c6a-only", [lives['second'][i] for i in ok], [lives['newborn'][i] for i in ok], len(ok), "second - newborn, c6a.2xlarge seeds only")
    cellreads(["d newborn", "d second"])
if A.e:
    S = sl(A.seeds_e); print(f"\n## cell e: PORT against PORT0, two lives, seeds {S} (dir {A.e})")
    lives = {(a, l): [third(x) if (x := load(f"{A.e}/port{a}-ERHEA_PI-s{s + 100 * (l - 1)}.jsonl")) else None for s in S] for a in ("PORT", "PORT0") for l in (1, 2)}
    for (a, l), L in lives.items(): cell(f"e {a} life{l}", L)
    table([(f"{a} life {l}", s + 100 * (l - 1), v) for (a, l) in lives for s, v in zip(S, lives[(a, l)])])
    print("  machines: " + " ".join(f"s{s}:{machine(A.e, f's{s}')}" for s in S))
    compare("E1", lives[("PORT", 1)], lives[("PORT0", 1)], len(S), "PORT - PORT0, life 1")
    compare("E2", lives[("PORT", 2)], lives[("PORT0", 2)], len(S), "PORT - PORT0, life 2 (mind and library kept)")
    cellreads([f"e {a} life{l}" for (a, l) in lives])
