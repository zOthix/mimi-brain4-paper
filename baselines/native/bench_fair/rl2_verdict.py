#!/usr/bin/env python3
"""RL^2 verdict (pre-registered in native/findings/bench_fair.md, 'RL^2 baseline'). usage: rl2_verdict.py [results_dir]
RL^2: ho/final/rl2_c<CID>_s101..110.json (CID and action mode from rl2_choice.json, fixed by tuning), held-out ten 'eff' at 10M 30M 77M 100M 300M.
v4: the THREE independent raisings of v4_meta3's recipe, headline way (D then EVO, thaw), each the mean of life blocks 700000/710000/720000
(native/findings/brain_v4_meta5.md, run 'hold', branch playmix-brain4-meta4 65493ec7). se_v4 = sd over the 3 raisings / sqrt(3); se_rl2 over the training seeds.
RULE (77M = v4's own raising experience): d = v4 - rl2; se = sqrt(se_v4^2 + se_rl2^2); PASS d > 2 se; FAIL d < -2 se; else INCONCLUSIVE;
INCONCLUSIVE when fewer than 8 of the 10 seeds have the checkpoint (a crashed/missing seed is excluded, never 0). 30M and 300M lines are reported, not the rule.
The other action mode is printed as a table line only (it is not the entry)."""
import sys, os, json, glob, math, numpy as np
ARGS = [x for x in sys.argv[1:] if not x.startswith("--")]; R = ARGS[0] if ARGS else "native/results/bench_fair"; H = os.path.dirname(os.path.abspath(__file__))
ALG = "rl2na" if "--na" in sys.argv else "rl2"   # --na: the second RL^2 arm (previous-act input held at 0), same rule
V4 = {"v4_meta3 (seed0 400000)": (0.4385, 0.4204, 0.4584), "m3s2 (460000)": (0.3823, 0.4056, 0.4067), "m3s3 (480000)": (0.4694, 0.4519, 0.4569)}
CH = json.load(open(f"{H}/{ALG}_choice.json")); CID, MODE = CH["cid"], CH["mode"]; CK = ["10000000", "30000000", "77000000", "100000000", "300000000"]; MIN = 8
def mse(x): x = np.array(x, float); return (x.mean(), x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan"), len(x))
rows = {m: {k: [] for k in CK} for m in ("det", "sto")}; fam = {}
names = {os.path.basename(f) for d in ("ho", "ho_dup") for f in glob.glob(f"{R}/{d}/final/{ALG}_c{CID}_s*.json")}
for b in sorted(names):
    ck = {}; js = [json.load(open(f"{R}/{d}/final/{b}")) for d in ("ho", "ho_dup") if os.path.exists(f"{R}/{d}/final/{b}")]
    for j in js:   # the primary first; a duplicate of the same seed fills only checkpoints the primary lacks
        for k, v in (j.get("ckpts") or {}).items(): ck.setdefault(k, v)
    j = js[0]
    if "error" in j: print(f"NOTE seed {j['seed']} crashed after {j.get('steps_done')} steps: {j['error'][:100]}")
    elif j.get("status") != "done": print(f"NOTE seed {j['seed']} still running ({j.get('steps_done', 0) / 1e6:.0f}M; checkpoints {sorted(int(x) // 10**6 for x in ck)})")
    if j.get("nan_skips"): print(f"NOTE seed {j['seed']}: NaN guard skipped {j['nan_skips']} of {j.get('updates')} updates, first at step {j.get('first_skip_step')}")
    for k in CK:
        if k in ck:
            rows["det"][k].append(ck[k]["score"]); rows["sto"][k].append(ck[k]["sto"]["score"])
            if k == "77000000":
                for f, v in (ck[k] if MODE == "det" else ck[k]["sto"])["per_family"].items(): fam.setdefault(f, []).append(v)
v = [float(np.mean(x)) for x in V4.values()]; mv, sv, _ = mse(v)
print(f"TABLE v4 three raisings (headline way): {' '.join(f'{x:.3f}' for x in v)} -> {mv:.3f}+-{sv:.3f} (se over raisings)")
for m in ("det", "sto"): print(f"TABLE {ALG} c{CID} {m}{' (ENTRY)' if m == MODE else ' (other action mode, not the entry)'}: " + "  ".join(f"{int(k) // 10**6}M {a:.3f}+-{s:.3f} (n={n})" for k in CK if rows[m][k] for a, s, n in [mse(rows[m][k])]))
if fam: print(f"FAMILIES {ALG} 77M: " + " ".join(f"{f} {np.mean(x):.2f}" for f, x in fam.items()))
CAV = "v4: 3 raisings, settings evolved on validation; rl2 tuned on 3 validation families at 5M steps (24 configs x 3 seeds), action mode chosen there"
for k, tag in (("30000000", "reported"), ("77000000", "THE RULE"), ("300000000", "reported")):
    x = rows[MODE][k]
    if len(x) < MIN: print(f"VERDICT INCONCLUSIVE v4-vs-{ALG}@{int(k) // 10**6}M ({tag}) only {len(x)} of 10 seeds have this checkpoint (need {MIN})"); continue
    mb, sb, nb = mse(x); d = mv - mb; se = math.hypot(sv, sb); r = "PASS" if d > 2 * se else "FAIL" if d < -2 * se else "INCONCLUSIVE"
    print(f"VERDICT {r} v4-vs-{ALG}@{int(k) // 10**6}M ({tag}) v4 {mv:.3f}+-{sv:.3f} (3 raisings) {ALG} c{CID}/{MODE} {mb:.3f}+-{sb:.3f} (n={nb}) diff {d:+.3f} se {se:.3f} ({d / se:+.1f} se) | {CAV}")
