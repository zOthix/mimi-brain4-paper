#!/usr/bin/env python3
"""Rank the RL^2 tuning grid and write the choice (rule pre-registered in native/findings/bench_fair.md, 'RL^2 baseline'). usage: rl2_rank.py [results_dir] [--write]
Per config: mean over tuning seeds 1,2,3 of the validation score (cuereward/match/gonogo, 5M steps), for deterministic actions ('det') and sampled actions ('sto').
A crashed or missing run scores 0. A config is EXCLUDED when any seed's log_std ends above 0.6 (it is drifting to the float32 overflow near 43 and would
freeze before 300M, as PPO c22 did). The entry = the (config, action mode) with the highest mean; ties to the smaller se. --write stores it in rl2_choice.json."""
import sys, os, json, math, numpy as np
R = next((x for x in sys.argv[1:] if not x.startswith("--")), "native/results/bench_fair"); NC, SEEDS, LS_MAX = 24, (1, 2, 3), 0.6
# --na: arm rl2na (previous-act input held at 0; added after the rl2 grid, before any final). Its candidates are ONLY c0 and c16 (c0 = the
# diagnostic that found the collapse, c16 = the rl2 grid's choice), results in ho_rl2abl/tune; same rule otherwise. Choice -> rl2na_choice.json.
NA = "--na" in sys.argv; ALG, TD, CIDS = ("rl2na", "ho_rl2abl/tune", (0, 16)) if NA else ("rl2", "ho/tune", tuple(range(NC)))
rows = []
for c in CIDS:
    det, sto, ls, n, wall = [], [], [], 0, []
    for s in SEEDS:
        f = f"{R}/{TD}/{ALG}_c{c}_s{s}.json"; j = json.load(open(f)) if os.path.exists(f) else {}
        ok = j.get("status") == "done" and int(j.get("budget", 0)) == 5000000; n += ok
        det.append(j["final"]["score"] if ok else 0.0); sto.append(j["final"]["sto"]["score"] if ok else 0.0)
        if ok: ls.append(max(j.get("log_std") or [0])); wall.append(j["train_s"])
    se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x)))
    rows.append(dict(cid=c, n=n, det=float(np.mean(det)), det_se=se(det), sto=float(np.mean(sto)), sto_se=se(sto), ls=max(ls) if ls else float("nan"), s_per_M=float(np.mean(wall)) / 5 if wall else float("nan")))
print("cid  n  det(se)        sto(se)        max log_std  train s/M   note")
for r in rows: print(f"{r['cid']:3d} {r['n']:2d}  {r['det']:.3f}({r['det_se']:.3f})  {r['sto']:.3f}({r['sto_se']:.3f})  {r['ls']:8.2f}  {r['s_per_M']:8.0f}   {'EXCLUDED log_std' if r['ls'] > LS_MAX else ''}{' INCOMPLETE' if r['n'] < 3 else ''}")
cand = sorted(((r[m], -r[m + "_se"], r["cid"], m) for r in rows if not r["ls"] > LS_MAX for m in ("det", "sto")), reverse=True)
print("top:", [(c, m, round(v, 3)) for v, _, c, m in cand[:6]])
done = sum(r["n"] for r in rows); v, _, c, m = cand[0]
print(f"CHOICE {ALG} c{c} mode {m} score {v:.3f}; config 0: det {rows[0]['det']:.3f} sto {rows[0]['sto']:.3f}; runs done {done}/{len(CIDS) * len(SEEDS)}")
if "--write" in sys.argv:
    if done < len(CIDS) * len(SEEDS): print("NOT written: grid incomplete (missing runs would count as 0)"); sys.exit(1)
    json.dump(dict(cid=c, mode=m, score=v, table=rows), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{ALG}_choice.json"), "w"), indent=1); print("written ")
