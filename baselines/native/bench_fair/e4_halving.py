#!/usr/bin/env python3
"""Paper E4(a): successive halving to the full budget (rule in ~/brain-grants/paper/review-2026-11-25/p0-runplan.md, section E4; this script
was written and committed on branch paper-e34 BEFORE any rung-2 run was sent). usage (worktree root):
    e4_halving.py rung2 [--write]   rung 1 -> the 6 configs per algorithm that go to rung 2
    e4_halving.py rung3 [--write]   rung 2 -> the 2 configs per algorithm that go to rung 3 (needs all 18 rung-2 runs of that algorithm)
    e4_halving.py final [--write]   rung 3 -> the winner per algorithm (needs all 6 rung-3 runs of that algorithm)
--write stores paper/e4a/<stage>.json; nothing is written while a rung is incomplete (a missing run would count as 0).

Algorithms: ppo, rppo (sb3 PPO / RecurrentPPO) and rl2na (RL2 with the previous-act input held at 0: the arm the paper quotes).
Every rung: tune mode of ho_run.py (train on the 7 tuning families, score on the 3 validation families cuereward/match/gonogo, lives 500000+,
32 lives x 12,000 thoughts), tuning seeds 1, 2, 3. A run's score is Brain Gym 'eff' at the rung's budget; a crashed or missing run scores 0.
  rung 1 = the existing 24 configs x 3 seeds at 5M (reused, no rerun): native/results/bench_fair/ho/tune/<alg>_c<cid>_s<seed>.json.
  rung 2 = the top 6 at 20M:  native/results/bench_fair/paper/e4a/r2/tune/   (ho_run.py ALG CID SEED tune 20e6)
  rung 3 = the top 2 at 77M:  native/results/bench_fair/paper/e4a/r3/tune/   (ho_run.py ALG CID SEED tune 77e6, checkpoint at 20M too)
Ranking at every rung: per config the MEAN over the 3 seeds; ties go to the smaller standard error, then the lower config id.
  ppo, rppo: deterministic acts (their only mode), as in bench_fair.md's selection rule.
  rl2na: the scored unit is (config, action mode) with mode det or sto (sampled acts), as rl2_rank.py; a config's rank uses its better mode,
         and the winner is the (config, mode) with the highest 77M mean.
  rl2na rung 1 (stated here because rl2na has no 24-config grid of its own): a config's 5M score is rl2na's own 5M result where one exists
         (c0 and c16, native/results/bench_fair/ho_rl2abl/tune, the runs that chose rl2na's config) and otherwise the rl2 grid's 5M result
         (same config, previous-act input fed back), with the rl2 rule's exclusion (any seed's log_std above 0.6 at 5M). From rung 2 on
         every run is rl2na. This is the only place where the act-input arm's numbers enter.
The pick is the highest mean at the LAST rung (77M); the finals then run the winner (ho_run.py final, seeds 101-110, 77M, model saved,
scored on block 700000 and the fresh blocks 8710000 8720000 8730000)."""
import sys, os, json, math, numpy as np
R = "native/results/bench_fair"; OUT = f"{R}/paper/e4a"; SEEDS = (1, 2, 3); NC = 24; LS_MAX = 0.6
ALGS = ("ppo", "rppo", "rl2na"); TOP = {"rung2": 6, "rung3": 2, "final": 1}
BUD = {1: 5000000, 2: 20000000, 3: 77000000}; DIR = {1: f"{R}/ho/tune", 2: f"{OUT}/r2/tune", 3: f"{OUT}/r3/tune"}


def run(path, budget):
    """(ok, det, sto, max log_std) of one result file at its rung's budget; missing/crashed/short -> not ok (scores 0)."""
    j = json.load(open(path)) if os.path.exists(path) else {}
    ok = j.get("status", "done" if "final" in j else None) == "done" and int(j.get("budget", 0)) == budget and "final" in j
    if not ok: return False, 0.0, 0.0, float("nan")
    f = j["final"]; return True, float(f["score"]), float(f.get("sto", {}).get("score", 0.0)), max(j.get("log_std") or [0.0])


def table(alg, rung, cids):
    rows = []
    for c in cids:
        src, a = DIR[rung], alg
        if rung == 1 and alg == "rl2na":
            own = all(os.path.exists(f"{R}/ho_rl2abl/tune/rl2na_c{c}_s{s}.json") for s in SEEDS)
            src, a = (f"{R}/ho_rl2abl/tune", "rl2na") if own else (f"{R}/ho/tune", "rl2")
        rs = [run(f"{src}/{a}_c{c}_s{s}.json", BUD[rung]) for s in SEEDS]
        n = sum(r[0] for r in rs); ls = max([r[3] for r in rs if r[0]] or [float("nan")])
        modes = ("det", "sto") if alg == "rl2na" else ("det",)
        for m in modes:
            x = [r[1] if m == "det" else r[2] for r in rs]
            rows.append(dict(cid=c, mode=m, n=n, mean=float(np.mean(x)), se=float(np.std(x, ddof=1) / math.sqrt(len(x))), seeds=x, src=f"{src}/{a}",
                             excluded=bool(rung == 1 and alg == "rl2na" and ls > LS_MAX)))
    return rows


def rank(rows):
    ok = [r for r in rows if not r["excluded"]]
    return sorted(ok, key=lambda r: (-r["mean"], r["se"], r["cid"]))


def configs_of(stage, alg):
    if stage == "rung2": return 1, list(range(NC))
    prev = json.load(open(f"{OUT}/{'rung2' if stage == 'rung3' else 'rung3'}.json"))[alg]["next"]
    return (2 if stage == "rung3" else 3), [c["cid"] for c in prev]


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in TOP: print(__doc__); sys.exit(2)
    out, complete = {}, True
    for alg in ALGS:
        try: rung, cids = configs_of(stage, alg)
        except FileNotFoundError: print(f"{alg}: the previous stage's file is not written yet"); complete = False; continue
        rows = table(alg, rung, cids); rk = rank(rows); done = sum(r["n"] for r in rows if r["mode"] == "det")
        print(f"== {alg} rung {rung} ({BUD[rung] // 10**6}M, {len(cids)} configs, runs done {done}/{len(cids) * 3})")
        for r in rk[:12]: print(f"   c{r['cid']:<3d} {r['mode']}  {r['mean']:.4f} (se {r['se']:.4f}) n={r['n']} seeds {' '.join(f'{v:.3f}' for v in r['seeds'])}  [{r['src']}]")
        for r in rows:
            if r["excluded"] and r["mode"] == "det": print(f"   c{r['cid']} EXCLUDED (log_std drift above {LS_MAX} at 5M, rl2 rule)")
        nxt, seen = [], set()
        for r in rk:   # a config's rank = its better mode; each config once
            if r["cid"] in seen: continue
            seen.add(r["cid"]); nxt.append(dict(cid=r["cid"], mode=r["mode"], mean=r["mean"], se=r["se"]))
            if len(nxt) == TOP[stage]: break
        print(f"   -> {'WINNER' if stage == 'final' else 'next rung'}: " + ", ".join(f"c{x['cid']}/{x['mode']} {x['mean']:.4f}" for x in nxt))
        if done < len(cids) * 3: print(f"   INCOMPLETE: {len(cids) * 3 - done} runs missing (they would count as 0)"); complete = False
        out[alg] = dict(rung=rung, budget=BUD[rung], table=rows, next=nxt)
    if "--write" in sys.argv:
        if not complete: print("NOT written: a rung is incomplete"); sys.exit(1)
        os.makedirs(OUT, exist_ok=True); json.dump(out, open(f"{OUT}/{stage}.json", "w"), indent=1); print("written", f"{OUT}/{stage}.json")


if __name__ == "__main__": main()
