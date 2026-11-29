#!/usr/bin/env python3
"""Paper E4 verdict (rule paper-e4, ~/brain-grants/paper/review-2026-11-25/p0-runplan.md section E4, written before any E4 run; this script was
committed on branch paper-e34 BEFORE the E4 finals landed). usage (worktree root): paper_e4_verdict.py

Rule paper-e4 (verbatim from the plan):
  - the baselines' final row is the halving winner;
  - "Baselines tuned with at least our effort" is claimed only if their tuning thread-h is at least ours (E11);
  - RL2 is "faithful" only as in (b) ("faithful" if one config's 5-seed mean is within 2 se of 78.7); otherwise the paper keeps "our implementation".
How this script applies it (fixed here, before the finals):
  (a) per algorithm (ppo, rppo, rl2na) the winner of e4_halving.py (paper/e4a/final.json: config and, for rl2na, action mode), its finals
      paper/e4a/final/final/<alg>_c<cid>_s101..110.json at 77M. A seed's score = the mean of the fresh blocks 8710000 8720000 8730000 (the E1
      blocks; the primary read) and, reported beside it, block 700000. Mean and se over the seeds; fewer than 8 of 10 seeds -> INCONCLUSIVE for
      that row (a crashed/missing seed is excluded, never 0). The best of the three rows at 77M on the fresh blocks is the E1 baseline
      ("E1-BASE" line), as paper-e1 says.
  (b) paper/e4b/rl2_bandit_n100_k5_c<CFG>_s1..5.json, CFG in 16 (rl2), 16na (rl2na), duan (Duan-style). THE MODE IS SAMPLED ACTS (the policy as
      trained explores by sampling; det printed beside). se = sd over the 5 seeds' means / sqrt(5). FAITHFUL if any config has
      |mean - 78.7| <= 2 se (and all 5 seeds); else "our implementation". The se of each seed's 1000-life mean is printed too.
  (c) paper/e4c/final/final/ppo_c22_s101..110.json (log_std clamped to [-5, 1] after every update), the same blocks and table; reported (no
      rule), with the NaN-guard skip counts of the old PPO c22 finals (first skip step per seed).
  Tuning effort: per algorithm the thread-h of its tuning runs = the sum of 'wall' (one thread a run) over rung 1 (5M grid: ho/tune, and for
      rl2na also its own ho_rl2abl/tune runs), rung 2 and rung 3. Ours = E11's logged v4-side tuning on the held-out ten (docs/paper/e11/
      e11_cost.txt on paper-2026-11: v4 raisings and lives 90.8 + failure-memory tuning 481.4 + self-imitation 9.3 CPU thread-h, + 7.4 GPU-h)
      = 581.5 CPU thread-h; E11 lists the D/EVO settings search as NOT logged, so ours is a LOWER bound. The claim "tuned with at least our
      effort" is allowed per algorithm only if its thread-h >= 581.5, and is then worded "at least our logged tuning effort"."""
import os, json, math, glob, numpy as np
R = "native/results/bench_fair"; P = f"{R}/paper"; FRESH = ("8710000", "8720000", "8730000"); CK = "77000000"; MIN = 8; SEEDS = range(101, 111)
OURS_THR_H = 90.8 + 481.4 + 9.3; PUB_RL2 = 78.7


def mse(x):
    x = np.asarray(x, float); return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")), len(x)


def final_rows(d, alg, cid, mode="det"):
    """per seed: (fresh-block mean, block-700000 score, per-family fresh means, nan_skips, first_skip_step) at 77M, entry mode"""
    out = {}
    for s in SEEDS:
        f = f"{d}/{alg}_c{cid}_s{s}.json"
        if not os.path.exists(f): continue
        j = json.load(open(f)); c = (j.get("ckpts") or {}).get(CK)
        if not c or "blocks" not in c or not all(b in c["blocks"] for b in FRESH): continue
        pick = (lambda r: r) if mode == "det" else (lambda r: r["sto"])
        fr = [pick(c["blocks"][b])["score"] for b in FRESH]; fam = {}
        for b in FRESH:
            for k, v in pick(c["blocks"][b])["per_family"].items(): fam.setdefault(k, []).append(v)
        out[s] = dict(fresh=float(np.mean(fr)), b700=pick(c)["score"], fam={k: float(np.mean(v)) for k, v in fam.items()},
                      skips=j.get("nan_skips", 0), first=j.get("first_skip_step"), status=j.get("status"))
    return out


def show(tag, rows):
    if not rows: print(f"TABLE {tag}: no seed has the 77M checkpoint with the fresh blocks yet"); return None
    mf, sf, n = mse([r["fresh"] for r in rows.values()]); mb, sb, _ = mse([r["b700"] for r in rows.values()])
    sk = sum(1 for r in rows.values() if r["skips"])
    print(f"TABLE {tag} 77M: fresh blocks {mf:.4f} (se {sf:.4f}, n={n}) | block 700000 {mb:.4f} (se {sb:.4f}) | seeds with NaN-guard skips {sk}")
    fams = sorted(next(iter(rows.values()))["fam"]); print(f"FAMILIES {tag} fresh: " + " ".join(f"{f} {np.mean([r['fam'][f] for r in rows.values()]):.3f}" for f in fams))
    return (mf, sf, n)


def thread_h(paths):
    w, n = 0.0, 0
    for f in paths:
        j = json.load(open(f)); w += float(j.get("wall") or (j.get("train_s", 0) + j.get("eval_s", 0))); n += 1
    return w / 3600, n


def main():
    # (a) halving winners and their finals
    ch = f"{P}/e4a/final.json"; best = None; win = {}
    if not os.path.exists(ch): print("VERDICT INCONCLUSIVE paper-e4(a): the halving is not finished (paper/e4a/final.json missing)")
    else:
        for alg, v in json.load(open(ch)).items():
            w = v["next"][0]; win[alg] = w; rows = final_rows(f"{P}/e4a/final/final", alg, w["cid"], w["mode"])
            r = show(f"E4a {alg} c{w['cid']}/{w['mode']} (halving winner, 77M validation {w['mean']:.4f})", rows)
            if r and r[2] >= MIN and (best is None or r[0] > best[1]): best = (f"{alg} c{w['cid']}/{w['mode']}", r[0], r[1], r[2])
            if not r or r[2] < MIN: print(f"VERDICT INCONCLUSIVE paper-e4(a) {alg}: {r[2] if r else 0} of 10 seeds have 77M on the fresh blocks (need {MIN})")
        n_ok = sum(1 for alg, w in win.items() if len(final_rows(f"{P}/e4a/final/final", alg, w["cid"], w["mode"])) >= MIN)
        if n_ok == len(win) and best: print(f"VERDICT DONE paper-e4(a) the baselines' final row = the halving winners; E1-BASE {best[0]} {best[1]:.4f} (se {best[2]:.4f}, n={best[3]}) on the fresh blocks at 77M")
    # tuning effort
    for alg in ("ppo", "rppo", "rl2na"):
        r1 = glob.glob(f"{R}/ho/tune/{'rl2' if alg == 'rl2na' else alg}_c*_s[123].json") + (glob.glob(f"{R}/ho_rl2abl/tune/rl2na_c*_s[123].json") if alg == "rl2na" else [])
        r23 = glob.glob(f"{P}/e4a/r2/tune/{alg}_c*_s[123].json") + glob.glob(f"{P}/e4a/r3/tune/{alg}_c*_s[123].json")
        h1, n1 = thread_h(r1); h23, n23 = thread_h(r23); tot = h1 + h23
        print(f"TUNING {alg}: rung 1 {h1:.1f} thread-h ({n1} runs) + rungs 2-3 {h23:.1f} ({n23} runs) = {tot:.1f} thread-h vs ours >= {OURS_THR_H:.1f} (E11, lower bound)"
              f" -> {'claim allowed: at least our logged tuning effort' if tot >= OURS_THR_H else 'NO claim of at least our effort'}")
    # (b) RL2 on Duan's bandit
    faithful, seen = False, 0
    for cfg in ("16", "16na", "duan"):
        fs = [f"{P}/e4b/rl2_bandit_n100_k5_c{cfg}_s{s}.json" for s in range(1, 6)]; js = [json.load(open(f)) for f in fs if os.path.exists(f)]
        if not js: print(f"TABLE E4b c{cfg}: no seed yet"); continue
        seen += 1
        for m in ("sto", "det"):
            x = [j["res"][m][0] for j in js]; mu, se, n = mse(x); within = n == 5 and abs(mu - PUB_RL2) <= 2 * se
            if m == "sto" and within: faithful = True
            print(f"TABLE E4b c{cfg} {m}{' (THE MODE)' if m == 'sto' else ''}: {mu:.2f} (se {se:.2f}, n={n}) seeds " + " ".join(f"{j['res'][m][0]:.1f}+-{j['res'][m][1]:.1f}" for j in js)
                  + f" | published RL2 {PUB_RL2}: {'within' if within else 'not within'} 2 se")
    nfull = sum(1 for cfg in ("16", "16na", "duan") if all(os.path.exists(f"{P}/e4b/rl2_bandit_n100_k5_c{cfg}_s{s}.json") for s in range(1, 6)))
    if faithful: print("VERDICT FAITHFUL paper-e4(b) our RL2 reproduces Duan et al.'s bandit n=100 k=5 (78.7) within 2 se with at least one config")
    elif nfull == 3: print("VERDICT NOT-FAITHFUL paper-e4(b) no config within 2 se of 78.7: the paper keeps 'our implementation' of RL2")
    else: print(f"VERDICT INCONCLUSIVE paper-e4(b) {nfull} of 3 configs complete")
    # (c) bounded log-std PPO c22
    show("E4c ppo c22 log_std clamped [-5,1]", final_rows(f"{P}/e4c/final/final", "ppo", 22))
    old = {}
    for d in ("ho", "ho_dup"):   # the primary first; a duplicate seed only where the primary is missing
        for f in sorted(glob.glob(f"{R}/{d}/final/ppo_c22_s1*.json")): j = json.load(open(f)); old.setdefault(j["seed"], j)
    old = [old[k] for k in sorted(old)]
    if old: print("NANGUARD old PPO c22 finals (300M): first skip at " + ", ".join(f"s{j['seed']} {j.get('first_skip_step', 0) / 1e6:.1f}M ({j.get('nan_skips')} skips)" for j in old if j.get("first_skip_step")))


if __name__ == "__main__": main()
