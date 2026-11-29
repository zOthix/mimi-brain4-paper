#!/usr/bin/env python3
"""Collect the numbers behind the paper's figures and tables from the primary result files.

The result files live on other branches (checked out as sibling worktrees under .claude/worktrees/).
This script reads them and writes small JSON files to figs/data/, which are committed, so that
make_figs.py rebuilds every figure from this branch alone. Each output records its source paths.

usage: python3 extract_data.py [WORKTREES_DIR]   (default: ../../../.. = .claude/worktrees)
Nothing is computed here beyond counting rounds, means and standard errors; no number is typed in.
"""
import glob, json, math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)


def commit(wt):
    try:
        b = subprocess.check_output(["git", "-C", os.path.join(WT, wt), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
        c = subprocess.check_output(["git", "-C", os.path.join(WT, wt), "rev-parse", "--short", "HEAD"], text=True).strip()
        return f"{b}@{c}"
    except Exception:
        return "unknown"


def mean(x):
    return sum(x) / len(x)


def se(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) / math.sqrt(len(x)) if len(x) > 1 else float("nan")


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


# ---------------------------------------------------------------- fights
def fight(path):
    """One fight = one .jsonl, a line a round: win (1/0/0.5), diff (health difference at the round's end)."""
    r = [json.loads(x) for x in open(path)]
    n = len(r)
    t = n // 3
    thirds = [r[:t], r[t:n - t], r[n - t:]]
    return {
        "rounds": n,
        "won": sum(v["win"] > 0 for v in r),           # as fice_stack_verdict.py counts
        "won_sum": sum(v["win"] for v in r),           # a draw counts a half (fice_third.py)
        "diff": mean([v["diff"] for v in r]),
        "third_diff": [mean([v["diff"] for v in q]) for q in thirds],
        "third_won": [sum(v["win"] > 0 for v in q) for q in thirds],
        "third_n": [len(q) for q in thirds],
        "win_by_round": [v["win"] for v in r],
    }


def series(wt, sub, bot, arm, seeds, fights=8):
    d = os.path.join(WT, wt, "native/results/fight", sub)
    out = {}
    for s in seeds:
        fs = []
        for l in range(fights):
            p = os.path.join(d, f"fresh-a-{arm}-{bot}-s{s + 100 * l}.jsonl")
            if not os.path.exists(p):
                fs = None
                break
            if os.path.getsize(p) == 0:      # a fight that had not finished when the files were collected
                fs = None
                break
            f = fight(p)
            del f["win_by_round"]
            fs.append(f)
        if fs:
            out[str(s)] = fs
    return {"source": f"{wt}:native/results/fight/{sub}/fresh-a-{arm}-{bot}-s<seed+100(l-1)>.jsonl", "branch": commit(wt), "bot": bot, "arm": arm, "seeds": out}


stack = {
    # rule skill-fight-stack (brain_v4_stack.md s.3, s.9), seeds 26-28
    "stack_ERHEA_PI_tsW": series("brain4-stack", "stack-ERHEA_PI", "ERHEA_PI", "tsW", [26, 27, 28]),
    "stack_ERHEA_PI_stackW": series("brain4-stack", "stack-ERHEA_PI", "ERHEA_PI", "stackW", [26, 27, 28]),
    "stack_TeraThunder_tsW": series("brain4-stack", "stack-TeraThunder", "TeraThunder", "tsW", [26, 27, 28]),
    "stack_TeraThunder_stackW": series("brain4-stack", "stack-TeraThunder", "TeraThunder", "stackW", [26, 27, 28]),
    # rules skill-fight-sleep / skill-fight-need (brain_v4_stack.md s.8, s.11, s.12), seeds 29-30
    "sn_ERHEA_PI_stackW": series("brain4-stack", "sn-ERHEA_PI", "ERHEA_PI", "stackW", [29, 30]),
    "sn_ERHEA_PI_sleepW": series("brain4-stack", "sn-ERHEA_PI", "ERHEA_PI", "sleepW", [29, 30]),
    "sn_ERHEA_PI_needW": series("brain4-stack", "sn-ERHEA_PI", "ERHEA_PI", "needW", [29, 30]),
    "sn_TeraThunder_stackW": series("brain4-stack", "sn-TeraThunder", "TeraThunder", "stackW", [29, 30]),
    "sn_TeraThunder_sleepW": series("brain4-stack", "sn-TeraThunder", "TeraThunder", "sleepW", [29, 30]),
    "sn_TeraThunder_needW": series("brain4-stack", "sn-TeraThunder", "TeraThunder", "needW", [29, 30]),
    # learn-why v1 and v2 (brain_v4_why.md s.4, s.6)
    "why_ERHEA_PI_needWw": series("brain4-allround", "why-ERHEA_PI", "ERHEA_PI", "needWw", [29, 30]),
    "why_TeraThunder_needWw": series("brain4-allround", "why-TeraThunder", "TeraThunder", "needWw", [29, 30]),
    "whyst_TeraThunder_stackWw": series("brain4-allround", "whyst-TeraThunder", "TeraThunder", "stackWw", [26, 27, 28]),
    "why2_ERHEA_PI_needW2": series("brain4-allround", "why2-ERHEA_PI", "ERHEA_PI", "needW2", [29, 30]),
}
json.dump(stack, open(os.path.join(OUT, "fights_stack.json"), "w"), indent=1)

# Iconic, rule skill-fight-iconic (brain_v4_skill.md s.23.12), real time on a T4
ic = {"source": "brain4-skill:native/results/fight/iconic-rt/fresh-a-{newborn,second}-IconicZoning-s*.jsonl", "branch": commit("brain4-skill"), "fights": {}}
d = os.path.join(WT, "brain4-skill/native/results/fight/iconic-rt")
for s in (31, 32, 33):
    ic["fights"][f"newborn-{s}"] = fight(os.path.join(d, f"fresh-a-newborn-IconicZoning-s{s}.jsonl"))
    ic["fights"][f"second-{s}"] = fight(os.path.join(d, f"fresh-a-second-IconicZoning-s{s + 100}.jsonl"))
json.dump(ic, open(os.path.join(OUT, "fights_iconic.json"), "w"), indent=1)

# ---------------------------------------------------------------- images
img = {"source": "brain4-image:native/results/image/{shown1,c3,keep1,eval}/read*.txt", "branch": commit("brain4-image"), "reads": {}}
pat = re.compile(r"^(\S+) FEWSHOT way (\d+) shot (\d+) .* right ([\d.]+) se ([\d.]+)\s+pixel_nearest ([\d.]+) se ([\d.]+)")
for sub in ("shown1", "c3", "keep1", "eval"):
    for p in sorted(glob.glob(os.path.join(WT, "brain4-image/native/results/image", sub, "read*.txt"))):
        for line in open(p):
            m = pat.match(line)
            if m:
                img["reads"][f"{sub}/{os.path.basename(p)}:{m.group(1)}"] = {
                    "way": int(m.group(2)), "shot": int(m.group(3)), "right": float(m.group(4)), "se": float(m.group(5)),
                    "pixel_nearest": float(m.group(6)), "pixel_nearest_se": float(m.group(7))}
json.dump(img, open(os.path.join(OUT, "images.json"), "w"), indent=1)

# ---------------------------------------------------------------- unseen families
FAMS = ["harlow", "maze", "probreversal", "distract", "tool", "detour", "watermaze", "observe", "bandit4", "context"]
bench = {"families": FAMS, "baselines": {}, "v4": {}}
R = os.path.join(WT, "bench-fair/native/results/bench_fair")
bench["baseline_source"] = "bench-fair:native/results/bench_fair/{ho,ho_dup}/final/<alg>_c<cid>_s101..110.json (primary first; a duplicate fills only missing checkpoints, as final_verdict.py and rl2_verdict.py do)"
bench["baseline_branch"] = commit("bench-fair")
for alg, cid in (("ppo", 22), ("rppo", 14), ("rl2", 16), ("rl2na", 16)):
    per = {}
    skips = []
    for s in range(101, 111):
        ck = {}
        js = [json.load(open(p)) for p in (f"{R}/ho/final/{alg}_c{cid}_s{s}.json", f"{R}/ho_dup/final/{alg}_c{cid}_s{s}.json") if os.path.exists(p)]
        for j in js:
            for k, v in (j.get("ckpts") or {}).items():
                ck.setdefault(k, v)
        if js:
            skips.append({"seed": s, "nan_skips": js[0].get("nan_skips"), "updates": js[0].get("updates"), "first_skip_step": js[0].get("first_skip_step")})
        for k, v in ck.items():
            per.setdefault(k, {"score": [], "fam": {f: [] for f in FAMS}})
            per[k]["score"].append(v["score"])
            for f in FAMS:
                per[k]["fam"][f].append(v["per_family"][f])
    bench["baselines"][alg] = {"config": f"c{cid}", "nan": skips, "ckpts": {
        k: {"n": len(v["score"]), "mean": mean(v["score"]), "se": se(v["score"]), "seeds": v["score"],
            "fam": {f: mean(x) for f, x in v["fam"].items()}} for k, v in sorted(per.items(), key=lambda kv: int(kv[0]))}}

# libbrain4: three raisings (m3 = v4_meta3, m3s2, m3s3) and born0, ways dbe / d, blocks 700000-720000
# holdfm = with SIL and the failure memory (meta5 s.22); holdfm/nofm = with SIL, no store (s.21's setting); hold = neither (s.20)
bench["v4_source"] = "agent-aa6f38ba30bd45bfa:native/results/meta5/{hold,holdfm,holdfm/nofm}/<mind>_<way>_<block>.txt (lines GYM <family> ... eff se; GYMSCORE heldout)"
bench["v4_branch"] = commit("agent-aa6f38ba30bd45bfa")
for tag, sub in (("plain", "hold"), ("sil", "holdfm/nofm"), ("sil_fm", "holdfm")):
    for mind in ("m3", "m3s2", "m3s3", "born0"):
        for way in ("dbe", "d"):
            blocks = []
            fam = {f: [] for f in FAMS}
            for b in (700000, 710000, 720000):
                p = os.path.join(WT, "agent-aa6f38ba30bd45bfa/native/results/meta5", sub, f"{mind}_{way}_{b}.txt")
                if not os.path.exists(p):
                    continue
                for line in open(p):
                    w = line.split()
                    if w[:1] == ["GYM"] and len(w) >= 12 and w[1] in fam:
                        fam[w[1]].append(float(w[10]))
                    if w[:1] == ["GYMSCORE"]:
                        blocks.append(float(w[w.index("heldout") + 1]))
            if len(blocks) == 3:
                bench["v4"][f"{tag}/{mind}/{way}"] = {"blocks": blocks, "mean": mean(blocks), "fam": {f: mean(x) for f, x in fam.items() if x}}
for tag in ("plain", "sil", "sil_fm"):
    for way in ("dbe", "d"):
        v = [bench["v4"][f"{tag}/{m}/{way}"]["mean"] for m in ("m3", "m3s2", "m3s3") if f"{tag}/{m}/{way}" in bench["v4"]]
        if len(v) == 3:
            bench["v4"][f"{tag}/three/{way}"] = {"raisings": v, "mean": mean(v), "sd": sd(v), "se": se(v)}
# E1 (rule paper-e1): ten raisings, way dbe, fm (= sil_fm) and nofm, fresh blocks 8710000-8730000 and benchmark blocks 700000-720000
E1 = ("m3", "born0", "m3s2", "m3s3", "r1", "r2", "r3", "r4", "r5", "r6")
bench["e1_source"] = "paper-e1:native/results/paper/e1/{fm,nofm}/<mind>_dbe_<block>.txt (verdict native/results/paper/e1/VERDICT.txt)"
bench["e1_branch"] = commit("paper-e1")
for arm in ("fm", "nofm"):
    for bname, blks in (("fresh", (8710000, 8720000, 8730000)), ("bench", (700000, 710000, 720000))):
        per = {}
        for mind in E1:
            blocks, fam = [], {f: [] for f in FAMS}
            for b in blks:
                p = os.path.join(WT, "paper-e1/native/results/paper/e1", arm, f"{mind}_dbe_{b}.txt")
                if not os.path.exists(p):
                    continue
                for line in open(p):
                    w = line.split()
                    if w[:1] == ["GYM"] and len(w) >= 12 and w[1] in fam:
                        fam[w[1]].append(float(w[10]))
                    if w[:1] == ["GYMSCORE"]:
                        blocks.append(float(w[w.index("heldout") + 1]))
            if len(blocks) == 3:
                per[mind] = {"blocks": blocks, "mean": mean(blocks), "fam": {f: mean(x) for f, x in fam.items() if x}}
        if len(per) == len(E1):
            v = [per[m]["mean"] for m in E1]
            bench["v4"][f"e1_{arm}/ten/{bname}"] = {"minds": list(E1), "raisings": v, "mean": mean(v), "sd": sd(v), "se": se(v),
                                                    "fam": {f: [per[m]["fam"][f] for m in E1] for f in FAMS}}
json.dump(bench, open(os.path.join(OUT, "bench.json"), "w"), indent=1)
print("wrote", sorted(os.listdir(OUT)))
