"""One PPO / RecurrentPPO run on Brain Gym families -> results/bench_fair/ho/<mode>/<alg>_c<cid>_s<seed>.json
usage: ho_run.py ALG CID SEED MODE STEPS [--out DIR] [--ckpt 10e6,30e6,...]
MODE tune : train on TRAIN7 (3000-thought lives, a fresh family+problem per life), evaluate on VAL3 (training families that are NOT in TRAIN7; lives seeds 500000+)
MODE final: train on all 10 training families (what v4_meta saw), evaluate on the 10 HELD-OUT families (lives seeds 700000+, same as v4's table)
Score = Brain Gym's own 'eff' (0..1), mean over 32 lives, 12000 thoughts a life, deterministic actions. See tools/bench/fair_protocol.md."""
import sys, os, time, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from space import sample, build
from gymbandit import GymLife, RL2Life, RL2NoActLife, with_fmem
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
TRAIN10 = "bandit reversal delay memory sequence nav forage cuereward match gonogo".split()
VAL3 = "cuereward match gonogo".split(); TRAIN7 = [f for f in TRAIN10 if f not in VAL3]
HELD10 = "harlow maze probreversal distract tool detour watermaze observe bandit4 context".split()
ap = argparse.ArgumentParser(); ap.add_argument("alg"); ap.add_argument("cid", type=int); ap.add_argument("seed", type=int); ap.add_argument("mode"); ap.add_argument("steps", type=float)
ap.add_argument("--out", default="native/results/bench_fair/ho"); ap.add_argument("--ckpt", default=""); ap.add_argument("--n_eval", type=int, default=32); ap.add_argument("--life", type=int, default=12000)
ap.add_argument("--subproc", type=int, default=0)
# Paper E3/E4 flags (added 2026-11-26 on branch paper-e34; all OFF by default, so a run without them keeps its bits):
#  --blocks B1,B2,..  at every checkpoint also score the eval families on these extra life blocks (life i of block B seeded B+i; 32 lives x 12,000
#                     thoughts, deterministic acts and, for rl2/rl2na, sampled acts too, exactly as the main block). Stored in ckpts[k]["blocks"][B].
#                     The RNG state (torch, numpy, random) is saved before and restored after, so training goes on as without the flag.
#  --save_model 1     save the model (SB3 .zip) at every checkpoint: <out>/<mode>/models/<alg>_c<cid>_s<seed>_<M>M.zip
#  --fmem SETTINGS    the failure memory (fmem.py = brain4_fmem.h) between the learner's act and the task, in training and scoring;
#                     SETTINGS on top of the paper's recipe (fmem.recipe(): pos=0,keep=1,slots=65536,k=1.5, skip 6,7), e.g. "k=0.5"; "1" = the recipe
#  --logstd_clamp LO,HI  PPO only (paper E4c): after every update clamp the state-independent log_std to [LO, HI] (e.g. -5,1)
#  --score_model ZIP --fams A,B,..  (paper E2, 2026-11-26) no training: load the SB3 model ZIP (saved by --save_model; alg ppo -> PPO, rppo/rl2/rl2na -> RecurrentPPO), score it on the
#                     named families (any of native/gym GYM_FAMS, e.g. the 8 blind ones) on each --blocks block (default: the mode's own block, 700000 final / 500000 tune),
#                     write <out>/<mode>/score_<zip name>.json and exit. --fmem as at training. Nothing else changes.
ap.add_argument("--score_model", default=""); ap.add_argument("--fams", default="")
ap.add_argument("--blocks", default=""); ap.add_argument("--save_model", type=int, default=0); ap.add_argument("--fmem", default=""); ap.add_argument("--logstd_clamp", default="")
# Paper advised run R1 (2026-11-28, paper worker #11): --sample 1 also lives every scored block with SAMPLED acts for ppo/rppo (the 'sto' read rl2/rl2na
# already have; torch seeded a.seed*7+1 as for rl2, AFTER the deterministic read, so the det read is unchanged). Default 0 = old bits.
ap.add_argument("--sample", type=int, default=0)
# Paper advised run R2 (2026-11-28, paper worker #11): --fast SETTINGS puts the plastic pathway (fastmap.py: a 24x3 linear map from the senses
# to the acts, zero each life, learned in life by REINFORCE + Adam on the felt reward) between the learner's act and the task, in training AND
# scoring, e.g. "eta=0.0025,sig=0.1" ("1" = its defaults). --zero_learner 1 (with --score_model none): the learner sends 0, the pathway alone acts.
ap.add_argument("--fast", default=""); ap.add_argument("--zero_learner", type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(1)
tune = a.mode == "tune"; TR = TRAIN7 if tune else TRAIN10 + ["pairs"] * 3;  # final: v4_meta3's exact training set (ten training families and pairs weighted 3), on the meta4 gym
EV = VAL3 if tune else HELD10; EB = 500000 if tune else 700000
cfg = sample("ho", a.alg, a.cid)
Life = {"rl2": RL2Life, "rl2na": RL2NoActLife}.get(a.alg, GymLife)   # rl2: RecurrentPPO on the RL^2 inputs (previous act, reward, trial-end flag); see gymbandit.RL2Life
FMEM = None
if a.fmem:
    import fmem as _fm; FMEM = _fm.recipe()
    if a.fmem != "1": _fm.parse(FMEM, a.fmem)
    Life = with_fmem(Life, FMEM)
FAST = None
if a.fast:
    import fastmap as _fa; FAST = _fa.parse(a.fast); Life = _fa.with_fast(Life, FAST)
BLOCKS = [int(float(x)) for x in a.blocks.split(",") if x]; LSC = [float(x) for x in a.logstd_clamp.split(",") if x]
def evaluate(model, fams, det=True, base=None):
    out = {}; EB_ = EB if base is None else base
    for fam in fams:
        envs = [Life(fam=fam, life=a.life) for _ in range(a.n_eval)]; obs = np.array([e.reset(seed=EB_ + i - 7919)[0] for i, e in enumerate(envs)])
        st = None; start = np.ones((a.n_eval,), bool)
        for t in range(a.life):
            act, st = model.predict(obs, state=st, episode_start=start, deterministic=det); start[:] = False
            for i, e in enumerate(envs): obs[i] = e.step(act[i])[0]
        out[fam] = [e.result()["eff"] for e in envs]
    return out
def summ(ev): per = {f: float(np.mean(v)) for f, v in ev.items()}; return dict(per_family=per, score=float(np.mean(list(per.values()))), lives=ev)
def score(model, fams, base=None):
    """'score' = deterministic actions (as every baseline). rl2 only: the same lives are also lived with SAMPLED actions ('sto': an RL^2 policy
    explores within a life by sampling); which of the two is the entry is fixed by tuning on the validation families, never on the held-out ten."""
    r = summ(evaluate(model, fams, base=base))
    if a.alg in ("rl2", "rl2na") or (a.sample and a.alg in ("ppo", "rppo")): torch.manual_seed(a.seed * 7 + 1); r["sto"] = summ(evaluate(model, fams, det=False, base=base))
    return r
def score_blocks(model, fams):
    """--blocks: the extra life blocks, with the RNG states put back afterwards (training then goes on exactly as without the flag)."""
    import random; st = (torch.get_rng_state(), np.random.get_state(), random.getstate()); out = {}
    try:
        for b in BLOCKS: out[str(b)] = score(model, fams, base=b)
    finally: torch.set_rng_state(st[0]); np.random.set_state(st[1]); random.setstate(st[2])
    return out
if a.zero_learner:
    class _Zero:   # the learner that always sends 0 (R2: the plastic pathway alone); predict() as SB3's
        def predict(s, obs, state=None, episode_start=None, deterministic=True): return np.zeros((len(obs), 3), np.float32), None
    assert FAST and a.fams, "--zero_learner needs --fast and --fams"; FAMS = [x for x in a.fams.split(",") if x]; out = {}
    for b in (BLOCKS or [EB]): out[str(b)] = summ(evaluate(_Zero(), FAMS, base=b))
    os.makedirs(f"{a.out}/{a.mode}", exist_ok=True); fo = f"{a.out}/{a.mode}/zero_s{a.seed}.json"
    json.dump(dict(model="zero", fams=FAMS, life=a.life, n_eval=a.n_eval, fast=FAST, blocks=out), open(fo, "w")); print("scored", fo, {b: round(v["score"], 4) for b, v in out.items()}, flush=True); sys.exit(0)
if a.score_model:
    from stable_baselines3 import PPO
    from sb3_contrib import RecurrentPPO
    FAMS = [x for x in a.fams.split(",") if x]; assert FAMS, "--score_model needs --fams"
    mdl = (PPO if a.alg == "ppo" else RecurrentPPO).load(a.score_model, device="cpu"); out = {}
    for b in (BLOCKS or [EB]): out[str(b)] = score(mdl, FAMS, base=b)
    os.makedirs(f"{a.out}/{a.mode}", exist_ok=True); fo = f"{a.out}/{a.mode}/score_{os.path.basename(a.score_model)}.json"
    json.dump(dict(model=a.score_model, alg=a.alg, fams=FAMS, life=a.life, n_eval=a.n_eval, fmem=FMEM, **({"sample": a.sample} if a.sample else {}), **({"fast": FAST} if FAST else {}), blocks=out), open(fo, "w")); print("scored", fo, {b: (round(v["score"], 4), round(v["sto"]["score"], 4) if "sto" in v else None) for b, v in out.items()}, flush=True); sys.exit(0)
class FamEnv(Life):
    def __init__(s, k): super().__init__(fam=TR, life=3000, seed0=a.seed * 1000003 + k * 104729 + (0 if tune else 55))
# NaN GUARD (added 2026-11-17 after all ten 300M PPO c22 finals died with NaN policy outputs; hyper-parameters NOT changed).
# Standard practice, no re-tuning: before every PPO update (one train() call = n_epochs passes over one rollout) the policy parameters and the
# Adam state are copied. If the update raises a non-finite-value error, or leaves any parameter non-finite, the update is undone (parameters
# and Adam state restored to the copy, i.e. the last finite ones) and counted in 'nan_skips'; training goes on with the next rollout.
# Nothing else is altered: no gradient/log_std clamps, no learning-rate change, the update itself is untouched when it stays finite.
NAN_GUARD = ("per update: copy policy params + optimizer state; if the update raises a non-finite error or leaves a non-finite parameter, "
             "restore the copy (last finite params) and skip that update; counted in nan_skips; hyper-parameters unchanged")
GUARD = dict(nan_skips=0, updates=0, first_skip_step=None, last_skip_step=None)
def guard_nan(m):
    import copy
    raw = m.train
    def train():
        GUARD["updates"] += 1; p0 = copy.deepcopy(m.policy.state_dict()); o0 = copy.deepcopy(m.policy.optimizer.state_dict()); bad = False
        try:
            raw()
            if LSC and getattr(m.policy, "log_std", None) is not None:
                with torch.no_grad(): m.policy.log_std.clamp_(LSC[0], LSC[1])
        except ValueError as e:
            if "invalid values" not in str(e) and "nan" not in str(e).lower(): raise
            bad = True
        bad = bad or not all(bool(torch.isfinite(q).all()) for q in m.policy.parameters())
        if bad:
            m.policy.load_state_dict(p0); m.policy.optimizer.load_state_dict(o0); GUARD["nan_skips"] += 1
            GUARD["first_skip_step"] = GUARD["first_skip_step"] or int(m.num_timesteps); GUARD["last_skip_step"] = int(m.num_timesteps)
            print(f"NANGUARD skipped update {GUARD['updates']} at step {m.num_timesteps} (skips {GUARD['nan_skips']})", flush=True)
    m.train = train
os.makedirs(f"{a.out}/{a.mode}", exist_ok=True); fn = f"{a.out}/{a.mode}/{a.alg}_c{a.cid}_s{a.seed}.json"
t0 = time.time(); ck = [float(x) for x in a.ckpt.split(",") if x]; M = {}
# a rerun of the SAME run (same alg/cid/seed/mode/budget, new-format file, not done) after a preemption keeps the checkpoints the earlier attempt
# already wrote until this attempt reaches them (same seed and protocol; marked attempt_prior=True). Old-format crash files are ignored.
PRIOR = {}
try:
    o = json.load(open(fn))
    if "nan_guard" in o and o.get("status") != "done" and all(o.get(x) == y for x, y in (("alg", a.alg), ("cid", a.cid), ("seed", a.seed), ("mode", a.mode), ("budget", a.steps))):
        PRIOR = {k: dict(v, attempt_prior=True) for k, v in o.get("ckpts", {}).items()}; print("carrying checkpoints of an earlier attempt:", sorted(PRIOR), flush=True)
except Exception: pass
def logstd():
    p = M.get("m") and getattr(M["m"].policy, "log_std", None); return None if p is None else [float(x) for x in p.detach()]
def save(res):  # written after EVERY checkpoint (status running) and at the end, so a later crash keeps the earlier checkpoints
    res = dict(res); c = {str(k): v for k, v in res.get("ckpts", {}).items()}; res["ckpts"] = {**{k: v for k, v in PRIOR.items() if k not in c}, **c}
    m = M.get("m"); extra = dict(steps_done=int(m.num_timesteps) if m else 0, log_std=logstd(), nan_guard=NAN_GUARD, **GUARD)
    if BLOCKS or a.save_model or FMEM or LSC or FAST: extra.update(paper=dict(blocks=BLOCKS, save_model=a.save_model, fmem=FMEM, logstd_clamp=LSC, **({"fast": FAST, "sample": a.sample} if FAST else {})))
    json.dump(dict(alg=a.alg, cid=a.cid, seed=a.seed, mode=a.mode, cfg=cfg, budget=a.steps, train_fams=TR, eval_fams=EV, eval_base=EB, wall=time.time() - t0, **extra, **res), open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
class CB(BaseCallback):
    def __init__(s, ck): super().__init__(); s.ck = sorted(ck); s.res = {}; s.t0 = time.time()
    def _on_step(s):
        if TEST_LS and s.num_timesteps >= TEST_LS[0]:  # test hook only (env BF_TEST_LOGSTD=step,value): force log_std to provoke the overflow
            with torch.no_grad(): s.model.policy.log_std.fill_(TEST_LS[1])
            TEST_LS.clear()
        while s.ck and s.num_timesteps >= s.ck[0]:
            k = s.ck.pop(0); t = time.time(); s.res[int(k)] = score(s.model, EV)
            if BLOCKS: s.res[int(k)]["blocks"] = score_blocks(s.model, EV)
            if a.save_model: os.makedirs(f"{a.out}/{a.mode}/models", exist_ok=True); s.model.save(f"{a.out}/{a.mode}/models/{a.alg}_c{a.cid}_s{a.seed}_{k / 1e6:g}M.zip")
            s.res[int(k)].update(steps=s.num_timesteps, eval_s=time.time() - t, train_s=t - s.t0 - sum(r["eval_s"] for r in s.res.values() if r is not s.res[int(k)]), log_std=logstd(), nan_skips=GUARD["nan_skips"])
            save(dict(status="running", ckpts=s.res)); print(f"CKPT {int(k)//10**6}M score {s.res[int(k)]['score']:.4f} steps {s.num_timesteps} wall {time.time() - t0:.0f} nan_skips {GUARD['nan_skips']} log_std {logstd()}", flush=True)
        return True
TEST_LS = [float(x) for x in os.environ.get("BF_TEST_LOGSTD", "").split(",") if x]
cb = CB(ck)
try:
    mk = [(lambda k=k: FamEnv(k)) for k in range(cfg["n_envs"])]
    env = SubprocVecEnv(mk) if a.subproc else DummyVecEnv(mk)
    m = build(a.alg, cfg, env, a.seed); M["m"] = m; guard_nan(m)
    m.learn(int(a.steps), callback=cb); train_s = time.time() - t0
    t1 = time.time(); fin = score(m, EV); res = dict(status="done", final=fin, ckpts=cb.res, steps=m.num_timesteps, train_s=train_s, eval_s=time.time() - t1)
except Exception as e:
    import traceback; res = dict(status="crashed", error=repr(e), tb=traceback.format_exc()[-800:], ckpts=cb.res)
save(res)
print(a.alg, a.cid, a.seed, a.mode, "score", res.get("final", {}).get("score"), "wall %.0f" % (time.time() - t0), "nan_skips", GUARD["nan_skips"], "of", GUARD["updates"], res.get("error", ""), flush=True)
