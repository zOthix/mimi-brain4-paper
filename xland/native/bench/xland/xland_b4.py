"""XLand-MiniGrid (Nikulin et al. 2024, github.com/dunnolab/xland-minigrid) lived by brain v4 (libbrain4), protocol as published.

What is the benchmark's own (taken from xminigrid 0.9.3 and its training/train_meta_task.py + utils.rollout, read 2026-11-22):
  - environment: xminigrid.make(ENV) with GymAutoResetWrapper + DirectionObservationWrapper, symbolic observation
    (5x5 view of (tile, colour) ids) + a one-hot of the agent's direction; 6 discrete actions; reward 1 - 0.9 * steps / max_steps
    at the goal, else 0; max_steps = 3 * H * W (243 on 9x9).
  - a task is a ruleset from load_benchmark(BENCH); the goal and rules are NOT observed: they must be found by acting.
  - evaluation (rollout): eval_num_envs = 512 rulesets drawn by vmap(benchmark.sample_ruleset) from jax.random.key(eval_seed=42)
    split into 512 keys; each lives eval_num_episodes = 10 consecutive episodes of its ruleset (auto reset, state carried); the score
    is the reward summed over those episodes; reported: mean over the 512, median, 20th percentile.
  - the official script draws its evaluation rulesets from the SAME benchmark it trains on (no held-out split). We do both:
    `--split` names a held-out share (the paper's generalisation figures hold out rulesets); the raise never draws from it.

What is ours (an adapter only, no shaping; the generic reward rule: the world's own reward, unchanged):
  - senses: 1 (a constant), one-hot of each of the 25 cells' tile id (13) and colour id (12), the direction one-hot (4) = 630.
  - acts: one choice of 6 (cat=1, the softmax choice). The brain is told the world's reward after each act (b4_step's reward).
  - an episode's end (goal or time limit) is a b4_step with done=1; the next thought starts the next episode of the same trial.
  - a trial = one ruleset; at its start the brain's fast links are emptied (b4_fast_clear), as an RL^2 agent's hidden state is reset.

usage:
  xland_b4.py raise --env XLand-MiniGrid-R1-9x9 --bench trivial-21k --n 64 --stretch 4096 --stretches S --set "..." --save m.b4
  xland_b4.py eval  --env ... --bench ... --load m.b4 [--frozen] [--envs 512] [--episodes 10] [--seed 42] --out res.json
  xland_b4.py eval  --newborn --set "..." ...     (a newborn per trial: in-life learning only, nothing raised)
"""
import argparse, ctypes, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.environ.get("BRAIN4_LIB", os.path.join(HERE, "..", "..", "..", "native", "build", "libbrain4.so"))
NT, NC = 13, 12  # xminigrid.core.constants NUM_TILES, NUM_COLORS (checked at start)


class Spec(ctypes.Structure):
    _fields_ = [("obs_dim", ctypes.c_int), ("n_cont", ctypes.c_int), ("n_disc", ctypes.c_int), ("disc", ctypes.POINTER(ctypes.c_int))]


def lib():
    c = ctypes.CDLL(LIB); P = ctypes.c_void_p; F = ctypes.POINTER(ctypes.c_float); I = ctypes.c_int
    c.b4_create_spec.restype = P; c.b4_create_spec.argtypes = [ctypes.POINTER(Spec), ctypes.c_char_p, ctypes.c_uint32]
    c.b4_step_many.restype = None; c.b4_step_many.argtypes = [ctypes.POINTER(P), I, ctypes.POINTER(F), F, ctypes.POINTER(I)]
    c.b4_act_choice.restype = I; c.b4_act_choice.argtypes = [P, I]
    c.b4_blend.restype = None; c.b4_blend.argtypes = [ctypes.POINTER(P), I]
    c.b4_fast_clear.restype = None; c.b4_fast_clear.argtypes = [P]
    c.b4_save_path.restype = I; c.b4_save_path.argtypes = [P, ctypes.c_char_p]
    c.b4_load_path.restype = P; c.b4_load_path.argtypes = [ctypes.c_char_p]
    c.b4_load_pretrained.restype = P; c.b4_load_pretrained.argtypes = [ctypes.c_char_p]
    c.b4_retune.restype = I; c.b4_retune.argtypes = [P, ctypes.c_char_p]
    c.b4_set_explore.restype = None; c.b4_set_explore.argtypes = [P, ctypes.c_float]
    c.b4_free.restype = None; c.b4_free.argtypes = [P]
    c.b4_obs_dim.restype = I; c.b4_obs_dim.argtypes = [P]
    return c


def make_env(env_id):
    import jax, xminigrid
    from xminigrid.core import constants as K
    from xminigrid.wrappers import GymAutoResetWrapper, DirectionObservationWrapper
    assert (K.NUM_TILES, K.NUM_COLORS) == (NT, NC), (K.NUM_TILES, K.NUM_COLORS)
    env, params = xminigrid.make(env_id)
    env = DirectionObservationWrapper(GymAutoResetWrapper(env))
    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, 0)))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0)))
    return env, params, reset, step


def senses(ts, buf):
    """timesteps (vmapped) -> buf (n, 630) float32: 1, tile one-hot x25, colour one-hot x25, direction."""
    img = np.asarray(ts.observation["img"]).reshape(buf.shape[0], 25, 2)
    d = np.asarray(ts.observation["direction"])
    buf[:] = 0; buf[:, 0] = 1
    n = np.arange(buf.shape[0])[:, None]; cell = np.arange(25)[None, :]
    buf[n, 1 + cell * NT + img[:, :, 0]] = 1
    buf[n, 1 + 25 * NT + cell * NC + img[:, :, 1]] = 1
    buf[:, 1 + 25 * (NT + NC):] = d
    return buf


OBS = 1 + 25 * (NT + NC) + 4


class Lives:
    """n brains thinking together through b4_step_many (one a thread on the CPU)."""
    def __init__(s, c, brains):
        s.c, s.n = c, len(brains); s.arr = (ctypes.c_void_p * s.n)(*brains)
        s.obs = np.zeros((s.n, OBS), np.float32); s.rew = np.zeros(s.n, np.float32); s.done = np.zeros(s.n, np.int32)
        F = ctypes.POINTER(ctypes.c_float)
        s.optr = (F * s.n)(*[s.obs[i].ctypes.data_as(F) for i in range(s.n)])

    def think(s):
        """every brain one thought: its senses in s.obs, its last act's reward in s.rew, not an end"""
        s.done[:] = 0
        s.c.b4_step_many(s.arr, s.n, s.optr, s.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), s.done.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

    def end(s, mask):
        """only the brains in mask: an episode's last thought (done=1) with their last act's reward; the others do not think"""
        idx = np.where(mask)[0]; m = len(idx)
        if not m: return
        F = ctypes.POINTER(ctypes.c_float)
        arr = (ctypes.c_void_p * m)(*[s.arr[i] for i in idx]); optr = (F * m)(*[s.optr[i] for i in idx])
        rew = np.ascontiguousarray(s.rew[idx]); done = np.ones(m, np.int32)
        s.c.b4_step_many(arr, m, optr, rew.ctypes.data_as(F), done.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

    def acts(s):
        return np.fromiter((s.c.b4_act_choice(s.arr[i], 0) for i in range(s.n)), np.int32, s.n)


def live(c, lives, env_step, params, ts, steps, on_step=None):
    """Every life acts `steps` times. An episode's end gives that brain one more thought (done=1) before the next episode's first."""
    import jax.numpy as jnp
    ret = np.zeros(lives.n); eps = np.zeros(lives.n, np.int64)
    senses(ts, lives.obs); lives.rew[:] = 0; lives.think()
    for t in range(steps):
        a = lives.acts()
        ts = env_step(params, ts, jnp.asarray(a))
        r = np.asarray(ts.reward, np.float32); last = np.asarray(ts.last())
        ret += r; eps += last
        lives.rew[:] = r
        senses(ts, lives.obs)
        # an ended episode: that brain's last thought (done=1, the reward of the act that ended it; the observation given is the next
        # episode's first, which an ended thought is not asked to predict: brain4 marks it B4W_PAD). Then every brain thinks once:
        # an ended one its next episode's first thought (its reward argument ignored), the others their next thought.
        if last.any(): lives.end(last); lives.rew[last] = 0
        lives.think()
        if on_step: on_step(t)
    return ts, ret, eps


def benchmark(name, split, seed=0):
    import jax, xminigrid
    b = xminigrid.load_benchmark(name)
    if split > 0:
        b = b.shuffle(jax.random.key(seed))  # a fixed shuffle (key 0) then the split: raise on the first part only
        return b.split(1 - split)
    return b, b


def cmd_raise(a):
    import jax
    c = lib(); env, params, reset, step = make_env(a.env)
    train, held = benchmark(a.bench, a.split)
    sizes = (ctypes.c_int * 1)(6); spec = Spec(OBS, 0, 1, sizes)
    if a.load:
        brains = [c.b4_load_path(a.load.encode()) for _ in range(a.n)]
        if a.set: [c.b4_retune(b, a.set.encode()) for b in brains]
    else:
        brains = [c.b4_create_spec(ctypes.byref(spec), a.set.encode() if a.set else None, a.seed * 100003 + i) for i in range(a.n)]
    assert all(brains) and c.b4_obs_dim(brains[0]) == OBS
    lives = Lives(c, brains); c.b4_blend(lives.arr, lives.n)  # one learner from the start (as b4_gym --share)
    key = jax.random.key(a.seed); log = []; t0 = time.time(); total = 0
    for k in range(a.stretches):
        key, k1, k2 = jax.random.split(key, 3)
        rs = jax.vmap(train.sample_ruleset)(jax.random.split(k1, a.n))
        p = params.replace(ruleset=rs); ts = reset(p, jax.random.split(k2, a.n))
        for b in brains: c.b4_fast_clear(b)
        def blend(t):
            if t % a.share == a.share - 1: c.b4_blend(lives.arr, lives.n)
        ts, ret, eps = live(c, lives, step, p, ts, a.stretch, blend)
        total += a.n * a.stretch
        row = dict(stretch=k, steps=total, ret_per_ep=float(ret.sum() / max(1, eps.sum())), eps_per_life=float(eps.mean()),
                   solved_share=float((ret > 0).mean()), wall=time.time() - t0)
        log.append(row); print(json.dumps(row), flush=True)
        if a.save and (k % a.save_every == a.save_every - 1 or k == a.stretches - 1):
            c.b4_save_path(brains[0], a.save.encode())
            json.dump(dict(args=vars(a), log=log), open(a.save + ".log.json", "w"))


def cmd_eval(a):
    import jax
    c = lib(); env, params, reset, step = make_env(a.env)
    train, held = benchmark(a.bench, a.split)
    ev = held if a.split > 0 else train
    sizes = (ctypes.c_int * 1)(6); spec = Spec(OBS, 0, 1, sizes)
    # the published draw: 512 keys from key(eval_seed); ruleset and reset keys as utils/train_meta_task.py
    rkey, skey = jax.random.split(jax.random.key(a.seed))
    rs = jax.vmap(ev.sample_ruleset)(jax.random.split(rkey, a.envs)); p = params.replace(ruleset=rs)
    ts = reset(p, jax.random.split(skey, a.envs))
    t0 = time.time(); rng = np.random.default_rng(a.life_seed); nsteps = 0
    rets = np.zeros(a.envs); per_ep = np.zeros((a.envs, a.episodes)); B = a.batch
    for lo in range(0, a.envs, B):
        hi = min(a.envs, lo + B); n = hi - lo
        if a.newborn:
            brains = [c.b4_create_spec(ctypes.byref(spec), a.set.encode() if a.set else None, a.life_seed * 100003 + lo + i) for i in range(n)]
        else:
            # the raised mind, its fast links empty; --frozen: its slow weights frozen (frz=1, as an RL^2 agent's weights are at test);
            # else they go on learning at the single-life step (lr=0.0003; the raise's lr=0.003 is for a blend of many lives)
            tune = ",".join(x for x in (a.set, "frz=1" if a.frozen else "frz=0,lr=0.0003") if x)
            brains = [c.b4_load_path(a.load.encode()) for _ in range(n)]
            for b in brains:
                assert c.b4_retune(b, tune.encode()), tune
                c.b4_fast_clear(b)
        if a.greedy: [c.b4_set_explore(b, 0.0) for b in brains]
        lives = Lives(c, brains)
        sub = jax.tree_util.tree_map(lambda x: x[lo:hi], p); tsb = jax.tree_util.tree_map(lambda x: x[lo:hi], ts)
        # live until every life has ended a.episodes episodes (the published rollout stops each env at its 10th end)
        done_eps = np.zeros(n, np.int64); ret = np.zeros(n)
        import jax.numpy as jnp
        senses(tsb, lives.obs); lives.rew[:] = 0; lives.think()
        while (done_eps < a.episodes).any():
            act = rng.integers(0, 6, n).astype(np.int32) if a.random else lives.acts(); tsb = step(sub, tsb, jnp.asarray(act))
            r = np.asarray(tsb.reward, np.float32); last = np.asarray(tsb.last()); live_m = done_eps < a.episodes
            idx = np.where(live_m)[0]
            for i in idx[r[idx] != 0]: per_ep[lo + i, done_eps[i]] += r[i]
            ret += np.where(live_m, r, 0); done_eps += (last & live_m); nsteps += int(live_m.sum())
            if a.random: continue  # the random reference: no brain thinks
            lives.rew[:] = r; senses(tsb, lives.obs)
            if last.any():
                lives.end(last); lives.rew[last] = 0
                # --clear episode: an ended episode's brain loses its fast links (nothing carried by them into the next episode)
                if a.clear == "episode":
                    for i in np.where(last)[0]: c.b4_fast_clear(brains[i])
            lives.think()
            # --clear step: fast links emptied after every thought (the mind lives without them; its state and window stay)
            if a.clear == "step":
                for b in brains: c.b4_fast_clear(b)
        rets[lo:hi] = ret
        for b in brains: c.b4_free(b)
        print(f"batch {lo}-{hi} mean {ret.mean():.4f} wall {time.time() - t0:.0f}s", flush=True)
    res = dict(args=vars(a), returns_mean=float(rets.mean()), returns_se=float(rets.std(ddof=1) / np.sqrt(len(rets))),
               returns_median=float(np.median(rets)), returns_20percentile=float(np.percentile(rets, 20)),
               per_episode_mean=per_ep.mean(0).tolist(), per_life_episode=per_ep.round(6).tolist(), solved_share=float((rets > 0).mean()), env_steps=nsteps, wall=time.time() - t0)
    print(json.dumps({k: v for k, v in res.items() if k not in ("args", "per_life_episode")}))
    if a.out: json.dump(res, open(a.out, "w"))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("raise", "eval"):
        q = sp.add_parser(name)
        q.add_argument("--env", default="XLand-MiniGrid-R1-9x9"); q.add_argument("--bench", default="trivial-21k")
        q.add_argument("--split", type=float, default=0.0, help="held-out share of rulesets (raise never sees it; eval reads it)")
        q.add_argument("--set", default=""); q.add_argument("--seed", type=int, default=42 if name == "eval" else 1)
        q.add_argument("--load", default="")
    r = sp.choices["raise"]
    r.add_argument("--n", type=int, default=64); r.add_argument("--stretch", type=int, default=4096)
    r.add_argument("--stretches", type=int, default=10); r.add_argument("--share", type=int, default=4)
    r.add_argument("--save", default=""); r.add_argument("--save-every", type=int, default=5)
    e = sp.choices["eval"]
    e.add_argument("--envs", type=int, default=512); e.add_argument("--episodes", type=int, default=10)
    e.add_argument("--batch", type=int, default=128); e.add_argument("--frozen", action="store_true")
    e.add_argument("--newborn", action="store_true"); e.add_argument("--life-seed", type=int, default=7)
    e.add_argument("--random", action="store_true", help="uniform random acts (a reference; brains still think)")
    e.add_argument("--clear", choices=("none", "episode", "step"), default="none", help="a read only: empty the fast links at each episode end or after every thought")
    e.add_argument("--greedy", action="store_true"); e.add_argument("--out", default="")
    a = ap.parse_args()
    (cmd_raise if a.cmd == "raise" else cmd_eval)(a)


if __name__ == "__main__":
    main()
