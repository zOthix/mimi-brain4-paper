"""Public meta-RL benchmark adapter: the multi-armed bandits and random tabular MDPs of RL^2 (Duan et al. 2016, arXiv:1611.02779, Tables 1, 2),
also reported by SNAIL (Mishra et al. 2018, arXiv:1707.03141, Tables 3, 4: LSTM = RL^2, MAML, SNAIL). Plan: native/findings/bench_fair.md.
Task specs (from the papers): bandit: k Bernoulli arms, each p ~ U[0,1], n pulls, score = total reward. MDP: 10 states, 5 actions, reward
~ Normal(mean(s,a), 1) with mean ~ Normal(1,1), next-state rows ~ flat Dirichlet, episodes of 10 steps from state 0, n episodes, score = total reward.
One gymnasium episode here = one whole life (the papers' "trial": n pulls, or n episodes of 10 steps), ended as a true terminal.
  duan.py check [LIVES]                 : reference players on fresh tasks against the published columns (validates the env)
  duan.py v4 TASK N [K] [LIVES] [SET]   : brain v4 unraised (a new brain every life, no meta-training) through python/brain4.py; TASK bandit|mdp
  duan.py rl2 TASK N K STEPS SEED [CID] : our RL^2 (RecurrentPPO + previous act/reward/done, as ho_run.py alg rl2) meta-trained on fresh tasks, scored on 1000 fresh lives
      CID (paper E4b, 2026-11-26): an rl2 grid config id (space.sample("ho", "rl2", CID)); "<id>na" = the same with the previous-action one-hot
      held at 0 (the rl2na input form, reward and episode-end flag kept); "duan" = a Duan-style setting (DUAN_CFG below).
PUB holds the published numbers used for comparison (checked against the PDFs on 2026-11-17)."""
import sys, os, json, time, numpy as np, gymnasium as gym
PUB_BANDIT = {  # (n, k): Random, Gittins, TS, OTS, UCB1, eps-greedy, Greedy, RL2  (Duan et al. Table 1); SNAIL / MAML from Mishra et al. Table 3
    (10, 5): (5.0, 6.6, 5.7, 6.5, 6.7, 6.6, 6.6, 6.7), (10, 10): (5.0, 6.6, 5.5, 6.2, 6.7, 6.6, 6.6, 6.7), (10, 50): (5.1, 6.5, 5.2, 5.5, 6.6, 6.5, 6.5, 6.8),
    (100, 5): (49.9, 78.3, 74.7, 77.9, 78.0, 75.4, 74.8, 78.7), (100, 10): (49.9, 82.8, 76.7, 81.4, 82.4, 77.4, 77.1, 83.5), (100, 50): (49.8, 85.2, 64.5, 67.7, 84.3, 78.3, 78.0, 84.9),
    (500, 5): (249.8, 405.8, 402.0, 406.7, 405.8, 388.2, 380.6, 401.6), (500, 10): (249.0, 437.8, 429.5, 438.9, 437.1, 408.0, 395.0, 432.5), (500, 50): (249.6, 463.7, 427.2, 437.6, 457.6, 413.6, 402.8, 438.9)}
PUB_BANDIT_SNAIL = {(10, 5): (6.6, 6.5), (10, 10): (6.7, 6.6), (10, 50): (6.7, 6.6), (100, 5): (79.1, 67.1), (100, 10): (83.5, 70.1), (100, 50): (85.1, 70.3), (500, 5): (408.1, None), (500, 10): (432.4, None), (500, 50): (442.6, None)}  # SNAIL, MAML
PUB_MDP = {10: (100.1, 138.1, 144.1, 146.6, 150.2, 132.8, 134.8, 156.2), 25: (250.2, 408.8, 425.2, 424.1, 427.8, 377.3, 368.8, 445.7), 50: (499.7, 904.4, 930.7, 918.9, 917.8, 823.3, 769.3, 936.1),
           75: (749.9, 1417.1, 1449.2, 1427.6, 1422.6, 1293.9, 1172.9, 1428.8), 100: (999.4, 1939.5, 1973.9, 1942.1, 1935.1, 1778.2, 1578.5, 1913.7)}  # n: Random, PSRL, OPSRL, UCRL2, BEB, eps-greedy, Greedy, RL2 (Duan et al. Table 2)
PUB_MDP_NORM = {10: (0.482, 0.752, 0.563, 0.766), 25: (0.482, 0.859, 0.591, 0.862), 50: (0.481, 0.902, None, 0.908), 75: (0.482, 0.918, None, 0.930), 100: (0.481, 0.922, None, 0.941)}  # n: Random, LSTM (RL^2), MAML, SNAIL as a share of the value-iteration optimum (Mishra et al. Table 4)
class DuanBandit(gym.Env):
    def __init__(s, k=5, n=100, seed=0):
        s.k, s.n, s.r = k, n, np.random.default_rng(seed); s.observation_space = gym.spaces.Box(0, 1, (1,), np.float32); s.action_space = gym.spaces.Discrete(k)
    def reset(s, seed=None, options=None):
        if seed is not None: s.r = np.random.default_rng(seed)
        s.p = s.r.uniform(0, 1, s.k); s.t = 0; s.total = 0.0; return np.zeros(1, np.float32), {}
    def step(s, a):
        r = float(s.r.random() < s.p[int(a)]); s.t += 1; s.total += r; return np.zeros(1, np.float32), r, s.t >= s.n, False, {"ep_end": True}
class DuanMDP(gym.Env):
    S, A, T = 10, 5, 10
    def __init__(s, n=10, seed=0):
        s.n, s.r = n, np.random.default_rng(seed); s.observation_space = gym.spaces.Box(0, 1, (s.S,), np.float32); s.action_space = gym.spaces.Discrete(s.A)
    def _o(s): o = np.zeros(s.S, np.float32); o[s.s] = 1; return o
    def reset(s, seed=None, options=None):
        if seed is not None: s.r = np.random.default_rng(seed)
        s.mu = s.r.normal(1, 1, (s.S, s.A)); s.P = s.r.dirichlet(np.ones(s.S), (s.S, s.A)); s.s = 0; s.t = 0; s.total = 0.0; return s._o(), {}
    def step(s, a):
        a = int(a); r = float(s.r.normal(s.mu[s.s, a], 1)); s.t += 1; s.total += r; end = s.t % s.T == 0
        s.s = 0 if end else int(s.r.choice(s.S, p=s.P[s.s, a])); return s._o(), r, s.t >= s.n * s.T, False, {"ep_end": end}
    def optimum(s):   # value iteration over the 10-step horizon with the true parameters: the upper bound per episode (Mishra et al. normalise by it)
        V = np.zeros(s.S)
        for _ in range(s.T): V = (s.mu + s.P @ V).max(1)
        return float(V[0]) * s.n
# Paper E4(b) "Duan-style" config, fixed before its runs (2026-11-26): Duan et al. used a GRU of 256 units, TRPO, entropy bonus and very large
# batches; sb3-contrib has no GRU, so this is the same RecurrentPPO learner with an LSTM of 256 (one layer, shared), entropy 0.01 and large
# batches (32 lives in parallel x 1000 thoughts = 32,000 thoughts a rollout, 4 minibatches of 8,000), gamma 0.99, lambda 0.95 (not tuned).
DUAN_CFG = dict(lr=3e-4, n_envs=32, n_steps=1000, n_mb=4, n_epochs=4, gamma=0.99, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5,
                max_grad_norm=0.5, net="m128", act="tanh", sched="const", lstm=256, lstm_layers=1, lstm_mode="shared")
class RL2Wrap(gym.Wrapper):
    """RL^2 inputs for a discrete task: the observation, the previous action one-hot, the previous reward, the episode-end flag (zeros at a life's start)."""
    NOACT = False   # True: the previous-action one-hot held at 0 (paper E4b arm "<id>na")
    def __init__(s, env, noact=False):
        super().__init__(env); s.NOACT = noact; s.na = env.action_space.n; s.no = env.observation_space.shape[0]; s.observation_space = gym.spaces.Box(-20, 20, (s.no + s.na + 2,), np.float32)
    def reset(s, **k): o, i = s.env.reset(**k); return np.concatenate([o, np.zeros(s.na + 2, np.float32)]), i
    def step(s, a):
        o, r, te, tr, i = s.env.step(a); x = np.zeros(s.na + 2, np.float32); x[int(a)] = 0 if s.NOACT else 1; x[s.na] = r; x[s.na + 1] = float(i["ep_end"]); return np.concatenate([o, x]), r, te, tr, i
def make(task, n, k=5, seed=0): return DuanBandit(k, n, seed) if task == "bandit" else DuanMDP(n, seed)
def mse(x): x = np.asarray(x, float); return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
def play(env, pick, lives, seed0=900000):
    """pick(env, t, history-updating closure) -> action; returns the lives' totals"""
    out = []
    for i in range(lives):
        o, _ = env.reset(seed=seed0 + i); pol = pick(env, seed0 + i); done = False; r = 0.0
        while not done: a = pol(o, r); o, r, done, _, info = env.step(a)
        out.append(env.total)
    return out
def p_random(env, seed):
    g = np.random.default_rng(seed + 1); return lambda o, r: int(g.integers(env.action_space.n))
def p_thompson(env, seed):   # Thompson sampling, Beta(1,1) prior: no free parameter, so it must land on the published TS column
    g = np.random.default_rng(seed + 1); a_, b_ = np.ones(env.k), np.ones(env.k); last = [None]
    def pol(o, r):
        if last[0] is not None: a_[last[0]] += r; b_[last[0]] += 1 - r
        last[0] = int(np.argmax(g.beta(a_, b_))); return last[0]
    return pol
def check(lives=2000):
    ok = True
    for (n, k) in ((10, 5), (100, 5), (100, 10), (500, 5)):
        e = DuanBandit(k, n); pub = PUB_BANDIT[(n, k)]
        for name, p, col in (("Random", p_random, 0), ("Thompson", p_thompson, 2)):
            m, s = mse(play(e, p, lives)); sp = s * np.sqrt(lives / 1000); z = (m - pub[col]) / np.hypot(np.hypot(s, sp), 0.03); good = abs(z) < 3; ok &= good   # the published value: its own sampling error (taken as 1000 lives; not printed in the paper) and rounding to 0.1
            print(f"CHECK bandit n={n} k={k} {name}: {m:.2f} +- {s:.2f} published {pub[col]} ({z:+.1f} se) {'ok' if good else 'MISMATCH'}")
    for n in (10, 25):
        e = DuanMDP(n); tot = play(e, p_random, lives); m, s = mse(tot); opt = []
        for i in range(lives): e.reset(seed=900000 + i); opt.append(e.optimum())
        share = m / np.mean(opt); sp = s * np.sqrt(lives / 1000); z = (m - PUB_MDP[n][0]) / np.hypot(s, sp); good = abs(z) < 3; ok &= good
        print(f"CHECK mdp n={n} Random: {m:.1f} +- {s:.1f} published {PUB_MDP[n][0]} ({z:+.1f} se) {'ok' if good else 'MISMATCH'}")
        print(f"NOTE mdp n={n}: Random as a share of the value-iteration optimum {share:.3f}; Mishra et al. print {PUB_MDP_NORM[n][0]}. Their normaliser is NOT reproduced from the stated task (theirs works out to {PUB_MDP[n][0] / PUB_MDP_NORM[n][0] / n:.2f} an episode, below the {10 * (1 + 1.16296):.2f} that picking the best mean reward at each of the 10 steps already gives), so compare raw totals (Duan et al. Table 2), not shares")
    print("VERDICT", "PASS" if ok else "FAIL", "duan-env-check reference players (Random, Thompson) within 3 se of the published columns" if ok else "duan-env-check a reference player is more than 3 se off the published column")
    return ok
def run_v4(task, n, k, lives, settings):
    H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "..", "python"))
    os.environ.setdefault("BRAIN4_LIB", os.path.join(H, "..", "build", "libbrain4.so")); from brain4 import Brain
    env = make(task, n, k); no = env.observation_space.shape[0]; tot = []; t0 = time.time()
    for i in range(lives):
        o, _ = env.reset(seed=900000 + i); b = Brain(obs_dim=no + 1, choices=[env.action_space.n], settings=settings, seed=1000 + i); r = 0.0; done = False
        while not done:
            b.step([1.0] + o.tolist(), r); o, r, done, _, info = env.step(b.choice_of(0))
            if info["ep_end"] and task == "mdp" and not done: b.step([1.0] + o.tolist(), r, done=True); r = 0.0   # an episode's end inside the life
        b.step([1.0] + o.tolist(), r, done=True); b.close(); tot.append(env.total)
    m, s = mse(tot); pub = PUB_BANDIT[(n, k)] if task == "bandit" else PUB_MDP[n]
    print(f"V4-UNRAISED {task} n={n}{' k=%d' % k if task == 'bandit' else ''} settings {settings}: {m:.2f} +- {s:.2f} over {lives} lives ({time.time() - t0:.0f} s) | published Random {pub[0]} RL2 {pub[-1]} {'Gittins %s TS %s' % (pub[1], pub[2]) if task == 'bandit' else 'PSRL %s' % pub[1]}")
    return m, s
def run_rl2(task, n, k, steps, seed, cid, out=os.environ.get("DUAN_OUT", "native/results/bench_fair/duan")):
    import torch; torch.set_num_threads(1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from space import sample, build; from stable_baselines3.common.vec_env import DummyVecEnv
    cid = str(cid); na = cid.endswith("na"); base = cid[:-2] if na else cid
    cfg = dict(DUAN_CFG) if base == "duan" else sample("ho", "rl2", int(base)); L = n * (1 if task == "bandit" else 10); cfg["n_steps"] = max(L, cfg["n_steps"] // L * L)   # whole lives a rollout
    env = DummyVecEnv([(lambda j=j: RL2Wrap(make(task, n, k, seed * 100003 + j), na)) for j in range(cfg["n_envs"])]); m = build("rl2", cfg, env, seed); t0 = time.time(); m.learn(int(steps))
    res = {}
    for mode, det in (("det", True), ("sto", False)):
        N = 1000; envs = [RL2Wrap(make(task, n, k), na) for _ in range(N)]; obs = np.array([e.reset(seed=900000 + i)[0] for i, e in enumerate(envs)]); st = None; start = np.ones(N, bool)
        for t in range(L):
            act, st = m.predict(obs, state=st, episode_start=start, deterministic=det); start[:] = False
            for i, e in enumerate(envs): obs[i] = e.step(act[i])[0]
        res[mode] = mse([e.env.total for e in envs])
    pub = PUB_BANDIT[(n, k)] if task == "bandit" else PUB_MDP[n]; os.makedirs(out, exist_ok=True)
    json.dump(dict(task=task, n=n, k=k, steps=steps, seed=seed, cid=cid, cfg=cfg, res=res, wall=time.time() - t0, published_rl2=pub[-1], published_random=pub[0]), open(f"{out}/rl2_{task}_n{n}_k{k}_c{cid}_s{seed}.json", "w"))
    print(f"OUR-RL2 {task} n={n} k={k} c{cid} seed {seed} after {int(steps)} steps ({time.time() - t0:.0f} s): det {res['det'][0]:.2f} +- {res['det'][1]:.2f}  sampled {res['sto'][0]:.2f} +- {res['sto'][1]:.2f} | published RL2 {pub[-1]} Random {pub[0]}")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "check": sys.exit(0 if check(int(a[1]) if len(a) > 1 else 2000) else 1)
    elif a[0] == "v4": run_v4(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 5, int(a[4]) if len(a) > 4 else 200, a[5] if len(a) > 5 else "H=32")
    elif a[0] == "rl2": run_rl2(a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6] if len(a) > 6 else "0")
