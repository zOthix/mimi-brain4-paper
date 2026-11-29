"""One PPO / RecurrentPPO run on MinAtar (default breakout) -> results/bench_fair/ma/<game>/<mode>/<alg>_c<cid>_s<seed>.json
usage: ma_run.py ALG CID SEED GAME STEPS [--mode tune|final] [--out DIR]
Same env as tools/bench/minatar_run.py (sticky 0.1, 1000-step cap, flattened state, MLP). Stores every episode (step, return) so
steps-to-threshold, final-20 and a learning-curve area can all be recomputed. auc = mean over a 5k-step grid of the 20-episode mean return."""
import sys, os, time, json, argparse, numpy as np, torch, gymnasium as gym
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from space import sample, build
from minatar import Environment
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
ap = argparse.ArgumentParser(); ap.add_argument("alg"); ap.add_argument("cid", type=int); ap.add_argument("seed", type=int); ap.add_argument("game"); ap.add_argument("steps", type=float)
ap.add_argument("--mode", default="tune"); ap.add_argument("--out", default="native/results/bench_fair/ma"); a = ap.parse_args(); torch.set_num_threads(1); MAXLEN = 1000
class MA(gym.Env):
    def __init__(s):
        s.e = Environment(a.game, sticky_action_prob=0.1); n = s.e.state_shape(); s.d = int(np.prod(n))
        s.observation_space = gym.spaces.Box(0, 1, (s.d,), np.float32); s.action_space = gym.spaces.Discrete(s.e.num_actions()); s.t = 0
    def _o(s): return s.e.state().astype(np.float32).reshape(-1)
    def reset(s, seed=None, options=None): s.e.reset(); s.t = 0; return s._o(), {}
    def step(s, ac): r, term = s.e.act(int(ac)); s.t += 1; return s._o(), float(r), bool(term), s.t >= MAXLEN and not term, {}
class Rec(BaseCallback):
    def __init__(s): super().__init__(); s.eps = []; s.ret = {}
    def _on_step(s):
        for k, (r, d) in enumerate(zip(s.locals["rewards"], s.locals["dones"])):
            s.ret[k] = s.ret.get(k, 0.0) + float(r)
            if d: s.eps.append((int(s.num_timesteps), s.ret[k])); s.ret[k] = 0.0
        return True
cfg = sample("ma", a.alg, a.cid); os.makedirs(f"{a.out}/{a.game}/{a.mode}", exist_ok=True); fn = f"{a.out}/{a.game}/{a.mode}/{a.alg}_c{a.cid}_s{a.seed}.json"; t0 = time.time()
try:
    env = DummyVecEnv([MA for _ in range(cfg["n_envs"])]); env.seed(a.seed); m = build(a.alg, cfg, env, a.seed); cb = Rec(); m.learn(int(a.steps), callback=cb)
    eps = cb.eps; xs = np.array([e[0] for e in eps]); ys = np.array([e[1] for e in eps]); grid = np.arange(5000, int(a.steps) + 1, 5000); curve = []
    for g in grid:
        k = (xs <= g).sum(); curve.append(float(ys[max(0, k - 20):k].mean()) if k else 0.0)
    res = dict(eps=eps, curve=curve, auc=float(np.mean(curve)), final20=float(ys[-20:].mean()) if len(ys) else 0.0, steps=m.num_timesteps)
except Exception as e:
    import traceback; res = dict(error=repr(e), tb=traceback.format_exc()[-800:])
json.dump(dict(alg=a.alg, cid=a.cid, seed=a.seed, game=a.game, mode=a.mode, cfg=cfg, budget=a.steps, wall=time.time() - t0, **res), open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
print(a.alg, a.cid, a.seed, a.game, "auc %.2f final20 %.2f" % (res.get("auc", -1), res.get("final20", -1)), "wall %.0f" % (time.time() - t0), res.get("error", ""), flush=True)
