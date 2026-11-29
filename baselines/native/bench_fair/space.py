"""Shared random-search space for PPO and RecurrentPPO. Config 0 is the ORIGINAL untuned config used in the earlier comparison
(so the grid also reports how much tuning buys); configs 1..N-1 are drawn from a generator seeded by (bench, alg, cid) only, so every shard
and every rerun sees the same grid and no config depends on a result."""
import numpy as np

NET = {"s64": [64], "m128": [128], "mm128": [128, 128], "mm256": [256, 256], "l64": [64, 64, 64]}
BASE_HO = dict(lr=3e-4, n_envs=16, n_steps=128, n_mb=2, n_epochs=4, gamma=0.99, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5,
               max_grad_norm=0.5, net="m128", act="tanh", sched="const", lstm=128, lstm_layers=1, lstm_mode="shared")
BASE_MA = dict(lr=2.5e-4, n_envs=8, n_steps=128, n_mb=4, n_epochs=4, gamma=0.99, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5,
               max_grad_norm=0.5, net="mm256", act="tanh", sched="const", lstm=64, lstm_layers=1, lstm_mode="shared")

def sample(bench, alg, cid):
    if alg == "rl2na": return sample(bench, "rl2", cid)   # RL^2 without the previous-act input: same grid as rl2
    if alg == "rl2":
        # RL^2 (bench ho only). Config 0 = the TUNED RecurrentPPO baseline's settings (rppo c14), so the grid shows what the RL^2 inputs alone buy.
        # Configs 1.. : the same space and generator as rppo with its own stream (key 3) and ONE change: the rollout length (= how far back the
        # gradient reaches through the LSTM) is drawn from 128..1024 thoughts, not 32..512, because learning within a life needs long credit.
        if cid == 0: return sample("ho", "rppo", 14)
        c = _draw(np.random.default_rng([11, 3, cid]), bench, [128, 256, 512, 1024])
        while c["n_envs"] * c["n_steps"] > 16384: c["n_envs"] //= 2   # keep one rollout <= 16k thoughts (32 x 1024 would be 5 lives a rollout)
        return c
    if cid == 0: return dict(BASE_HO if bench == "ho" else BASE_MA)
    return _draw(np.random.default_rng([{"ho": 11, "ma": 22, "hl": 33}[bench], {"ppo": 1, "rppo": 2}[alg], cid]), bench, [32, 64, 128, 256, 512])

def _draw(r, bench, NS):
    ch = lambda xs: xs[int(r.integers(len(xs)))]
    n_envs = ch([8, 16, 32]) if bench == "ho" else ch([4, 8, 16])
    return dict(lr=float(np.exp(r.uniform(np.log(3e-5), np.log(3e-3)))), n_envs=n_envs, n_steps=ch(NS),
             n_mb=ch([1, 2, 4, 8]), n_epochs=ch([3, 4, 8, 10]), gamma=ch([0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
             gae_lambda=ch([0.8, 0.9, 0.95, 0.98, 1.0]), clip=ch([0.1, 0.2, 0.3]), ent_coef=float(np.exp(r.uniform(np.log(1e-4), np.log(5e-2)))),
             vf_coef=ch([0.25, 0.5, 1.0]), max_grad_norm=ch([0.5, 1.0, 5.0]), net=ch(list(NET)), act=ch(["tanh", "relu"]), sched=ch(["const", "linear"]),
             lstm=ch([32, 64, 128, 256]), lstm_layers=ch([1, 1, 2]), lstm_mode=ch(["shared", "critic"]))

def build(alg, c, env, seed, device="cpu"):
    import torch.nn as nn
    from stable_baselines3 import PPO
    from sb3_contrib import RecurrentPPO
    bs = c["n_envs"] * c["n_steps"] // c["n_mb"]
    lr = c["lr"] if c["sched"] == "const" else (lambda p, l=c["lr"]: l * p)
    kw = dict(learning_rate=lr, n_steps=c["n_steps"], batch_size=bs, n_epochs=c["n_epochs"], gamma=c["gamma"], gae_lambda=c["gae_lambda"],
              clip_range=c["clip"], ent_coef=c["ent_coef"], vf_coef=c["vf_coef"], max_grad_norm=c["max_grad_norm"], seed=seed, device=device, verbose=0)
    pk = dict(net_arch=NET[c["net"]], activation_fn=nn.Tanh if c["act"] == "tanh" else nn.ReLU)
    if alg == "ppo": return PPO("MlpPolicy", env, policy_kwargs=pk, **kw)
    pk.update(lstm_hidden_size=c["lstm"], n_lstm_layers=c["lstm_layers"], shared_lstm=c["lstm_mode"] == "shared", enable_critic_lstm=c["lstm_mode"] != "shared")
    return RecurrentPPO("MlpLstmPolicy", env, policy_kwargs=pk, **kw)   # alg rppo and rl2 (rl2 differs in the env's inputs and in its own tuning only)
