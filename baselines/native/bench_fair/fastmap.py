"""Paper advised run R2 (paper worker #11, 2026-11-28; rule paper-r2 in native/findings/paper_advised_runs.md, written before any R2 run):
a PLASTIC PATHWAY for the baselines, matched to the kind of in-life plasticity our agent has (its fast links: a linear map from the 24 senses
straight to the 3 act means, zero at the start of every life, moved in life by an Adam-normalised policy-gradient step on the felt reward,
no decay in the deployed ways, fdec = 0; ours has E = 4 such maps of 24 x 3, 288 weights; this baseline has one, 72).

FastMap sits between the learner's act and the task (as the failure memory does in E3, gymbandit.with_fmem):
  a = clip(u + W s + sig * eps, -1, 1)       u = the learner's act (clipped to -1..1), s = the 24 senses now, eps ~ N(0, 1)^3 (own noise:
                                             the pathway explores even when the learner's acts are deterministic)
  in-life learning, every thought, from the felt reward r of the LAST act (REINFORCE with a running-mean baseline and an eligibility trace):
  adv = r - b;  b += beta * (r - b)          beta = 0.01 (running mean of the felt reward; b = 0 at birth)
  g = -adv * e;  W -= eta * Adam(g)          Adam beta1 0.9, beta2 0.999, eps 1e-8, bias-corrected, moments zero at birth (as ours)
  e = lam * e + (eps / sig) s^T              d log pi / d mean of a Gaussian with s.d. sig, at the act taken; lam = 0.92093 (ours, way D)
W, e, b and the Adam moments are zeroed at every reset (a new life). The pathway is ON in meta-training too, so the slow learner trains with
it in the loop. Defaults: eta = 0.0025 a thought (ours, way D: lr*fast*fastF = 0.000104*32.11*2.235 = 0.00746 an update, an update every 3
thoughts), sig = 0.1. A per-life numpy generator seeded by the life's seed makes every life repeatable.
Settings string: "eta=0.0025,sig=0.1,lam=0.92093,beta=0.01"."""
import numpy as np

DEFAULT = dict(eta=0.0025, sig=0.1, lam=0.92093, beta=0.01)
def parse(s):
    c = dict(DEFAULT)
    for kv in [x for x in (s or "").split(",") if x and x != "1"]:
        k, v = kv.split("="); assert k in c, f"fastmap: unknown setting {k}"; c[k] = float(v)
    return c

class FastMap:
    NI, NO = 24, 3
    def __init__(self, cfg): self.c = cfg; self.reset(0)
    def reset(self, seed):
        self.W = np.zeros((self.NO, self.NI)); self.m = np.zeros_like(self.W); self.v = np.zeros_like(self.W); self.e = np.zeros_like(self.W)
        self.b = 0.0; self.t = 0; self.n = 0; self.rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 2027])
    def learn(self, r):
        c = self.c; adv = r - self.b; self.b += c["beta"] * (r - self.b)
        if self.t == 0 or adv == 0.0: return
        g = -adv * self.e; self.n += 1
        self.m = 0.9 * self.m + 0.1 * g; self.v = 0.999 * self.v + 0.001 * g * g
        mh = self.m / (1 - 0.9 ** self.n); vh = self.v / (1 - 0.999 ** self.n)
        self.W -= c["eta"] * mh / (np.sqrt(vh) + 1e-8)
    def act(self, s, u):
        c = self.c; s = np.asarray(s, np.float64); eps = self.rng.standard_normal(self.NO)
        a = np.clip(np.asarray(u, np.float64) + self.W @ s + c["sig"] * eps, -1, 1)
        self.e = c["lam"] * self.e + np.outer(eps / c["sig"], s); self.t += 1
        return a.astype(np.float32)

def with_fast(Life, cfg):
    """Life with the plastic pathway between the learner's act and the task (training and scoring), new every life."""
    from gymbandit import GymLife
    class FastLife(Life):
        def __init__(self, *a, **k): super().__init__(*a, **k); self.fm = FastMap(cfg); self.frew = 0.0
        def reset(self, seed=None, options=None):
            r = super().reset(seed=seed, options=options); self.fm.reset(self.n); self.frew = 0.0; return r
        def step(self, a):
            u = np.clip(np.asarray(a, np.float32).reshape(3), -1, 1); self.fm.learn(self.frew)
            out = super().step(self.fm.act(GymLife._o(self), u)); self.frew = out[1]; return out
    FastLife.__name__ = "Fast" + Life.__name__; return FastLife
