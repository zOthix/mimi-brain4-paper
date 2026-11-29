"""Brain Gym family (default 'bandit') as a gymnasium env: one life = LIFE thoughts of one family, fresh problem per reset."""
import ctypes, os, numpy as np, gymnasium as gym
_l = ctypes.CDLL(os.environ.get("GYMENV_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgymenv.so")); P = ctypes.c_void_p; F = ctypes.POINTER(ctypes.c_float)
_l.ge_new.restype = P; _l.ge_new.argtypes = [ctypes.c_char_p, ctypes.c_uint]; _l.ge_obs.restype = F; _l.ge_obs.argtypes = [P]
_l.ge_step.restype = ctypes.c_float; _l.ge_step.argtypes = [P, F]; _l.ge_result.argtypes = [P, F]; _l.ge_free.argtypes = [P]
class GymLife(gym.Env):
    def __init__(self, fam="bandit", life=3000, seed0=1000):
        self.fams, self.life, self.n = ([fam] if isinstance(fam, str) else list(fam)), life, seed0; self.fam = self.fams[0].encode()
        self.observation_space = gym.spaces.Box(-10, 10, (24,), np.float32); self.action_space = gym.spaces.Box(-1, 1, (3,), np.float32); self.g = None
    def _o(self): return np.ctypeslib.as_array(_l.ge_obs(self.g), shape=(24,)).copy()
    def reset(self, seed=None, options=None):
        if self.g: _l.ge_free(self.g)
        if seed is not None: self.n = seed
        self.n += 7919; self.fam = self.fams[(self.n // 7919) % len(self.fams)].encode() if len(self.fams) > 1 else self.fam; self.g = _l.ge_new(self.fam, self.n); self.t = 0; return self._o(), {}
    def step(self, a):
        a = np.ascontiguousarray(a, np.float32); r = _l.ge_step(self.g, a.ctypes.data_as(F)); self.t += 1
        return self._o(), float(r), False, self.t >= self.life, {}
    def result(self):
        out = (ctypes.c_float * 7)(); _l.ge_result(self.g, out); return dict(zip("trials first firstAt laterN later accLast eff".split(), out))
_l.ge_ntr.argtypes = [P]; _l.ge_prob.argtypes = [P]; _l.ge_ok.argtypes = [P, ctypes.c_int]
class RL2Life(GymLife):
    """RL^2 inputs (Duan et al. 2016; Wang et al. 2016): the family's 24 numbers plus what was just done (the 3 acts as the task took them,
    clipped to -1..1), the reward it brought, and a flag that a trial ended on that thought (the within-life 'episode done'). 29 numbers.
    The life is the RL^2 'trial': nothing here ends an episode inside it, so a recurrent policy keeps its state across all its trials."""
    NX = 5; NOACT = False
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.observation_space = gym.spaces.Box(-10, 10, (24 + self.NX,), np.float32)
    def reset(self, seed=None, options=None):
        o, i = super().reset(seed=seed, options=options); self.ntr = 0; return np.concatenate([o, np.zeros(self.NX, np.float32)]), i
    def step(self, a):
        a = np.clip(np.asarray(a, np.float32).reshape(3), -1, 1); o, r, te, tr, i = super().step(a); n = _l.ge_ntr(self.g); d = float(n > self.ntr); self.ntr = n
        if self.NOACT: a = np.zeros(3, np.float32)
        return np.concatenate([o, a, np.float32([r, d])]), r, te, tr, i
class RL2NoActLife(RL2Life):
    """Arm 'rl2na' (added 2026-11-17 after the RL^2 tuning, before any RL^2 final): the same 29 inputs with the previous-act numbers held at 0
    (reward and trial-end flag kept). The diagnostic run showed that feeding back the previous continuous act made the policy collapse onto a
    constant act (RL^2 c0 0.07 vs the same settings without it 0.27 on the validation families); see bench_fair.md."""
    NOACT = True
def with_fmem(Life, settings):
    """Paper E3 (added 2026-11-26 on paper-e34): Life with libbrain4's failure memory (fmem.py = native/src/brain4_fmem.h) between the
    learner's act and the task, as native/gym/b4_gym.c puts it between the mind and the task: each thought the store sees the 24 senses
    now and the felt reward of the last act, leans the act (clipped to -1..1, as SB3 sends it), and the task takes the leaned act. A new
    store every life (reset). The learner trains and is scored with it in the loop (it is part of the world it acts in)."""
    import fmem
    class FMemLife(Life):
        def __init__(self, *a, **k): super().__init__(*a, **k); self.fm = fmem.FMem(24, 3, settings); self.frew = 0.0
        def reset(self, seed=None, options=None): r = super().reset(seed=seed, options=options); self.fm.reset(); self.frew = 0.0; return r
        def step(self, a):
            u = np.clip(np.asarray(a, np.float32).reshape(3), -1, 1); out = super().step(self.fm.map(GymLife._o(self), self.frew, u)); self.frew = out[1]; return out
    FMemLife.__name__ = "FMem" + Life.__name__; return FMemLife
