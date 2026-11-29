"""Python port of libbrain4's place-act memory, native/src/brain4_fmem.h (copied unchanged from playmix-brain4-meta4 500876a1,
sha256 98fb529d...becb2), for paper E3: the same failure memory as a wrapper on the act of the baselines (PPO, RecurrentPPO, RL2).

Semantics are the header's, line by line (see the C for the comments):
  key   = FNV-style hash of every sense but the skipped ones, each rounded to steps of 2/q (lrintf(x*q*0.5f), float32, half to even)
  slot  = key % slots (setting b3=1: (key >> 1) % slots, bug B3's fix in the current core; key is odd, so plain % reaches only the odd
          slots of an even table: E3 and paper-e1's agent both ran the plain %); a slot holds one key (a new key evicts the old one, scores zeroed); scores fade by keep a thought when touched
  act sector = 8 sectors of atan2(a1, a0) of the act SENT (after the lean)
  outcome of the last act: nothing sensed changed (skipped senses aside) after an act of size > still -> that act's sector -= rate*neg;
           felt reward > 0 (and pos > 0) / < 0 (and neg, nr > 0) given back to the last <=32 acts by a fading trace (w *= lam, stop < 0.01)
  lean  a = u + k*tanh(|s|)/|s| * s in a[0], a[1] (clamped to [-1, 1]), s = sum_c score_c * (cos, sin)(sector centre); only where the key
           has a non-zero score; otherwise a = u to the last bit.
The paper's recipe = b4f_set_life() with skip 6,7 (the felt reward's two senses), as native/gym/b4_gym.c fmem_new() sets it up under
B4_FMEM="pos=0,keep=1,slots=65536,k=1.5" (q stays 10). The gym passes the reward of the LAST act and the current senses; a new store
every life (b4f_new per life = b4f_reset here).

Float32 is emulated where it can decide anything discrete (the key's rounding, the sector of the act sent, the sense comparison); the
running sums are Python doubles (differences of order 1e-7 in the act; the unit test test_fmem.py requires 1e-5 against the C header).
Slots are a dict (slot index -> [tag, ts, 8 scores]): the same table as the C arrays (an absent index = tag 0), reset in O(1)."""
import math, struct, numpy as np
_S = struct.Struct("<f")
def f32(v):   # round a double to float32 (one C float operation on float operands = the double result rounded once)
    return _S.unpack(_S.pack(v))[0]

SEC, TR, PI = 8, 32, 3.14159265
_F32 = np.float32
def _an(c):   # -3.14159265f + (c + 0.5f) * 2 * 3.14159265f / B4F_SEC, in float, left to right
    p = f32(PI); return f32(-p + f32(f32(f32(f32(c + 0.5) * 2) * p) / SEC))
_CS = [(f32(math.cos(_an(c))), f32(math.sin(_an(c)))) for c in range(SEC)]


def default_set():
    return dict(q=10.0, k=0.5, rate=1.0, neg=1.0, pos=1.0, lam=0.7, keep=0.9995, still=0.2, slots=4096, skip=0, nr=1.0)


def life_set():   # b4f_set_life(): the recommended way of living (fmT)
    s = default_set(); s.update(pos=0.0, keep=1.0, slots=65536, k=1.5); return s


def parse(s, txt):   # b4f_set_parse: "pos=0,keep=1,slots=65536,k=1.5", skip=6:7
    for part in [p for p in txt.split(",") if p]:
        nm, v = part.split("=", 1)
        if nm == "skip": s["skip"] = sum(1 << int(x) for x in v.split(":") if x)
        elif nm == "slots": s["slots"] = int(v)
        elif nm == "b3": s["b3"] = int(v)   # NOT a C setting: 1 = the slot placement of bug B3's fix (key >> 1) % slots, as the current core
        elif nm in s: s[nm] = float(v)
        else: raise ValueError("fmem: setting not known: " + nm)
    return s


def recipe(k=None):
    """The paper's E3 recipe: as b4_gym.c fmem_new() under B4_FMEM='pos=0,keep=1,slots=65536,k=1.5' (defaults, skip GO_RP=6, GO_RN=7)."""
    s = default_set(); s["skip"] = (1 << 6) | (1 << 7); parse(s, "pos=0,keep=1,slots=65536,k=1.5")
    if k is not None: s["k"] = float(k)
    return s


class FMem:
    def __init__(self, ni, no, s):
        s = dict(s); s["slots"] = max(16, int(s["slots"])); self.s = s; self.ni, self.no = ni, no
        # float32 copies of the settings as the C struct holds them
        self.q, self.k, self.rate, self.neg, self.pos, self.lam, self.keep, self.still, self.nr = (float(_F32(s[x])) for x in "q k rate neg pos lam keep still nr".split())
        self.slots = s["slots"]; self.keep_idx = [i for i in range(ni) if not (i < 32 and (s["skip"] >> i) & 1)]
        self.b3 = int(s.get("b3", 0))   # 0 (absent) = key % slots, as the header E3 ported (500876a1) and as paper-e1's core; 1 = B3 fix
        self.qh = _F32(self.q); self.reset()

    def reset(self):
        self.tab = {}; self.t = 0; self.have = False; self.tk = [0] * TR; self.tc = [0] * TR; self.tn = 0; self.th = 0; self.lastMag = 0.0
        self.prev = None; self.nStill = self.nPaid = self.nFail = self.nBias = self.nEvict = 0

    def key(self, x32):
        v = np.rint((x32[self.keep_idx] * self.qh) * _F32(0.5)).astype(np.int64)   # lrintf(x * q * 0.5f), float32, half to even
        h = 2166136261
        for vi in v.tolist():
            h = ((h ^ ((vi + 1000) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF; h ^= h >> 13
        return h | 1

    def slot(self, key, make):
        i = ((key >> 1) if self.b3 else key) % self.slots; e = self.tab.get(i)
        if e is not None and e[0] == key:
            if self.keep < 1 and e[1] != self.t:
                d = f32(math.pow(self.keep, f32(self.t - e[1]))); e[2] = [f32(c * d) for c in e[2]]
            e[1] = self.t; return e
        if not make: return None
        if e is not None: self.nEvict += 1
        e = [key, self.t, [0.0] * SEC]; self.tab[i] = e; return e

    def give(self, out):
        w = 1.0
        for j in range(self.tn):
            q = (self.th - 1 - j + TR) % TR; e = self.slot(self.tk[q], False)
            if e is not None: c = self.tc[q]; e[2][c] = f32(e[2][c] + f32(f32(self.rate * out) * w))
            w = f32(w * self.lam)
            if w < 0.01: break

    @staticmethod
    def sector(a0, a1):
        an = np.arctan2(_F32(a1), _F32(a0)); c = int(np.floor((an + _F32(PI)) / (_F32(2) * _F32(PI)) * _F32(SEC)))
        return 0 if c < 0 else SEC - 1 if c >= SEC else c

    def map(self, x, rew, u):
        """x: the senses now (ni), rew: the felt reward of the last act, u: the learner's act (no). Returns the act to send (float32 array)."""
        x32 = np.asarray(x, _F32); rew = float(_F32(rew)); a = np.array(u, _F32).reshape(self.no).copy()
        if self.have:
            same = bool(np.array_equal(x32[self.keep_idx], self.prev[self.keep_idx]))
            if same and self.lastMag > self.still and self.tn:
                q = (self.th - 1 + TR) % TR; e = self.slot(self.tk[q], False)
                if e is not None: c = self.tc[q]; e[2][c] = f32(e[2][c] - f32(self.rate * self.neg))
                self.nStill += 1
            if rew > 0 and self.pos > 0: self.give(f32(rew * self.pos)); self.nPaid += 1
            if rew < 0 and self.neg > 0 and self.nr > 0: self.give(f32(f32(rew * self.neg) * self.nr)); self.nFail += 1
        key = self.key(x32); e = self.slot(key, True); sc = e[2]; px = py = 0.0; anyk = False
        for c in range(SEC):
            if sc[c] != 0: px = f32(px + f32(sc[c] * _CS[c][0])); py = f32(py + f32(sc[c] * _CS[c][1])); anyk = True
        if anyk and self.no >= 2:
            m = f32(math.sqrt(f32(f32(px * px) + f32(py * py))))
            if m > 0:
                g = f32(f32(self.k * f32(math.tanh(m))) / m)
                a0 = min(1.0, max(-1.0, f32(float(a[0]) + f32(g * px)))); a1 = min(1.0, max(-1.0, f32(float(a[1]) + f32(g * py))))
                a[0] = a0; a[1] = a1; self.nBias += 1
        self.tk[self.th] = key; self.tc[self.th] = self.sector(a[0], a[1]); self.th = (self.th + 1) % TR
        if self.tn < TR: self.tn += 1
        self.t += 1; a0, a1 = _F32(a[0]), _F32(a[1]) if self.no > 1 else _F32(0)
        self.lastMag = float(np.sqrt(a0 * a0 + a1 * a1)); self.prev = x32.copy(); self.have = True
        return a
