#!/usr/bin/env python3
"""Brain v4 plays FightingICE (native/findings/brain_fightingice.md).

One process: starts the game headless (no window, no sound device), connects as player 1 over the game's socket protocol
(the one pyftg speaks; here spoken directly and in step with the game, --input-sync), and lives one life of --rounds rounds
against one opponent. A thought is a b4_step of libbrain4; what the brain senses is --obs:
  a  the game's state (delayed 15 frames, the competition's rule)
  b  that state and sight (the screen, through a fixed encoder, fice_enc.npz)
  c  sight alone
The screen comes from the game's spectator stream (in 7.1 a player is not sent the screen), patched by one line to send
96x64 grey (the old visual track's format; unpatched it sends 960x640 RGB at 26 frames a second), here halved to 48x32, then projected. It is the present frame (the competition gave the screen without delay too).

Agents (--agent):
  mind   a pretrained .b4 mind of the gym's sizes (24 senses, 3 outputs), lived the recommended way; senses in the gym's layout
  fresh  a newborn brain (b4_create_spec) with one choice among 16 moves
  fresh3 a newborn brain with the mind's three outputs
  rand   no brain: a move drawn evenly among the 16 (the floor)
Needs: ~/fightingice (FICE_HOME) with jdk/, game/FightingICE7.1/, venv (pyftg for its protobuf classes, numpy).
"""
import argparse, ctypes, gzip, json, math, os, random, select, socket, subprocess, sys, time
import numpy as np
from pyftg.protoc import service_pb2 as sp, message_pb2 as mp

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("FICE_HOME", os.path.expanduser("~/fightingice"))
GAME = os.path.join(HOME, "game", "FightingICE7.1")
JAVA = os.path.join(HOME, "jdk", "bin", "java")
PATCH = os.path.join(HOME, "patch", "classes")  # service/SocketStream with one line changed (native/fight/SocketStream.patch): the stream's screen is 96x64 grey
SW, SH = 96, 64  # the stream's screen: what the competition's visual track gave (getDisplayByteBufferAsBytes(96, 64, true))
GW, GH = 48, 32  # the grey picture the encoder is given

D_WAY = ("frz=1,lr=0.000104,fast=32.11,ent=0.01268,ext=9.02,cPred=0.8655,cVal=3.296,noise=1.456,ar=1.671,gamma=0.98837,"
         "lam=0.92093,every=3,clip=1,fastF=2.235,slowK=0.9914,cons=2.71,kap=0.0006928,exWhole=1")
LIVE = D_WAY + ",thaw=8,thawK=300,silP=0.025,silW=0.05,silV=0.01"  # native/minds/README.md: D, thaw, self-imitation in life

# The gym's sense layout (native/gym/gym.h)
(GO_BIAS, GO_GO, GO_C0, GO_C1, GO_C2, GO_C3, GO_RP, GO_RN, GO_FX, GO_FY, GO_PX, GO_PY, GO_TOUCH, GO_DX, GO_DY, GO_AUX, GO_D0,
 GO_D1, GO_D2, GO_D3, GO_LX, GO_LY, GO_DEMO, GO_DEMO_R) = range(24)
SPARE = [GO_AUX, GO_LX, GO_LY, GO_DEMO, GO_DEMO_R]            # senses v4_meta3 never used when raised: thaw lets them learn
CUES = [GO_C0, GO_C1, GO_C2, GO_C3, GO_D0, GO_D1, GO_D2, GO_D3]

MOVES = ["", "6", "6 5 6", "4 5 4", "8", "9", "7", "4", "1", "A", "B", "2 _ B", "6 _ B", "4 _ A", "2 3 6 _ A", "6 2 3 _ B"]
MOVE_NAMES = ["NEUTRAL", "FORWARD_WALK", "DASH", "BACK_STEP", "JUMP", "FOR_JUMP", "BACK_JUMP", "STAND_GUARD", "CROUCH_GUARD",
              "STAND_A", "STAND_B", "CROUCH_B", "STAND_FB", "THROW_A", "STAND_D_DF_FA", "STAND_F_D_DFB"]
NS, NV = 30, 32  # a fresh brain's state senses and sight senses

# GrpcAction numbers (protos/enum.proto, the order of enumerate/Action.java)
A_GUARD = (10, 11, 12)
A_RECOV = (13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26)
A_ATTACK_FIRST = 23
# Their act as one of my own 16 moves (the same character): the game's action number -> the index in MOVES; any other act is one I cannot do
SEEN_AS = {2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 8: 6, 10: 7, 11: 8, 27: 9, 28: 10, 30: 11, 36: 12, 23: 13, 43: 14, 46: 15}

# --moves wide: every command of the game (pyftg's CommandCenter), so that whatever another fighter of the same character is seen to do is one of my own acts
# (on the ground and in the air one command is two of the game's actions: "A" is STAND_A or AIR_A)
MOVES_WIDE = ["4 _ B", "2 _ A", "6 _ A", "3 _ A", "3 _ B", "2 3 6 _ B", "6 2 3 _ A", "2 1 4 _ A", "2 1 4 _ B", "2 3 6 _ C", "9 _ A", "9 _ B", "8 _ A", "8 _ B", "2"]
MOVE_NAMES_WIDE = ["THROW_B", "CROUCH_A", "STAND_FA", "CROUCH_FA", "CROUCH_FB", "STAND_D_DF_FB", "STAND_F_D_DFA", "STAND_D_DB_BA", "STAND_D_DB_BB", "STAND_D_DF_FC", "AIR_FA", "AIR_FB", "AIR_UA", "AIR_UB", "CROUCH"]
SEEN_AS_WIDE = {2: 1, 3: 2, 4: 3, 5: 30, 6: 4, 7: 5, 8: 6, 10: 7, 11: 8, 12: 6, 23: 13, 24: 16, 27: 9, 28: 10, 29: 17, 30: 11, 31: 9, 32: 10, 33: 17, 34: 11, 35: 18, 36: 12, 37: 19, 38: 20,
                39: 26, 40: 27, 41: 28, 42: 29, 43: 14, 44: 21, 45: 22, 46: 15, 47: 23, 48: 24, 49: 14, 50: 21, 51: 22, 52: 15, 53: 23, 54: 24, 55: 25}


def keys_of(seq, front):
    """A move's key frames (pyftg's CommandCenter.create_keys): numbers are the keypad's directions as seen facing right."""
    out = []
    c = seq.split(" ") if seq else []
    if not front:
        flip = {"4": "6", "6": "4", "1": "3", "3": "1", "7": "9", "9": "7"}
        c = [flip.get(x, x) for x in c]
    i = 0
    while i < len(c):
        k = dict(A=False, B=False, C=False, U=False, R=False, D=False, L=False)
        d = c[i]
        if d in "147": k["L"] = True
        if d in "369": k["R"] = True
        if d in "123": k["D"] = True
        if d in "789": k["U"] = True
        if i + 2 < len(c) and c[i + 1] == "_": i += 2
        if c[i] in ("A", "B", "C"): k[c[i]] = True
        out.append(k)
        i += 1
    return out


def no_keys(): return dict(A=False, B=False, C=False, U=False, R=False, D=False, L=False)


class B4:
    """libbrain4 through ctypes: only what a life here needs."""
    class Spec(ctypes.Structure):
        _fields_ = [("obs_dim", ctypes.c_int), ("n_cont", ctypes.c_int), ("n_disc", ctypes.c_int), ("disc", ctypes.POINTER(ctypes.c_int))]

    def __init__(self, lib):
        c = ctypes.CDLL(lib); P = ctypes.c_void_p; F = ctypes.POINTER(ctypes.c_float); self.c = c
        c.b4_create_spec.restype = P; c.b4_create_spec.argtypes = [ctypes.POINTER(B4.Spec), ctypes.c_char_p, ctypes.c_uint32]
        c.b4_step.restype = F; c.b4_step.argtypes = [P, F, ctypes.c_float, ctypes.c_int]
        c.b4_obs_dim.argtypes = [P]; c.b4_act_dim.argtypes = [P]; c.b4_act_choice.argtypes = [P, ctypes.c_int]
        c.b4_load_path.restype = P; c.b4_load_path.argtypes = [ctypes.c_char_p]; c.b4_save_path.argtypes = [P, ctypes.c_char_p]
        c.b4_retune.argtypes = [P, ctypes.c_char_p]; c.b4_fast_clear.restype = None; c.b4_fast_clear.argtypes = [P]
        c.b4_with_sil.restype = P; c.b4_with_sil.argtypes = [P, ctypes.c_int]; c.b4_free.restype = None; c.b4_free.argtypes = [P]
        c.b4_credit.restype = ctypes.c_int; c.b4_credit.argtypes = [P, ctypes.c_int, ctypes.c_float]
        c.b4_set_explore.restype = None; c.b4_set_explore.argtypes = [P, ctypes.c_float]
        c.b4_value.restype = ctypes.c_float; c.b4_value.argtypes = [P]
        if hasattr(c, "b4s_create"):   # the skill library (native/src/brain4_skill.h)
            c.b4s_create.restype = P; c.b4s_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
            c.b4s_step.restype = F; c.b4s_step.argtypes = [P, P, F, ctypes.c_float, ctypes.c_int]
            c.b4s_count.restype = ctypes.c_long; c.b4s_count.argtypes = [P, ctypes.c_int]
            c.b4s_describe.argtypes = [P, ctypes.c_char_p, ctypes.c_int]
            if hasattr(c, "b4s_save"): c.b4s_save.restype = ctypes.c_int; c.b4s_save.argtypes = [P, ctypes.c_char_p]; c.b4s_load.restype = P; c.b4s_load.argtypes = [ctypes.c_char_p]
            if hasattr(c, "b4s_sleep"): c.b4s_sleep.restype = ctypes.c_int; c.b4s_sleep.argtypes = [P, P]
            if hasattr(c, "b4s_saw"): c.b4s_saw.restype = None; c.b4s_saw.argtypes = [P, F, ctypes.c_int, ctypes.c_float]; c.b4s_other.restype = None; c.b4s_other.argtypes = [P, ctypes.c_int]
        self.h = None; self.sk = None

    def fresh(self, ni, n_cont, choices, settings, seed):
        sizes = (ctypes.c_int * max(1, len(choices)))(*choices)
        spec = B4.Spec(ni, n_cont, len(choices), ctypes.cast(sizes, ctypes.POINTER(ctypes.c_int)))
        self.h = self.c.b4_create_spec(ctypes.byref(spec), settings.encode() if settings else None, seed)
        if not self.h: raise RuntimeError("b4_create_spec failed")
        self._sizes()

    def mind(self, path, settings, sil=4):
        if not os.path.exists(path): print("missing input", path); sys.exit(66)
        h = self.c.b4_load_path(path.encode())
        if not h: raise RuntimeError("could not load " + path)
        if sil > 0:
            w = self.c.b4_with_sil(h, sil)
            if w: self.c.b4_free(h); h = w
        if not self.c.b4_retune(h, settings.encode()): raise RuntimeError("a setting was not known: " + settings)
        self.c.b4_fast_clear(h); self.h = h; self._sizes()

    def _sizes(self):
        self.ni, self.no = self.c.b4_obs_dim(self.h), self.c.b4_act_dim(self.h); self.obs = (ctypes.c_float * self.ni)()

    def step(self, obs, reward, done):
        for i in range(self.ni): self.obs[i] = obs[i]
        if self.sk: a = self.c.b4s_step(self.sk, self.h, self.obs, float(reward), 1 if done else 0)
        else: a = self.c.b4_step(self.h, self.obs, float(reward), 1 if done else 0)
        return [a[i] for i in range(self.no)] if a else None

    def kept(self, path):
        """A fresh brain's mind kept from an earlier life (saved by --save), as it was: nothing retuned, nothing cleared."""
        if not os.path.exists(path): print("missing input", path); sys.exit(66)
        self.h = self.c.b4_load_path(path.encode())
        if not self.h: raise RuntimeError("could not load " + path)
        self._sizes()

    def skill_kept(self, path):
        """The skill library of an earlier life (b4s_save), beside the mind as it was."""
        if not os.path.exists(path): print("missing input", path); sys.exit(66)
        self.sk = self.c.b4s_load(path.encode())
        if not self.sk: raise RuntimeError("could not load the library " + path)

    def skill_save(self, path): return self.c.b4s_save(self.sk, path.encode())

    def skill(self, settings, seed):
        """A skill library beside the mind (brain4_skill.h): every thought from now on goes through it."""
        self.sk = self.c.b4s_create(self.ni, settings.encode() if settings and settings != "1" else None, seed)
        if not self.sk: raise RuntimeError("a skill setting was not known: " + str(settings))

    def saw(self, obs, tok, reward):
        """Learning from another through the senses (b4s_saw): the act it was seen to begin, as one of my own (or -1), what its last act brought it, the situation it was in."""
        if obs is None: self.c.b4s_saw(self.sk, None, int(tok), float(reward))
        else:
            o = (ctypes.c_float * self.ni)(*obs); self.c.b4s_saw(self.sk, o, int(tok), float(reward))

    def other(self, tok): self.c.b4s_other(self.sk, int(tok))

    def skill_counts(self):
        names = ("use", "try", "free", "driven", "switches", "crowned", "demoted", "returned", "formed", "doubted", "retired", "thoughts", "kinds", "cut", "seen", "seen_kept", "seen_runs")
        if hasattr(self.c, "b4s_sleep"): names = names + ("w17", "w18", "w19", "w20", "w21", "w22", "w23", "sleeps", "dreams", "press")
        return {n: int(self.c.b4s_count(self.sk, i)) for i, n in enumerate(names)}

    def skill_champions(self):
        buf = ctypes.create_string_buffer(4096); self.c.b4s_describe(self.sk, buf, 4096); return buf.value.decode()

    def choice(self, g=0): return self.c.b4_act_choice(self.h, g)
    def credit(self, back, r): return self.c.b4_credit(self.h, int(back), float(r))
    def explore(self, s): self.c.b4_set_explore(self.h, float(s))
    def save(self, path): return self.c.b4_save_path(self.h, path.encode())


def send(s, data, header=True):
    if header: s.sendall(len(data).to_bytes(4, "little"))
    s.sendall(data)


def recvn(s, n):
    buf = bytearray()
    while len(buf) < n:
        part = s.recv(n - len(buf))
        if not part: raise ConnectionError("the game closed the socket")
        buf += part
    return bytes(buf)


def recv(s, n=-1):
    if n == -1:
        n = int.from_bytes(recvn(s, 4), "little")
        if n == 0: return b""
    return recvn(s, n)


def connect(port, wait=60.0):
    t0 = time.time()
    while True:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=120); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return s
        except OSError:
            if time.time() - t0 > wait: raise
            time.sleep(0.25)


def start_game(port, rounds, frames, rundir, hp=400, light=False, extra=()):
    """The game in its own directory (its logs and replays land there), with no window and OpenAL's null device."""
    os.makedirs(rundir, exist_ok=True)
    for name in ("data", "lib", "FightingICE.jar"):
        dst = os.path.join(rundir, name)
        if not os.path.lexists(dst): os.symlink(os.path.join(GAME, name), dst)
    cp = PATCH + ":FightingICE.jar:./lib/*:./lib/lwjgl/*:./lib/lwjgl/natives/linux/amd64/*"  # the patch first: its one class shadows the jar's
    rt = bool(os.environ.get("FICE_REALTIME"))   # the real-time control (23.10): the game's own clock (no --input-sync) and each player's time per frame counted (rt-p1.json, rt-p2.json in the run directory)
    if rt: cp = os.path.join(HOME, "patch", "rt", "classes") + ":" + cp
    if os.environ.get("FICE_CP"): cp += ":" + os.environ["FICE_CP"]   # (a bot's own libraries, as ERHEA_PI's: run_bots.sh)
    cmd = [JAVA, "-Xmx" + os.environ.get("FICE_MEM", "1g"), "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=4", "-cp", cp, "Main", "--limithp", str(hp), str(hp), "--grey-bg",
           "--lightweight-mode" if light else "--headless-mode", *([] if rt else ["--input-sync"]), "--mute", "--pyftg-mode", "--port", str(port),
           "-r", str(rounds), "-f", str(frames)] + list(extra)
    env = dict(os.environ); env.pop("DISPLAY", None); env.pop("WAYLAND_DISPLAY", None)
    env["ALSOFT_DRIVERS"] = "null"; env["JAVA_TOOL_OPTIONS"] = "-Djava.awt.headless=true"
    log = open(os.path.join(rundir, "game.log"), "w")
    return subprocess.Popen(cmd, cwd=rundir, env=env, stdout=log, stderr=subprocess.STDOUT)


def grey(raw):
    """The stream's screen (gzip of 96x64 grey bytes) as GH x GW grey, 0..1."""
    a = np.frombuffer(gzip.decompress(raw), dtype=np.uint8)
    if a.size != SW * SH: return None
    return a.reshape(GH, SH // GH, GW, SW // GW).mean(axis=(1, 3), dtype=np.float32) / 255.0


class Encoder:
    """A fixed encoder: PCA of grey frames (fitted on frames alone, fice_fit.py), each feature at unit spread, clipped to 3."""
    def __init__(self, path):
        if not os.path.exists(path): print("missing input", path); sys.exit(66)
        z = np.load(path); self.mean, self.comp, self.scale = z["mean"], z["comp"], z["scale"]

    def __call__(self, g, k): return np.clip(((g.ravel() - self.mean) @ self.comp[:k].T) / self.scale[:k], -3, 3)


def state_of(fd, me):
    """What the state senses are made from: (mine, theirs, the nearest of their projectiles) or None before the first real frame."""
    if fd is None or fd.empty_flag or len(fd.character_data) < 2: return None
    return fd.character_data[0 if me else 1], fd.character_data[1 if me else 0], [p for p in fd.projectile_data if p.player_number != me]


def kind_of(action):
    """Their act as four marks: guarding, recovering or down, striking, a special."""
    return [1.0 if action in A_GUARD else 0.0, 1.0 if action in A_RECOV else 0.0, 1.0 if action >= A_ATTACK_FIRST else 0.0, 1.0 if action >= 43 else 0.0]


def fresh_state(st, frame, frames):
    o = [0.0] * NS
    if st is None: return o
    m, t, pr = st
    dx = (t.x - m.x) / 480.0; dy = (m.y - t.y) / 320.0
    o[0] = max(-1, min(1, dx)); o[1] = dy; o[2] = 1 - min(1.0, abs(dx)); o[3] = (m.x - 480) / 480.0; o[4] = (t.x - 480) / 480.0
    o[5] = (m.hp) / 400.0; o[6] = t.hp / 400.0; o[7] = m.energy / 300.0; o[8] = t.energy / 300.0
    o[9] = m.speed_x / 20.0; o[10] = m.speed_y / 20.0; o[11] = t.speed_x / 20.0; o[12] = t.speed_y / 20.0
    o[13 + min(3, int(t.state))] = 1.0
    if int(m.state) > 0: o[16 + min(3, int(m.state))] = 1.0
    o[20:24] = kind_of(int(t.action))
    if pr:
        p = min(pr, key=lambda p: abs((p.current_hit_area.left + p.current_hit_area.right) / 2 - m.x))
        px = ((p.current_hit_area.left + p.current_hit_area.right) / 2 - m.x) / 480.0
        o[24] = math.copysign(1 - min(1.0, abs(px)), px); o[25] = (m.y - (p.current_hit_area.top + p.current_hit_area.bottom) / 2) / 320.0
    o[26] = 1.0 if m.front else -1.0; o[27] = 1 - frame / max(1, frames); o[28] = (m.hp - t.hp) / 400.0; o[29] = 1.0 if int(m.action) >= A_ATTACK_FIRST else 0.0
    return o


def mind_state(o, st):
    """The state in the gym's layout, in the places a gym mind knows: the way to the other as the way to food, where it is, a
    blow as a touch, their projectile or strike as danger, health and energy and their posture as cues."""
    if st is None: return
    m, t, pr = st
    dx = (t.x - m.x) / 480.0; dy = (m.y - t.y) / 320.0; d = math.hypot(dx, dy) + 1e-6
    o[GO_FX] = dx / d; o[GO_FY] = -dy / d  # up is +y for the body's second axis: their being higher pulls up
    o[GO_PX] = (m.x - 480) / 480.0; o[GO_PY] = (m.y - 335) / 320.0
    o[GO_C0] = m.hp / 400.0; o[GO_C1] = t.hp / 400.0; o[GO_C2] = m.energy / 300.0; o[GO_C3] = 1 - min(1.0, abs(dx))
    k = kind_of(int(t.action)); o[GO_D0] = k[0]; o[GO_D1] = k[1]; o[GO_D2] = k[2]; o[GO_D3] = 1.0 if int(t.state) == 2 else 0.0
    dang = None
    if pr:
        p = min(pr, key=lambda p: abs((p.current_hit_area.left + p.current_hit_area.right) / 2 - m.x))
        dang = ((p.current_hit_area.left + p.current_hit_area.right) / 2 - m.x) / 480.0
    elif k[2]: dang = dx
    if dang is not None: o[GO_DX] = math.copysign(max(0.0, 1 - abs(dang)), dang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="mind", choices=["mind", "fresh", "fresh3", "rand"])
    ap.add_argument("--obs", default="a", choices=["a", "b", "c"])
    ap.add_argument("--mind", default=os.path.join(HERE, "..", "minds", "v4_meta3.b4"))
    ap.add_argument("--set", default=None, help="the brain's settings (a mind: its way of living; default D, thaw, self-imitation)")
    ap.add_argument("--opp", default="MctsAiZoning", help="a Java AI in the game's data/ai, or one of: PyRandom, PyKick, PyStill")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--frames", type=int, default=3600, help="a round's length in frames (60 a second)")
    ap.add_argument("--skip", type=int, default=6, help="no fewer frames than this between thoughts")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--char", default="ZEN"); ap.add_argument("--oppchar", default="ZEN")
    ap.add_argument("--enc", default=os.path.join(HERE, "fice_enc.npz"))
    ap.add_argument("--nodelay", action="store_true", help="the state without the 15 frames' delay (a control)")
    ap.add_argument("--explore", type=float, default=0.25)
    ap.add_argument("--reward", default="base", choices=["base", "hit", "guard", "credit"],
                    help="what is felt: base (health the other lost less health it lost, +1 or -1 at a round's end); hit (health the other lost counts 1.5 times); "
                         "guard (base, and 0.25 for each strike guarded); credit (base, with the health the other lost credited to the thought that started the attack, b4_credit)")
    ap.add_argument("--skill", default=None, help="a skill library beside the brain (native/src/brain4_skill.h): 1 for its defaults, or its settings (as kinds=1,len=2); "
                                                  "the two senses that are the reward are left out of what a kind is told by unless skip= is given")
    ap.add_argument("--watch", default="", choices=["", "saw", "other"], help="with --skill: saw: the other fighter's acts and what they brought it are told to the library "
                    "(b4s_saw: learning from another through the senses); other: only its last act (for the library's ok=1, skills as answers to its acts)")
    ap.add_argument("--keep-mind", default=None, help="a fresh brain begins with this mind of an earlier life (--save), not as a newborn")
    ap.add_argument("--keep-skill", default=None, help="the skill library of an earlier life (--skill-save) beside the brain, in place of a new one (--skill is then not read)")
    ap.add_argument("--sleep-end", action="store_true", help="with --skill slpN=..: one sleep (b4s_sleep) after the life's last round, before the mind is saved")
    ap.add_argument("--skill-save", default=None, help="save the skill library here after the life")
    ap.add_argument("--moves", default="16", choices=["16", "wide"], help="a fresh brain's choice: the 16 moves, or wide: every command of the game (31), so that all another is seen to do is an act of my own")
    ap.add_argument("--rscale", type=float, default=40.0, help="health points to one unit of reward")
    ap.add_argument("--out", default=None, help="a .jsonl of rounds")
    ap.add_argument("--collect", default=None, help="save every --collect-every'th grey frame and its state here (.npz), for the encoder")
    ap.add_argument("--collect-every", type=int, default=7)
    ap.add_argument("--lib", default=os.environ.get("BRAIN4_LIB", os.path.join(HERE, "..", "build", "libbrain4.so")))
    ap.add_argument("--rundir", default=None)
    ap.add_argument("--save", default=None, help="save the mind here after the life")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.moves == "wide": MOVES.extend(MOVES_WIDE); MOVE_NAMES.extend(MOVE_NAMES_WIDE); SEEN_AS.update(SEEN_AS_WIDE)
    rng = random.Random(a.seed)
    port = a.port or (32000 + (os.getpid() % 20000))
    sight = a.obs in ("b", "c") or a.collect is not None
    rundir = a.rundir or os.path.join(HOME, "run", "p%d" % port)

    brain = None; enc = Encoder(a.enc) if a.obs in ("b", "c") else None
    if a.agent == "mind":
        brain = B4(a.lib); brain.mind(a.mind, a.set or LIVE)
        if brain.ni != 24 or brain.no != 3: raise SystemExit("a gym mind (24 senses, 3 outputs) is wanted")
    elif a.agent in ("fresh", "fresh3"):
        ni = 4 + (NS if a.obs in ("a", "b") else 0) + (NV if a.obs in ("b", "c") else 0)
        brain = B4(a.lib)
        if a.keep_mind: brain.kept(a.keep_mind); assert brain.ni == ni, "the kept mind has other senses"
        elif a.agent == "fresh": brain.fresh(ni, 0, [len(MOVES)], a.set, a.seed)
        else: brain.fresh(ni, 3, [], a.set, a.seed)
    if brain: brain.explore(a.explore)
    if brain and a.keep_skill: brain.skill_kept(a.keep_skill)
    elif brain and a.skill:
        brain.skill(a.skill if "skip=" in a.skill else ("skip=2:3" if a.skill == "1" else a.skill + ",skip=2:3"), a.seed)

    game = start_game(port, a.rounds, a.frames, rundir, light=not sight)
    sidep = None
    out = open(a.out, "a") if a.out else None
    try:
        p1 = connect(port)
        send(p1, b"\x01", False); send(p1, sp.InitializeRequest(player_number=True, player_name="BrainV4", is_blind=False).SerializeToString())
        p2 = None
        side = os.path.join(HOME, "bots", "py", a.opp + ".py")       # a Python competition bot, as its makers gave it, in its own process (pyai_side.py)
        if os.path.exists(side):
            sidep = subprocess.Popen([sys.executable, os.path.join(HERE, "pyai_side.py"), str(port), side, a.opp], stdout=open(os.path.join(rundir, "side.log"), "w"), stderr=subprocess.STDOUT); time.sleep(3.0)
            if sidep.poll() is not None: raise SystemExit("the bot %s did not start (see %s/side.log)" % (a.opp, rundir))
        elif a.opp.startswith("Py"):
            p2 = connect(port); send(p2, b"\x01", False); send(p2, sp.InitializeRequest(player_number=False, player_name=a.opp, is_blind=False).SerializeToString())
        st = None
        if sight:
            st = connect(port); send(st, b"\x04", False)
            send(st, sp.SpectateRequest(interval=1, frame_data_flag=False, screen_data_flag=True, audio_data_flag=False, keep_alive=False).SerializeToString())
        time.sleep(0.5)
        run = connect(port); send(run, b"\x02", False)
        send(run, sp.RunGameRequest(character_1=a.char, character_2=a.oppchar, player_1="BrainV4", player_2=a.opp, game_number=1).SerializeToString())
        resp = sp.RunGameResponse(); resp.ParseFromString(recv(run))
        if resp.status_code != 0: raise SystemExit("the game refused: " + resp.response_message)

        # one life
        n1 = nS = 0                       # processing messages so far: mine, the stream's
        scr = None                        # the newest screen (still packed)
        keys = []; held = no_keys()       # the key frames still to send; what is held between thoughts
        since = 10 ** 6; acc = 0.0; last_hp = None; thoughts = 0; rsum = 0.0; rp = rn = 0.0
        frame = 0; t_round = time.time(); rounds = []; frames_col = []; lab_col = []; moves = [0] * len(MOVES)
        p2keys = []; p2front = False
        me = True

        def read_stream():
            nonlocal nS, scr
            while True:
                b = recv(st, 1)
                if b == b"\x00": return False
                m = sp.PlayerGameState(); m.ParseFromString(recv(st))
                if m.state_flag == 3:
                    nS += 1; scr = m.screen_data.display_bytes; return True

        def sense(fd, is_control, g):
            s = state_of(fd, me)
            if a.agent == "mind":
                o = [0.0] * 24; o[GO_BIAS] = 1.0; o[GO_GO] = 1.0 if is_control else 0.0; o[GO_RP] = rp; o[GO_RN] = rn
                if a.obs in ("a", "b"):
                    mind_state(o, s)
                    if s is not None and last_hit[0]: o[GO_TOUCH] = 1.0
                if a.obs == "b" and g is not None:
                    for i, v in zip(SPARE, enc(g, len(SPARE))): o[i] = float(v)
                if a.obs == "c" and g is not None:
                    for i, v in zip(CUES + SPARE, enc(g, len(CUES) + len(SPARE))): o[i] = float(v)
                return o
            o = [1.0, 1.0 if is_control else 0.0, rp, rn]
            if a.obs in ("a", "b"): o += fresh_state(s, frame, a.frames)
            if a.obs in ("b", "c"): o += [float(v) for v in enc(g, NV)] if g is not None else [0.0] * NV
            return o

        last_hit = [False]
        tframes = []                      # the frame of each thought of this round (credit: which thought started an attack)
        prev_att = None; prev_proj = []   # the frame before: frames since my strike began (None: none), and since each of my projectiles did
        prev_act = 0; ev = dict(credited=0, uncredited=0, guards=0)
        opp_prev = -1; opp_seen = -1; opp_acc = 0.0; opp_moves = {}   # (--watch) their act the frame before, the latest act of theirs since my last thought as one of mine (-1: none), what came to them since
        while True:
            socks = [p1] + ([p2] if p2 else [])
            r, _, _ = select.select(socks, [], [], 300)
            if not r: raise SystemExit("the game went silent")
            if p2 in r:
                b = recv(p2, 1)
                if b == b"\x00": p2 = None
                else:
                    m = sp.PlayerGameState(); m.ParseFromString(recv(p2))
                    if m.state_flag == 3:
                        fd = m.frame_data
                        if not fd.empty_flag and len(fd.front) > 1: p2front = fd.front[1]
                        if not p2keys and m.is_control:
                            if a.opp == "PyRandom": p2keys = keys_of(rng.choice(MOVES[:16]), p2front)
                            elif a.opp == "PyKick": p2keys = keys_of("B", p2front)
                        k = p2keys.pop(0) if p2keys else no_keys()
                        send(p2, mp.GrpcKey(**k).SerializeToString())
            if p1 not in r: continue
            b = recv(p1, 1)
            if b == b"\x00": break
            m = sp.PlayerGameState(); m.ParseFromString(recv(p1))
            flag = m.state_flag
            if flag == 1: continue      # initialize
            if flag == 3:
                n1 += 1; frame += 1
                if st is not None:
                    while nS < n1:
                        if not read_stream(): break
                nd = m.non_delay_frame_data if m.HasField("non_delay_frame_data") else m.frame_data
                fd = nd if a.nodelay else m.frame_data
                cur = state_of(nd, me)
                if cur is not None:
                    hp = (cur[0].hp, cur[1].hp)
                    if last_hp is not None:
                        dealt, taken = last_hp[1] - hp[1], last_hp[0] - hp[0]
                        if a.reward == "credit" and dealt > 0 and brain is not None:
                            # the attack that landed began so many frames ago (the game's own count for the strike, or for my oldest projectile in flight); the thought that started it is the last one before that
                            since_start = prev_att if prev_att is not None else (max(prev_proj) if prev_proj else None)
                            back = sum(1 for tf in tframes if tf > frame - 1 - since_start) if since_start is not None else 0
                            if back >= 1 and brain.credit(back, dealt / a.rscale): ev["credited"] += 1
                            else: acc += dealt / a.rscale; ev["uncredited"] += 1
                        else: acc += (1.5 if a.reward == "hit" else 1.0) * dealt / a.rscale
                        acc -= taken / a.rscale
                        opp_acc += (taken - dealt) / a.rscale
                        if taken > 0 and a.watch: od = ev.setdefault("opp_dmg", {}); oa0 = int(cur[1].action); od[oa0] = od.get(oa0, 0) + taken   # (a check: the health I lost, by the act they were in when I lost it)
                        if hp[0] < last_hp[0]: last_hit[0] = True
                    act_now = int(cur[0].action)
                    if act_now in (13, 14, 15) and prev_act not in (13, 14, 15):   # a strike guarded (the game puts a guarding fighter that is struck into guard recovery)
                        ev["guards"] += 1
                        if a.reward == "guard": acc += 0.25
                    prev_act = act_now
                    oa = int(cur[1].action)
                    if oa != opp_prev:
                        if oa in SEEN_AS: opp_seen = SEEN_AS[oa]
                        if oa >= 2 and oa not in A_RECOV and oa not in (5, 9, 22): opp_moves[oa] = opp_moves.get(oa, 0) + 1
                        opp_prev = oa
                    ad = cur[0].attack_data; prev_att = None if ad.empty_flag else int(ad.current_frame)
                    prev_proj = [int(p.current_frame) for p in nd.projectile_data if p.player_number == me]
                    last_hp = hp
                since += 1
                if a.collect and scr is not None and cur is not None and n1 % a.collect_every == 0:
                    g = grey(scr)
                    if g is not None:
                        frames_col.append((g * 255).astype(np.uint8)); lab_col.append([cur[0].x, cur[0].y, cur[1].x, cur[1].y, cur[0].hp, cur[1].hp, int(cur[0].state), int(cur[1].state), int(cur[0].action), int(cur[1].action)])
                if keys: k = keys.pop(0)
                elif m.is_control and since >= a.skip and cur is not None:
                    g = grey(scr) if (enc is not None and scr is not None) else None
                    rp, rn = max(0.0, acc), max(0.0, -acc)
                    front = fd.front[0] if (not fd.empty_flag and len(fd.front) > 1) else (nd.front[0] if len(nd.front) > 1 else True)
                    if a.agent == "rand": ch = rng.randrange(len(MOVES)); keys = keys_of(MOVES[ch], front)
                    else:
                        if brain.sk and a.watch == "saw":
                            so = state_of(fd, not me) if a.agent == "fresh" and a.obs == "a" else None
                            brain.saw(([1.0, 1.0, max(0.0, opp_acc), max(0.0, -opp_acc)] + fresh_state(so, frame, a.frames)) if so is not None else None, opp_seen, opp_acc)
                        elif brain.sk and a.watch == "other" and opp_seen >= 0: brain.other(opp_seen)
                        if a.watch: ev["opp_told"] = ev.get("opp_told", 0) + (opp_seen >= 0); ev["opp_gain"] = round(ev.get("opp_gain", 0.0) + opp_acc, 3)   # (checks: how many of my thoughts were told an act of theirs, and all it was told to have brought them)
                        opp_seen = -1; opp_acc = 0.0
                        act = brain.step(sense(fd, True, g), acc, False)
                        if a.agent == "fresh": ch = brain.choice(0); keys = keys_of(MOVES[ch], front)
                        else:
                            kk = no_keys(); kk["L"] = act[0] < -0.33; kk["R"] = act[0] > 0.33; kk["U"] = act[1] > 0.33; kk["D"] = act[1] < -0.33
                            kk["A"] = 0 < act[2] <= 0.5; kk["B"] = act[2] > 0.5; keys = [kk]; ch = 9 if kk["A"] else 10 if kk["B"] else 1 if (kk["L"] or kk["R"]) else 0
                    moves[ch] += 1; rsum += acc; acc = 0.0; thoughts += 1; since = 0; last_hit[0] = False; tframes.append(frame); del tframes[:-64]
                    if not keys: keys = [no_keys()]
                    held = dict(keys[-1]); held["A"] = held["B"] = held["C"] = False
                    k = keys.pop(0)
                else: k = held
                send(p1, mp.GrpcKey(**k).SerializeToString())
            elif flag in (4, 5):
                rr = m.round_result; hp = list(rr.remaining_hps)
                mine, theirs = hp[0], hp[1]
                if last_hp is not None: acc += ((1.5 if a.reward == "hit" else 1.0) * (last_hp[1] - theirs) - (last_hp[0] - mine)) / a.rscale
                win = 1 if mine > theirs else 0 if mine < theirs else 0.5
                acc += 1.0 if win == 1 else -1.0 if win == 0 else 0.0
                if brain is not None:
                    rp, rn = max(0.0, acc), max(0.0, -acc)
                    if brain.sk and a.watch == "saw":   # what the round's last frames brought them: told before the round ends
                        g_end = opp_acc + (((last_hp[0] - mine) - (last_hp[1] - theirs)) / a.rscale if last_hp is not None else 0.0); brain.saw(None, -1, g_end); ev["opp_gain"] = round(ev.get("opp_gain", 0.0) + g_end, 3)
                    brain.step(sense(None, False, None), acc, True)
                rsum += acc
                rec = dict(round=len(rounds) + 1, hp=mine, opp_hp=theirs, diff=mine - theirs, win=win, frames=rr.elapsed_frame, thoughts=thoughts,
                           reward=round(rsum, 3), secs=round(time.time() - t_round, 1), moves=moves, opp_moves=opp_moves, **ev)
                if brain is not None and brain.sk: rec["skill"] = brain.skill_counts(); rec["champions"] = brain.skill_champions()
                rounds.append(rec)
                if out: out.write(json.dumps(rec) + "\n"); out.flush()
                if not a.quiet: print("ROUND %(round)d hp %(hp)d opp %(opp_hp)d diff %(diff)d win %(win)s frames %(frames)d thoughts %(thoughts)d secs %(secs).1f" % rec, flush=True)
                acc = 0.0; last_hp = None; thoughts = 0; rsum = 0.0; frame = 0; keys = []; held = no_keys(); since = 10 ** 6; t_round = time.time(); moves = [0] * len(MOVES); opp_moves = {}; opp_prev = -1; opp_seen = -1; opp_acc = 0.0; rp = rn = 0.0; tframes = []; prev_att = None; prev_proj = []; prev_act = 0; ev = dict(credited=0, uncredited=0, guards=0)
                if flag == 5: break
        n = len(rounds)
        if n:
            w = sum(r["win"] for r in rounds) / n; d = sum(r["diff"] for r in rounds) / n
            h = rounds[n // 2:]; w2 = sum(r["win"] for r in h) / len(h); d2 = sum(r["diff"] for r in h) / len(h)
            print("LIFE agent %s obs %s opp %s seed %d rounds %d win %.3f diff %.1f  second-half win %.3f diff %.1f" % (a.agent, a.obs, a.opp, a.seed, n, w, d, w2, d2), flush=True)
        if a.collect and frames_col:
            np.savez_compressed(a.collect, frames=np.stack(frames_col), labels=np.array(lab_col, dtype=np.int32)); print("collected", len(frames_col), "frames")
        if a.sleep_end and brain and brain.sk: print("SLEEP at the fight's end: dreams", brain.c.b4s_sleep(brain.sk, brain.h), flush=True)   # (brain_v4_stack.md: the arm that sleeps between fights only)
        if brain and brain.sk and hasattr(brain.c, "b4s_sleep"): print("SLEEPS %d dreams %d kinds %d splits %d merges %d leaves %d" % tuple(int(brain.c.b4s_count(brain.sk, i)) for i in (24, 25, 12, 27, 28, 29)), flush=True)
        if a.save and brain: brain.save(a.save)
        if a.skill_save and brain and brain.sk: brain.skill_save(a.skill_save)
    finally:
        try:
            c = socket.create_connection(("127.0.0.1", port), timeout=5); c.sendall(b"\x05"); c.close()
        except OSError: pass
        try: game.wait(timeout=10)
        except subprocess.TimeoutExpired: game.kill()
        if sidep and sidep.poll() is None: sidep.kill()


if __name__ == "__main__":
    main()
