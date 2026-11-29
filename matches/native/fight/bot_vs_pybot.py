#!/usr/bin/env python3
# A Java bot of the game's data/ai (player 1) against a Python competition bot ($FICE_HOME/bots/py/NAME.py, player 2), the fight's settings: the
# smoke for a Python opponent (section 23). usage: bot_vs_pybot.py JAVABOT PYBOT [ROUNDS] [PORT]; prints the rounds and the mean difference (Java - Python).
import glob, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fice
from fice import sp
a1, a2 = sys.argv[1], sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 3; port = int(sys.argv[4]) if len(sys.argv) > 4 else 32000 + os.getpid() % 20000
rundir = os.path.join(fice.HOME, "run", "bvp-%s-%s-%d" % (a1, a2, port)); game = fice.start_game(port, R, 3600, rundir, light=True)
side = None
try:
    time.sleep(8)                                                     # (the game's server; a connection that says nothing ends its thread, so no probe)
    side = subprocess.Popen([sys.executable, os.path.join(fice.HERE, "pyai_side.py"), str(port), os.path.join(fice.HOME, "bots", "py", a2 + ".py"), a2], stdout=open(os.path.join(rundir, "side.log"), "w"), stderr=subprocess.STDOUT); time.sleep(3)
    run = fice.connect(port); fice.send(run, b"\x02", False)
    fice.send(run, sp.RunGameRequest(character_1="ZEN", character_2="ZEN", player_1=a1, player_2=a2, game_number=1).SerializeToString())
    resp = sp.RunGameResponse(); resp.ParseFromString(fice.recv(run)); print("run", resp.status_code, resp.response_message, flush=True)
    side.wait(timeout=R * 75 + 60)
finally:
    game.kill()
    if side and side.poll() is None: side.kill()
d = []
for f in sorted(glob.glob(os.path.join(rundir, "log", "point", "*.csv")))[-1:]:
    for l in open(f):
        v = l.strip().split(",")
        if len(v) >= 3: d.append(int(v[1]) - int(v[2])); print("ROUND", v[0], a1, v[1], a2, v[2])
print("BVB %s vs %s rounds %d won %d mean diff %+.1f" % (a1, a2, len(d), sum(x > 0 for x in d), sum(d) / max(1, len(d))))
