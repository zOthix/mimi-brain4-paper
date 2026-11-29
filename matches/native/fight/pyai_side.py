#!/usr/bin/env python3
# A Python competition bot as the game's second player, in its own process (section 23 of native/findings/brain_v4_skill.md): the bot's file as its
# makers gave it, served by pyftg's own controller. usage: pyai_side.py PORT FILE CLASS   (fice.py starts it when $FICE_HOME/bots/py/OPP.py is there)
import asyncio, importlib.util, os, sys
port = int(sys.argv[1]); path = sys.argv[2]; cls = sys.argv[3]
os.chdir(os.path.dirname(os.path.abspath(path)))                      # (the bots write their notes beside themselves)
spec = importlib.util.spec_from_file_location(cls, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
from pyftg.socket.aio.ai_controller import AIController
ai = getattr(mod, cls)()
asyncio.run(AIController("127.0.0.1", port, ai, False).run())
