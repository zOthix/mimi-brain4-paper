#!/bin/bash
# FightingICE for brain v4 (native/findings/brain_fightingice.md), under $FICE_HOME (~/fightingice), no root needed. Does only what is missing:
#   jdk/    Temurin JDK 21 (the game is Java; javac for the one-class patch)
#   game/   DareFightingICE 7.1, the official release zip (https://github.com/TeamFightingICE/FightingICE), its data taken out of the jar
#   patch/  service/SocketStream with one line changed (SocketStream.patch): the spectator stream sends the screen 96x64 grey
#   venv/   Python 3.10-3.12 with pyftg (for its protobuf classes; MIT), protobuf, numpy
# The game has no licence file: it is downloaded from its makers each time, never copied into this repository.
set -e
H="${FICE_HOME:-$HOME/fightingice}"; HERE="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$H/dl"
if [ ! -x "$H/jdk/bin/javac" ]; then
  echo "setup_fice: JDK 21"; mkdir -p "$H/jdk"
  curl -fsSL -o "$H/dl/jdk.tgz" "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jdk/hotspot/normal/eclipse"; tar xzf "$H/dl/jdk.tgz" -C "$H/jdk" --strip-components=1; rm -f "$H/dl/jdk.tgz"
fi
G="$H/game/FightingICE7.1"
if [ ! -f "$G/FightingICE.jar" ] || [ ! -d "$G/data/characters" ]; then
  echo "setup_fice: the game (7.1)"; mkdir -p "$H/game"
  curl -fsSL -o "$H/dl/dfi.zip" "https://github.com/TeamFightingICE/FightingICE/releases/download/v7.1/DareFightingICE-7.1.zip"
  python3 - "$H/dl/dfi.zip" "$H/game" <<'PY'
import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2]); g = sys.argv[2] + "/FightingICE7.1"; j = zipfile.ZipFile(g + "/FightingICE.jar")
j.extractall(g, [n for n in j.namelist() if n.startswith("data/")])
PY
  rm -f "$H/dl/dfi.zip"
fi
if [ ! -f "$H/patch/classes/service/SocketStream.class" ]; then
  echo "setup_fice: the stream patch"; mkdir -p "$H/patch/src/service" "$H/patch/classes"
  curl -fsSL -o "$H/patch/src/service/SocketStream.java" "https://raw.githubusercontent.com/TeamFightingICE/FightingICE/188fca0c13151b559ec3a4ca60b90a9b7efb6cc3/src/service/SocketStream.java"
  sed -i 's|builder.setScreenData(this.screenData.toProto());|builder.setScreenData(GrpcUtil.convertScreenData(this.screenData, 96, 64, true)); // patch: the stream sends the screen as the old visual track gave it (96x64 grey), not 960x640 RGB|' "$H/patch/src/service/SocketStream.java"
  grep -q "patch: the stream" "$H/patch/src/service/SocketStream.java" || { echo "setup_fice: the patch did not apply"; exit 1; }
  "$H/jdk/bin/javac" -nowarn -cp "$G/FightingICE.jar:$G/lib/*" -d "$H/patch/classes" "$H/patch/src/service/SocketStream.java"
fi
if [ ! -f "$H/patch/rt/classes/aiinterface/AIController.class" ]; then  # the real-time control (section 23.10): each player's processing time per frame, counted late past 16.67 ms (rt-p1.json, rt-p2.json in the game's directory); used only when FICE_REALTIME is set
  echo "setup_fice: the timing patch"; mkdir -p "$H/patch/rt/src/aiinterface" "$H/patch/rt/classes"
  curl -fsSL -o "$H/patch/rt/src/aiinterface/AIController.java" "https://raw.githubusercontent.com/TeamFightingICE/FightingICE/188fca0c13151b559ec3a4ca60b90a9b7efb6cc3/src/aiinterface/AIController.java"
  python3 "$(dirname "$0")/rt_patch.py" "$H/patch/rt/src/aiinterface/AIController.java"
  grep -q rtNote "$H/patch/rt/src/aiinterface/AIController.java" && "$H/jdk/bin/javac" -nowarn -cp "$G/FightingICE.jar:$G/lib/*" -d "$H/patch/rt/classes" "$H/patch/rt/src/aiinterface/AIController.java" || { echo "setup_fice: the timing patch failed"; exit 1; }
fi
if [ ! -f "$G/data/ai/MctsAi23i.jar" ]; then  # the 2023 competition's baseline bot: source only; one stale @Override (an old interface's stub) taken out so that it compiles against 7.1
  echo "setup_fice: MctsAi23i"; rm -rf "$H/mcts23i"; mkdir -p "$H/mcts23i/src" "$H/mcts23i/out"; B="https://raw.githubusercontent.com/TeamFightingICE/MctsAi23i/b05afc13f6b0815ff154d19ca7e76c99c172799b/src"
  curl -fsSL -o "$H/mcts23i/src/MctsAi23i.java" "$B/MctsAi23i.java"; curl -fsSL -o "$H/mcts23i/src/Node.java" "$B/Node.java"
  sed -n '221p' "$H/mcts23i/src/MctsAi23i.java" | grep -q "@Override" && sed -i '221d' "$H/mcts23i/src/MctsAi23i.java"
  "$H/jdk/bin/javac" -nowarn -cp "$G/FightingICE.jar:$G/lib/*" -d "$H/mcts23i/out" "$H/mcts23i/src/"*.java
  (cd "$H/mcts23i/out" && "$H/jdk/bin/jar" cf "$G/data/ai/MctsAi23i.jar" *.class)
fi
if ! "$H/venv/bin/python" -c "import numpy, pyftg.protoc.service_pb2" 2>/dev/null; then
  echo "setup_fice: the Python side"; PY=""
  for p in python3.12 python3.11 python3.10 "$HOME"/.pyenv/versions/3.1[0-2]*/bin/python python3; do if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)'; then PY="$p"; break; fi; done
  [ -n "$PY" ] || { echo "setup_fice: Python 3.10 to 3.12 is needed (protobuf 4.25 does not run on newer)"; exit 1; }
  rm -rf "$H/venv"; "$PY" -m venv "$H/venv"; "$H/venv/bin/pip" install -q --no-deps pyftg==2.3; "$H/venv/bin/pip" install -q "protobuf>=4.25,<5" numpy
fi
echo "setup_fice: ready in $H"
