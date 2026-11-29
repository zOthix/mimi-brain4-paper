#!/bin/bash
# Past competition bots for the fight (native/findings/brain_v4_skill.md, section 23). They have no licence file, so they are never in this
# repository: they are taken from the makers' archives (https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/, kept under $FICE_HOME/bots)
# and, for a job on another machine, from native/fight/bots_local (not tracked by git; made here by "setup_bots.sh pack", it travels with the job).
# usage: setup_bots.sh [pack]   puts every bot's jar in the game's data/ai and its weights in data/aiData; does only what is missing.
H="${FICE_HOME:-$HOME/fightingice}"; G="$H/game/FightingICE7.1"; HERE="$(cd "$(dirname "$0")" && pwd)"; L="$HERE/bots_local"
if [ "$1" = pack ]; then mkdir -p "$L/ai" "$L/aiData" "$L/py"
  for b in EmcmAi CYR_AI TeraThunder ERHEA_PI Thunder2021; do [ -f "$G/data/ai/$b.jar" ] && cp -u "$G/data/ai/$b.jar" "$L/ai/"; [ -d "$G/data/aiData/$b" ] && cp -ru "$G/data/aiData/$b" "$L/aiData/"; done
  [ -d "$G/data/ai/erhea_lib" ] && cp -ru "$G/data/ai/erhea_lib" "$L/ai/"; cp -u "$H"/bots/py/*.py "$L/py/" 2>/dev/null; ls "$L/ai" "$L/py"; du -sh "$L"; exit 0; fi
[ -d "$L/ai" ] || exit 0
mkdir -p "$G/data/ai" "$G/data/aiData" "$H/bots/py"; cp -rn "$L"/ai/* "$G/data/ai/" 2>/dev/null; cp -rn "$L"/aiData/* "$G/data/aiData/" 2>/dev/null; cp -n "$L"/py/*.py "$H/bots/py/" 2>/dev/null; exit 0
