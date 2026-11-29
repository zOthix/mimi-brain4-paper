#!/bin/bash
# Two Java bots of the game's data/ai against each other with the fight's settings (ZEN both, 400 health, 3600 frames, no window, no sound):
# the smoke for a new opponent (section 23). usage: bot_vs_bot.sh A1 A2 [ROUNDS] [RUNDIR]; prints each round's health and the mean difference (A1 - A2).
H="${FICE_HOME:-$HOME/fightingice}"; G="$H/game/FightingICE7.1"; A1=$1; A2=$2; R=${3:-3}; D="${4:-$H/run/bvb-$A1-$A2-$$}"
mkdir -p "$D"; cd "$D" || exit 1; for n in data lib FightingICE.jar; do [ -e $n ] || ln -s "$G/$n" $n; done; rm -rf log/point
env -u DISPLAY -u WAYLAND_DISPLAY ALSOFT_DRIVERS=null JAVA_TOOL_OPTIONS=-Djava.awt.headless=true ${BVB_TIMEOUT:+timeout $BVB_TIMEOUT} "$H/jdk/bin/java" -Xmx${BVB_MEM:-1g} -XX:+UseSerialGC \
  -cp "$H/patch/classes:FightingICE.jar:./lib/*:./lib/lwjgl/*:./lib/lwjgl/natives/linux/amd64/*${BVB_CP:+:$BVB_CP}" Main --limithp 400 400 --grey-bg --headless-mode --mute \
  --a1 "$A1" --a2 "$A2" --c1 ZEN --c2 ZEN -n 1 -r "$R" -f 3600 > game.log 2>&1
cat log/point/*.csv 2>/dev/null | awk -F, -v a="$A1" -v b="$A2" '{n++; d+=$2-$3; w+=($2>$3); print "ROUND", $1, a, $2, b, $3} END {if (n) printf "BVB %s vs %s rounds %d won %d mean diff %+.1f\n", a, b, n, w, d/n; else print "BVB no rounds (see game.log)"}'
