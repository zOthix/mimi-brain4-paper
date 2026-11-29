#!/bin/bash
# native/findings/brain_v4_skill.md, the rule skill-fight: one seed, the arms at once on one machine (a fresh brain, cat=1,catX=2,
# one 16-way choice, state senses): cat (no library), sk1 (the skill library with one kind), sk (the library as it is, kinds told
# from the senses), ts1 and ts (the same two with the generic rule, sel=1). usage: run_skill.sh SEED [ROUNDS] [BATCH] [OPP] [ARMS...]
# KEEP=path: the arm's mind is kept from fight to fight (begun from path.ARM.b4 when it is there, saved there after the life; the library is
# new each fight: rule skill-fight-keep, section 22). Without KEEP every life is a newborn's, as every comparison so far.
# The arm when none is named is tsW (the generic rule, every command of the game): the fight's arm since the rule skill-fight-counter (section 17.2).
HERE="$(cd "$(dirname "$0")" && pwd)"; S=$1; R=${2:-300}; B=${3:-skill1}; OPP=${4:-PyRandom}; shift 4 2>/dev/null || shift $#; ARMS="${*:-tsW}"
N="$HERE/.."; cmake -S "$N" -B "$N/build" -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build "$N/build" --target brain4_shared -j "${THREADS:-4}" | tail -1; 
if [ ! -x "${FICE_HOME:-$HOME/fightingice}/venv/bin/python" ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip curl unzip > /dev/null 2>&1; fi # (a fresh cloud machine: what the setup needs)
bash "$HERE/setup_fice.sh" > /tmp/setup_fice.log 2>&1 || { echo "run_skill: the game's setup failed:"; tail -5 /tmp/setup_fice.log; exit 3; } # (built and set up once, before the arms start side by side)
[ -f "$N/build/libbrain4.so" ] || { echo "run_skill: libbrain4.so was not built"; exit 2; }
for arm in $ARMS; do case $arm in cat) sk=;; sk1) sk="--skill kinds=1";; sk) sk="--skill 1";; ts1) sk="--skill sel=1,kinds=1";; ts) sk="--skill sel=1";;
  catW) sk="--moves wide";; tsW) sk="--moves wide --skill sel=1";; tsoW) sk="--moves wide --skill sel=1 --watch saw";; tscW) sk="--moves wide --skill sel=1,ok=1,kinds=32 --watch other";; tsocW) sk="--moves wide --skill sel=1,ok=1,kinds=32 --watch saw";; # (section 17: every command of the game as the choice; the other fighter seen)
  stackW) sk="--moves wide --skill sel=1";; sleepW) sk="--moves wide --skill sel=1,slpN=256,slp=${SLP:-20}";; # (sleepW: stackW that sleeps by pressure: when enough that is NEW has gathered it consolidates the library into the mind at the next round's end; rule skill-fight-sleep)
  needW) sk="--moves wide --skill sel=1,need=1,kinds=${KINDS:-64}";; # (needW: stackW whose library grows by need: 16 coarse kinds, a kind split in two where the same act brings different things in its two parts, the pair worth least merged back when the room is full; rule skill-fight-need)
  growW) sk="--moves wide --skill sel=1,kinds=256,inh=8";; # (brain_v4_stack.md: tsW's settings under another name, and the library that grows; with KEEPLIB naming them, their library is kept from fight to fight too)
  tso) sk="--skill sel=1 --watch saw";; tsoc) sk="--skill sel=1,ok=1,kinds=17 --watch saw";; *) sk="--skill $arm";; esac
  [ -n "$KEEP" ] && { [ -s "$KEEP.$arm.b4" ] && sk="$sk --keep-mind $KEEP.$arm.b4"; sk="$sk --save $KEEP.$arm.b4"; }
  [ -n "$KEEP" ] && case " $KEEPLIB " in *" $arm "*) [ -s "$KEEP.$arm.lib" ] && sk="$sk --keep-skill $KEEP.$arm.lib"; sk="$sk --skill-save $KEEP.$arm.lib";; esac # (KEEPLIB="arm arm": those arms' library carries as the mind does: nothing of the brain is reset between fights) # (the rule skill-fight-keep: the mind carries from fight to fight, the library begins anew)
  FICE_ARGS="--set cat=1,catX=2 $sk" FICE_TAG=$(echo $arm | tr -c 'A-Za-z0-9\n' '_') bash "$HERE/run_batch.sh" $B $OPP $S $R fresh:a > /dev/null 2>&1 & sleep 5; done; wait
grep -h LIFE "$HERE/../results/fight/$B"/*-${OPP}-s$S.log || { echo "run_skill: no life was lived (is the game set up on this machine? setup_fice.sh)"; exit 3; }
