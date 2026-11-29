# Spec: blind task families for a learning agent (E2)

You are writing **8 task families** that test how fast a learner learns *within one life*. You know nothing about the learner
or how it has scored anywhere, and you must keep it that way. The families are sealed by a hash before any learner lives them,
so write them as a fair, varied, honest test, not to favour or disfavour any kind of learner.

## The interface (`blind_family.h` in this folder; do not change it)
- **Senses:** 24 floats each thought, each in [-1, 1].
  - Slot 0 is always 1 (a bias).
  - Slots 6 and 7 are the last felt reward's good part (max(r, 0)) and bad part (max(-r, 0)).
  - The harness writes slots 0, 6 and 7; the family must write 0 there and may use the other 21 slots freely.
- **Acts:** 3 floats each thought, each in [-1, 1]. How acts are read is up to the family. Examples: the sign of act[0] as
  left/right; act[0] and act[1] as a move direction; act[2] > 0 as "press"; the sign pair (act[0], act[2]) as a 4-way choice.
- **Reward:** a float in [-1, 1] each thought (usually 0). Rewards may come late, and may be probabilistic.
- **A life** is 12,000 thoughts. `init` draws the life's problem from its seed. When the criterion has been met (C right of the last
  W trials) and `extra` more trials have passed, or at `cap` trials, the harness calls `next_problem`. That draws a different
  problem of the same family (for example new cue meanings, a new hidden rule, a new layout) and the life goes on.
- **Trials:** every family is made of trials, each ending right or wrong (`trial_end`, `trial_ok`). The score is sample efficiency:
  for each problem, 1 - (trials to criterion) / cap, and 0 if the criterion was never met.
- **Randomness:** use only `BFRng` (seeded from the life's seed), so that a life is exactly repeatable.

## What a good family is
- **It needs learning within the life:** what is right must be drawn per life (and per problem). No fixed policy, and nothing
  learned from other lives, can be right by itself: it has to be found out from this life's own experience.
- **It is solvable:** a learner that knew the problem would meet the criterion quickly; one that learns well should meet it well
  within the cap.
- **A policy that acts at random scores about 0** (it almost never meets the criterion).
- **Variety:** across the 8, cover different demands. Choose your own; examples of kinds are: which of several options pays
  (and with what chance); cue-to-act mappings; rules that switch; things to remember over a delay; sequences; getting to a hidden
  place in a 2-D field; learning from a delayed or rare outcome; generalising a rule to new cues; ignoring irrelevant senses.
  At least 2 of the 8 should have a body that moves in a 2-D field, and at least 2 should need memory across thoughts within a trial.
- **Clear and short:** plain C11, no globals that change, no I/O, no heap allocation inside `step`.

## What to deliver (in this folder only)
1. `families.c`: the 8 families. It includes `blind_family.h`, defines `BLIND_FAMILIES[]` and `BLIND_N = 8`, and contains nothing else.
2. `README.md`: per family, the name, what must be learned, the senses and acts used, the trial, W/C/cap/extra, and why a random
   policy fails.
3. `check.c`: a small program that, for each family, runs 32 lives of 12,000 thoughts with (a) a random policy and (b) an oracle
   that is given the true problem (by reading the state), and prints the mean efficiency of each. It must show random about 0 and
   the oracle well above it. Build with `cc -O2 -std=c11 check.c families.c -lm` and include its output in README.md.

## Rules for you
- Read ONLY `SPEC.md` and `blind_family.h` in this folder. Do not open, list or search any other file or folder on this machine,
  and do not use the web. Do not run git.
- Write only inside this folder.
- When done, print the sha256 of `families.c` (`sha256sum families.c`) and stop. Do not change any file after printing it.
