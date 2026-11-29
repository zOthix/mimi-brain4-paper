# E2 blind families (8)

Common: 24 senses (slots 0, 6, 7 left 0 for the harness), 3 acts, life = 12,000 thoughts. "argmax" = index of the largest of act[0..2];
"sign" = act[0] > 0. Each problem is drawn per life from the seed; `next_problem` redraws a different one (never the same).
A random policy fails every family because the criterion window is far above chance (see the check table).

1. **bandit3**: which of 3 arms pays (0.8 vs 0.2 chance; reward +1 paid, -0.3 unpaid). Senses: constant 0.5 in slot 1. Act: argmax = arm.
   Trial = 1 thought, right = chose the best arm. W=20 C=17 cap=120 extra=10. Chance of right is 1/3; 17 of 20 is negligible.
2. **cuemap5**: a hidden left/right answer for each of 5 cues. Senses: one-hot cue in slots 1-5. Act: sign. Reward +1/-1.
   Trial = 1 thought. W=24 C=22 cap=200 extra=10. Chance 1/2; 22 of 24 is negligible.
3. **relevantfeature**: 2 visible features (slots 1, 2, values with magnitude 0.3-1); one of them decides, with a hidden polarity; slots 8-11 are noise. Act: sign.
   Reward +1/-1. Trial = 1 thought. W=20 C=19 cap=150 extra=10. Chance 1/2; 19 of 20 is negligible.
4. **delaymatch** (memory): a cue (one-hot slots 1-3) is shown once, then 1-3 blank thoughts (slot 5 = 1), then a respond prompt (slot 4 = 1). Act at the prompt:
   argmax = option; the right option is a hidden permutation of the cue. Acts before the prompt are ignored. Reward at the end +1/-1. Trial = 3-5 thoughts.
   W=15 C=14 cap=120 extra=10. Chance 1/3; 14 of 15 is negligible.
5. **hiddengoal** (2-D body): a 7x7 field, a hidden goal cell, random start each trial. Senses: own x, y in slots 1, 2 (scaled to [-1, 1]). Acts: act[0], act[1];
   the larger absolute value picks the axis, its sign the direction (one step; both < 0.3 means stay). Reward +1 at the goal, -0.2 at the 16-move limit.
   Trial ends at the goal (right) or after 16 moves (wrong). W=12 C=11 cap=100 extra=5. A random walk rarely reaches a given cell in 16 moves.
6. **cuecorner** (2-D body): from the centre of a 7x7 field, a cue (one-hot slots 3-5) names one of the 4 corners through a hidden table; position in slots 1, 2.
   Acts as in hiddengoal. Reward +1 at the named corner (right), -0.5 at another corner (wrong), -0.1 at the 12-move limit (wrong). W=10 C=9 cap=100 extra=5.
   A random walk rarely reaches one specific corner in 12 moves.
7. **sequence4** (memory): press a hidden sequence of 4 over 3 buttons (argmax). The trial ends at the first wrong press (-0.3) or after 4 right presses (+1).
   Senses: the previous press in this trial (one-hot slots 1-3, none at the start) and a start flag (slot 4); the step number is NOT sensed, so it must be remembered.
   W=10 C=9 cap=150 extra=10. Chance of a whole trial right is 1/81.
8. **linearrule**: label = sign of a hidden weighted sum of 4 senses (slots 1-4, fresh random inputs every trial, one weight is 0, margin >= 0.4), so the rule must be
   generalised to new inputs; slots 8-9 are noise. Act: sign. Reward +1/-1. Trial = 1 thought. W=30 C=27 cap=250 extra=10. Chance 1/2; 27 of 30 is negligible.

Score per problem: 1 - (trials to criterion) / cap, or 0 if never reached.

## Check output (`cc -O2 -std=c11 check.c families.c -lm && ./a.out`; 32 lives x 12,000 thoughts per family)
Columns: random = mean efficiency of a uniform-random policy; oracle = of an oracle reading the true problem from the state; oracle_solved = fraction of its problems that met the criterion; probs/life = problems per life for the oracle.

```
family              W    C  cap   random   oracle oracle_solved probs/life
bandit3            20   17  120    0.000    0.833        1.000      400.0
cuemap5            24   22  200    0.000    0.880        1.000      352.0
relevantfeature    20   19  150    0.000    0.867        1.000      400.0
delaymatch         15   14  120    0.000    0.875        1.000      119.0
hiddengoal         12   11  100    0.000    0.880        1.000      151.7
cuecorner          10    9  100    0.000    0.900        1.000      133.0
sequence4          10    9  150    0.000    0.933        1.000      150.0
linearrule         30   27  250    0.000    0.880        1.000      300.0
```
