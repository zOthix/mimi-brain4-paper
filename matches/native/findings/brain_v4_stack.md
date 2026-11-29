# Brain v4: making what a fight teaches stack across fights (branch `playmix-brain4-stack`, from `playmix-brain4-skill`)

## STATE (2026-11-19 late; read this, then only the sections you need; handoff: section 6)

- **Cause found (section 2)**: the series of 23.6 kept the mind and began a NEW skill library each fight; against strong bots the fight's skill
  lives in the library, not in the mind's weights. Fix under the rule `skill-fight-stack` (section 3): nothing reset (`KEEPLIB`, arm `stackW`).
  Verdict against TeraThunder (section 9): `stackW` STACKS 3 of 3, fights begin where the last ended (+3 to +19; `tsW` -105 to -162), pair on the
  first third of fights 2 to 8 +122 to +224. ERHEA_PI (1241 to 1243) not yet read.
- **Sleep by pressure now CONSOLIDATES (section 7)**: a direct imitation step in the kernel (`b4_imitate`, mode 2), called by `b4s_sleep` for the
  sure skills (contrast: the best skill up, a skill worse than acting freely down, kinds where nothing is sure kept open). Bandit probe
  `fight/probe_sleep.py` PASS on 16 untouched seeds: the mind alone picks the best act 0.45 with sleep against 0.15 without (16 of 16 seeds), the
  waking score 0.54 against 0.47 (no loss). The pressure is now one of NEW experience (sleeps by thirds of a life 5.7, 2.3, 1.6). Off unless
  `slpN` is set (`slpN=256,slp=20` is the arm `sleepW`).
- **Memory that grows by need (section 10)**: built (`need=1,kinds=64`: 16 coarse kinds as the way in, a kind split in two where the same act
  brings different things in its two parts, the pair worth least merged back when the room is full). Bandit probe `fight/probe_grow.py` PASS on
  fresh seeds: last third 0.45 against the fixed 16 kinds' 0.27 (4 of 4). Section 4's "finer kinds fail" came from a probe with one best act for
  every situation and is withdrawn.
- **Rules `skill-fight-sleep` and `skill-fight-need` (sections 8, 11)**, written before their lives: `sleepW` and `needW` each against `stackW`,
  three arms side by side; jobs in section 5. TeraThunder READ (section 12): sleepW library NO-DIFFERENCE-SHOWN (+78 -187) but the mind alone
  CONSOLIDATED (+30 +219); needW library BETTER (+134 +35, climbs where stackW holds). ERHEA_PI (1262, 1264, and 1241, 1242) pending; seed 31 for sleep next.
- **Second ceiling seen, not fixed**: the library's 16 kinds are all formed by round 10 of the first fight; with everything carried a second
  fight holds its level but does not climb against PyThunder.
- **Next**: section 6.

## 1. Probe 1, save and load: complete

`scratchpad p1.py` (a fresh brain of the fight's sizes: 34 senses, one choice of 31, `cat=1,catX=2`, with and without the library `sel=1`): the
mind and library saved after 399, 400, 1037 and 5000 thoughts (before an end, after an end, mid-episode), loaded, and lived on beside the
live ones on the same inputs for 3000 thoughts: **every act and every output the same bits, 8 of 8 cases**. `b4_save` holds every float the
mind keeps (weights, fast links, the step's moments, the core's state, the window, baselines) and its chance; `b4s_save` the whole library.
What is not in either file is in `fice.py` only: the round's bookkeeping (reward sums, held keys), all reset at every round anyway.

## 2. Probes 2 and 3, from the lives already lived (no new compute)

**What the series reset** (`run_series.sh`, 23.6: mind kept, library new; health a round, mean over fights 2 to 8):

| bot, arm, seed | the fight before's last 10 rounds | this fight's first 10 | step | a newborn's first 10 |
|---|---|---|---|---|
| TeraThunder tsW 24 / 25 | -154 / -84 | -241 / -250 | -87 / -166 | -42 / -279 |
| TeraThunder tsoW 24 / 25 | -64 / -5 | -226 / -191 | -162 / -186 | -283 / -265 |
| ERHEA_PI tsW 24 / 25 | +17 / +11 | -182 / -125 | -200 / -135 | -212 / -197 |
| ERHEA_PI tsoW 24 / 25 | +37 / +4 | -124 / -171 | -161 / -174 | -149 / -251 |

A fight's first ten rounds were below the fight before's last ten in 53 of 56 starts. TeraThunder seed 25, fight 4 ended at +345 a round and
fight 5 began at -214. Each fight climbed inside itself and the climb was thrown away with the library.

**With the library carried too** (23.9's lives, `cont-*`; life 1's last 10 rounds, then the next fight's first 10 and its thirds):
PyThunder 21: +21, then -86, +2 / +12 / +23 (a newborn there: -125 / -117 / -47). PyThunder 22: -64, then +43, +25 / +10 / +10 (newborn -135 / -70 / -109).
ERHEA_PI 21: +263, then +178, +184 / +189 / +179 (newborn -58 / -33 / -41). ERHEA_PI 22: +78, then -26, +33 / +76 / +92 (newborn +45 / +135 / +122).
So the state carries; in the next fight it holds (PyThunder, ERHEA_PI 21) or climbs slowly (ERHEA_PI 22), and against PyThunder it stops near even.

**Interference (probe 3), at the library**: of life 1's champions (weighted by the tries they held), 0.91 to 1.00 are still the champion of their
kind after 10 rounds of the next fight and 0.34 to 0.83 after 100, while the health a round holds or rises: skills are replaced by better
records, not erased. At the mind: not measured on frozen situations. It is not where the loss is: a mind without its library starts a fight
at a newborn's level against these bots (the table above), and on a bandit the mind alone picks the best act 0.05 to 0.20 of the time while
mind and library together reach 0.8 (section 4): the mind's weights take in little of what the library holds.

**One local look** (`run_stackprobe.sh`, PyThunder, from 23.9's seed 21 end, 30 rounds, one game at a time on a loaded laptop, one run each):
mind and library -86 in the first ten and -2 over the 30; mind alone -95 and -37. The other arms were stopped (25 minutes a life on the laptop).
One run a cell: no reading against PyThunder beyond "both start low there".

**The capacity ceiling**: the library has 16 kinds (clusters of the senses) and all 16 exist by round 10 of the first fight (the `kinds` count
in every life's rounds). After that everything new is filed under the nearest of the 16.

## 3. The rule `skill-fight-stack` (the user's; written before its lives)

- **Arms**, side by side on one machine, the same seeds, differing in one thing: `tsW` (the version before: mind kept, library new each
  fight) and `stackW` (nothing reset: mind and library go on from the fight's end; `KEEPLIB`). Both `--set cat=1,catX=2 --moves wide --skill sel=1`.
- **Lives**: 8 fights of 100 rounds against one bot, `run_stack.sh SEED 8 100 stack-BOT BOT tsW stackW`; bots ERHEA_PI and TeraThunder;
  fresh seeds 26, 27, 28 (fight l has game seed + 100 (l - 1)); sync mode as 23.6.
- **Verdict** (`fice_stack_verdict.py`): an arm STACKS against a bot if in 2 of 3 seeds the least-squares slope of rounds won over the 8 fights
  is over 0 AND the mean first third (health a round) of fights 7 and 8 is over fight 1's first third. Read beside it, both arms: the mean step
  at a fight's start (first third less the fight before's last third), and the pair `stackW` less `tsW` on the first third of fights 2 to 8.
- **Known before the lives**: by this rule the old arm on 23.6's lives (50 rounds, 2 seeds) reads yes, yes against ERHEA_PI and no, yes against
  TeraThunder; the rule is easy against ERHEA_PI. The pair and the step at a fight's start are what tell the two arms apart.
- **Cost**: ERHEA_PI about 30 s a round: 4.5 h a job of 8 threads; TeraThunder about 7 s a round: 1.2 h. Six jobs, about 17 machine hours, under 3 USD each of free credits.
- **Decides**: `stackW` STACKS and its fight starts hold: the library is kept from fight to fight everywhere (`run_series.sh`, the demo). STACKS for
  neither: the ceiling of section 2 is the next thing (section 6).

## 4. Built and probed, not raised: sleep by pressure, and a library that grows

**Sleep** (`brain4_skill`: `slpN` dreams a sleep, `slp` the pressure at which it sleeps at the next end of an episode; `b4s_sleep`; counts 24 to
26). Pressure: every settled outcome adds how far it was from what its record told, in spreads (4 at most); a kind never met adds 4. Asleep the
mind is driven through `slpN` short runs drawn from the library by worth (how often the kind is met times the lead of its best skill over acting
freely), the kind's centre as the senses, the skill's mean outcome as what each act brought. The store itself is the library, saved with the
mind; nothing is reset. Sleep between fights only was dropped by the user; only pressure triggers it.

Unit probe (`scratchpad p4.py`: 6 situations, 31 acts, one best act each, 3000 thoughts, seeds 1 to 4; score with the library, and how often the
mind ALONE then picks the best act):

| version | with the library | the mind alone |
|---|---|---|
| no sleep | 0.79, 0.79, 0.82, 0.79 | 0.19, 0.09, 0.20, 0.18 |
| sleep, each dream an episode with an end | 0.58, 0.75, 0.65, 0.71 | 0.21, 0.01, 0.02, 0.02 |
| sleep, the dreams one stream (as built now) | 0.82, 0.77, 0.79, 0.78 | 0.03, 0.07, 0.07, 0.12 |

The trigger works (5 to 6 sleeps in 3000 thoughts at `slp=300`). **The consolidation FAILS**: the mind alone does not prefer the stored acts more
after sleeping (less, if anything). Why, most likely: in a dream every act is driven and every outcome is the good one, so the value learns to
expect it and the policy gets no difference to learn from. A driven replay cannot write a choice into the weights; it needs a step that says
"this act, here" directly (imitation: the kernel's self-imitation path `sil`, or a cross-entropy step toward a token on given senses).

**Growth** (`kinds=256` with `inh=8`: a new kind begins with the nearest kind's records counted as 8 tries at most). Probe (`p5.py`: 24 situations,
6000 thoughts, seeds 1 to 4), score with the library: 16 kinds 0.87, 0.83, 0.83, 0.84; `kinds=256` 0.75, 0.80, 0.78, 0.79; `kinds=256,inh=8`
0.85, 0.72, 0.70, 0.73 (105 to 117 kinds formed). **FAILS**: more kinds thin every record and inheriting does not make up for it. Not raised.

Both stay in the code, off unless asked for (`slpN=0`, `inh=0`: the same acts as before). A library file saved by an older build does not load in
this one (the struct grew); the minds do.

## 7. Sleep that consolidates: the direct imitation step (built, probe PASS)

**Kernel** (`brain4_kern.h`, `b4k_step` mode 2, `b4k_learn` way 3; `b4_imitate` in `brain4.h`): on given senses, in the state the mind is in, a
given act is made likelier by one direct step of the policy (for a choice: the slope of the logarithm of that option's chance, so the other
options fall as it rises), times a weight (5 at most; under 0, down to -1: less likely). With no act given every choice is drawn toward even
chances. It is not a thought of its life: window, state, value and models are untouched, and what it was fed is put back. A mind that is never
asked acts as before (the working block grew by one row; nothing kept changed, saved minds load).

**Sleep** (`b4s_sleep`), `slpN` times: a kind drawn by worth (meetings times the lead of its best skill over acting freely), only where that
lead is sure (`slpZ` 3 standard errors); each act of the best skill imitated on the kind's centre with the lead in spreads as the weight
(`slpW`); and the contrast (`slpC` 1, default): one skill of the kind that brought LESS than acting freely made less likely, and one kind where
nothing is sure yet (drawn by meetings) kept open. The driven dream of section 4 is gone.

**Pressure** (changed): each settled outcome adds its distance from its record in spreads OVER the tries the record already stands on (a new
kind 4). The old measure (the distance alone) is 0.8 at every try of a calibrated record for ever: a schedule, not a pressure.

**What each part does** (the bandit of section 4 made honest: `p4.py` gave every situation the SAME best act, so its table read one act, not
six; `fight/probe_sleep.py`: 6 situations with 6 different best acts, 31 acts, 3000 thoughts; tuning seeds 1 to 16):

| version | with the library | the mind alone |
|---|---|---|
| no sleep | 0.59 | 0.13 |
| imitation of the best skill only (64 dreams; 256 dreams) | 0.54; 0.65 | 0.23; 0.25 |
| and the worse skill made less likely, 256 dreams | 0.58 | 0.58 |
| the same over a life of 9000 thoughts | 0.66 (no sleep 0.79: a LOSS) | 0.66 |
| and unsure kinds kept open, 9000 thoughts | 0.81 (no sleep 0.79) | 0.46 |

The loss at 9000 was the sleep closing the mind: the act learned for one situation spread to situations where the library had found nothing
yet, the mind stopped trying other acts there, and the library forms its skills from what the mind tries (seed 3: two of six situations never
found their act). Keeping the unsure kinds open removes it.

**Verdict of the probe** (rule in the file's head, written before these seeds: in every seed the mind alone better with sleep, by 0.2 or more in
the mean, the waking score not lower by more than 0.03). Final build (`slpN=256,slp=20`), seeds 33 to 48, never looked at before:

| life | with the library, no sleep / sleep | the mind alone, no sleep / sleep | seeds the mind alone is better | sleeps by thirds |
|---|---|---|---|---|
| 3000 thoughts, 16 seeds | 0.47 / 0.54 (pair +0.07, se 0.04) | 0.15 / 0.45 (pair +0.31, se 0.04) | 16 of 16 | 5.7, 2.3, 1.6 |
| 9000 thoughts, seeds 33 to 40 | 0.72 / 0.73 | 0.11 / 0.49 (pair +0.38) | 8 of 8 | 9.8, 3.5, 3.1 |

**PASS.** Before the pressure change (`slp=300`, the old measure), seeds 17 to 32: 0.43 / 0.53 with the library, 0.11 / 0.55 alone (16 of 16);
the first four fresh seeds (5 to 8) alone read a waking loss (0.55 / 0.44) that 28 more seeds did not bear out: four seeds do not carry the
waking clause (its spread a seed is about 0.15).

**Known limits**: a skill of several acts is imitated on one centre (the acts told apart by the act before only); the mind alone reaches about
half of the library's score, not all of it; the sleep still comes about every 10 rounds' worth of runs when nothing is new (a record stands on 64
tries at most, so its latest try always weighs 1/64).

## 8. The rule `skill-fight-sleep` (written before its lives)

- **Question**: does sleep by pressure make a kept brain fight better, and does it put the library's skill into the mind's weights in a real fight?
- **Arms**, side by side on one machine, the same seeds, one difference: `stackW` (nothing reset, no sleep) and `sleepW` (the same with
  `slpN=256,slp=20`). `run_sleep.sh SEED 8 100 sleep-BOT BOT`: 8 fights of 100 rounds (fight l: game seed + 100 (l - 1)), then each arm's
  MIND ALONE (the kept mind, no library) 30 rounds more (game seed + 900).
- **Lives**: bots TeraThunder and ERHEA_PI; fresh seeds 29, 30 (two seeds first; a third, 31, only where a difference shows).
  (Run with the rule `skill-fight-need`'s arm beside them, section 11: `run_sleep.sh SEED 8 100 sn-BOT BOT 30 needW`, three arms on one machine. The first four jobs, 1257 to 1260 with two arms, were cancelled while still queued, before any life.)
- **Verdict** (`fice_sleep_verdict.py`), the pair `sleepW` less `stackW` in health a round: with the library BETTER (WORSE) if over fights 2 to 8
  the pair is over 0 (under 0) in every seed and at least 20 in the mean; the mind alone CONSOLIDATED by the same test on the 30 rounds alone.
  Read beside it: the pair on the first third of fights 2 to 8, the sleeps and dreams by fight, `stackW` and `sleepW` by the rule `skill-fight-stack`.
- **Decides**: BETTER: sleep goes on wherever the library is kept (`run_series.sh`, the demo). CONSOLIDATED and not WORSE: sleep is the base
  for the memory that grows (the library may then evict what the mind holds). WORSE: off in fights; the dreams are read (which kinds, which
  acts, how the mind's own runs change after a sleep). Nothing shown: a third seed only if a pair is over 20 in one seed.
- **Cost**: TeraThunder about 7 s a round, 830 rounds: 1.7 h a job; ERHEA_PI about 30 s: 7 h. Four jobs of 8 threads, about 17 machine hours, under 3 USD each of free credits.
- **Smoke before them (PASS)**: 2 fights of 4 rounds against PyThunder, seed 3: fight 1 the same in both arms to the digit (-237.8: no sure
  skill yet, 3 sleeps with no dream), fight 2 `sleepW` 5 sleeps, 256 dreams, pressure and library carried; the mind-alone fights and the verdict ran.

## 9. Verdict of the rule `skill-fight-stack`

**TeraThunder (jobs 1244 to 1246, seeds 26 to 28, 8 fights of 100 rounds; every life whole; fight 1 the same in both arms to the digit).**

| arm | seed | rounds won, fights 1 to 8 | slope | first third: fight 1, then fights 7 and 8 | mean step at a fight's start | by the rule |
|---|---|---|---|---|---|---|
| `tsW` (library new each fight) | 26 | 0 11 47 11 15 19 0 1 | -1.52 | -279, -248 | -128 | no |
| | 27 | 3 17 30 17 77 33 3 21 | +1.49 | -259, -217 | -162 | yes |
| | 28 | 26 1 1 3 6 58 5 37 | +3.23 | -224, -159 | -105 | yes |
| `stackW` (nothing reset) | 26 | 0 2 17 18 41 49 40 48 | +7.68 | -279, -45 | +16 | yes |
| | 27 | 3 4 13 16 21 35 54 54 | +8.07 | -259, 0 | +19 | yes |
| | 28 | 26 41 52 55 59 49 52 36 | +1.43 | -224, +4 | +3 | yes |

- **`stackW` STACKS (3 of 3)**; `tsW` STACKS by the letter (2 of 3), as the rule was known to be easy, but it does not hold what it wins: every
  fight begins 105 to 162 health a round under where the last one ended, and its rounds won go up and down (47 then 11; 77 then 3).
- **`stackW` holds**: a fight begins where the last ended (+3 to +19), and the first third rises from about -250 in fight 1 to about 0 by fights 7 and 8.
- **The pair `stackW` less `tsW`, first third of fights 2 to 8**: +147, +122, +224 health a round (seeds 26, 27, 28); over all rounds of those
  fights +83, +23, +159. One sign in every seed.
- **Cause and fix confirmed against this bot**: the fight's skill was in the library that the series threw away. Seed 28 flattens from fight 3
  (52 55 59 49 52 36): the second ceiling of the STATE block, the question of the rule `skill-fight-need`.
- **Decided by the rule**: the library is kept from fight to fight everywhere (`KEEPLIB` in `run_series.sh`, the demo) once ERHEA_PI is read.

**ERHEA_PI (jobs 1241 to 1243)**: not yet read.

## 10. Memory that grows by need (built, probe PASS)

**Section 4's growth verdict is withdrawn.** Its probe (`p5.py`) gave all 24 situations the same best act, so 16 kinds could lose nothing. With
24 different best acts (`fight/probe_grow.py`, 6000 thoughts, seeds 1 to 4) the fixed 16 kinds score 0.19 in the last third, `kinds=256` 0.41
(about 110 kinds), `kinds=256,inh=8` 0.28: finer kinds help; what plain `kinds=256` does wrong is form its kinds from the senses' noise.

**Built** (`brain4_skill`: `need=1`, `base` 16, `kinds` the whole room, `needZ` 5; counts 27 to 29): only `base` kinds are formed from the senses'
distance. For each kind and each first act, what the runs brought is summed against where in the kind they began; when the two go together
along one sense beyond chance (the same act brings different things in two parts of the kind) the kind is split in two along that sense. The
halves begin with the kind's records counted thin (4 tries) and move to their own centres; the kind stays above them as the way in (coarse
kinds first, then down the halves). When the room is full the pair of halves worth least (meetings times the best skill's lead over acting
freely; nothing if both hold the same best skill), once met 4 windows, is merged back into its kind with pooled records. A split adds sleep
pressure as a new kind does; the sleep skips kinds that have halves. Off (`need=0`): the same acts as before to the bit (checked by hash).
One sum over all acts found nothing (a kind holding 20 situations: t 4.4 after 2000 runs); for each first act apart a split shows in about 25 runs.

**Probe** (rule in the file's head, written before the fresh seeds: last third over the fixed 16 kinds' in 3 of 4 seeds and by 0.05 in the mean,
whole life not lower by more than 0.02):

| life, seeds | fixed 16 kinds | `need=1,kinds=64` | `kinds=256` | `need=1,kinds=24` |
|---|---|---|---|---|
| 6000 thoughts, seeds 1 to 4 (tuning) | 0.19 | 0.36 (37 places) | 0.41 (110) | |
| 6000 thoughts, seeds 5 to 8 (fresh) | 0.27 | **0.45** (4 of 4; 36 places) | 0.35 (3 of 4; 122) | |
| 18000 thoughts, seeds 1 to 4 | 0.32 | 0.65 (61 places) | 0.64 (122) | 0.43 (room for 4 pairs: 23 splits in seed 1, so merging runs) |

**PASS.** By need doubles the fixed library and equals or beats plain `kinds=256` with a third to a half of the places. **Limits**: it uses more
places than the 24 situations need (some splits are of noise; they are the first merged); one split is along one sense only; nothing is on disk
yet (the room is a setting); the split sums cost 64 x (3 senses + 3) floats a kind.

## 11. The rule `skill-fight-need` (written before its lives)

- **Question**: is the second ceiling (16 kinds all formed by round 10 of the first fight, later fights hold and do not climb) the library's size?
- **Arms**: `stackW` (16 kinds) and `needW` (the same with `need=1,kinds=64`), side by side with `sleepW` in the jobs of section 8, the same seeds.
- **Verdict** (`fice_sleep_verdict.py DIR BOT 8 SEEDS stackW needW`): the pair `needW` less `stackW` as in section 8 (BETTER or WORSE: every
  seed one sign over fights 2 to 8 and 20 health a round in the mean). Read beside it: splits, merges and kinds in use by fight (do splits go
  on after fight 1?), and `needW` by the rule `skill-fight-stack` (does it climb where `stackW` holds?).
- **Decides**: BETTER: `need=1` goes on with the kept library, then the two together (sleep and need) as one arm. Not shown and splits few: the
  fight's kinds are not what limits it; the ceiling is looked for in the skills (two acts long) and the mind. WORSE: off; the splits are read.
- **Cost**: none beyond section 8's but the third arm on the same machines (ERHEA_PI: 16 GB asked for three games).
- **Smoke (PASS)**: 2 fights of 4 rounds against PyThunder, seed 3: the first third as `stackW`'s (-225) until the first split, 1 split in fight 1,
  2 by the end of fight 2 with the library saved and loaded between (20 places, 18 kinds in use), level as the other arms' (-211, -234).

## 12. Verdicts against TeraThunder, rules `skill-fight-sleep` and `skill-fight-need` (jobs 1261, 1263; seeds 29, 30; 8 fights of 100 rounds)

Rounds won per fight (fights 1 to 8), from `fice_stack_verdict.py`; pair = health a round, fights 2 to 8 (first third of those fights).

| arm | seed | rounds won | first third by fight | step at a fight's start |
|---|---|---|---|---|
| `stackW` | 29 | 3 13 8 11 20 48 64 65 | -284 -128 -182 -127 -98 -99 +61 +47 | +14 |
| | 30 | 68 90 99 93 96 97 88 82 | -48 +156 +250 +185 +266 +257 +213 +170 | -8 |
| `sleepW` | 29 | 2 31 43 31 52 73 64 57 | -272 -116 -41 -3 -55 +45 +14 +8 | -21 |
| | 30 | 1 0 23 62 66 56 73 76 | -276 -254 -125 -72 +181 +30 +139 +152 | +10 |
| `needW` | 29 | 3 27 71 68 47 79 84 86 | -266 -126 +53 +57 +4 +139 +108 +206 | +1 |
| | 30 | 76 90 99 95 92 99 100 99 | -76 +265 +246 +249 +188 +277 +261 +246 | +3 |

All three arms STACK (2 of 2 seeds each), by the rule `skill-fight-stack`.

- **`skill-fight-sleep` (library)**: pair `sleepW` less `stackW` over fights 2 to 8 +78 (s29), -187 (s30); first third +54, -207. Signs differ: **NO-DIFFERENCE-SHOWN**.
  Seed 30 differs at fight 1 already (stackW won 68, sleepW 1, needW 76; in seed 29 fight 1 is close in all arms): stackW's seed 30 is an unusually easy
  line (+89 in fight 1, 82 to 99 won later), so the -187 is sleep's slower start there, not a loss it makes later (fights 7 and 8: -31, +2). Pair is over 20 in one seed, so by the rule a third seed (31) is allowed.
- **Mind alone, 30 rounds after fight 8**: s29 stackW -186 (won 4), sleepW -156 (won 1), pair +30; s30 stackW -285 (won 0), sleepW -66 (won 11), pair +219.
  Over 0 in both seeds, mean +125 (over 20): **CONSOLIDATED**. Sleep puts fight skill into the mind's weights; the stackW mind alone has none.
- **`skill-fight-need` (library)**: pair `needW` less `stackW` +134 (s29), +35 (s30), mean +84, one sign in both seeds, over 20: **BETTER**. First third +138, +34.
  Climb: needW goes on after fight 1 where stackW holds (s29 fights 3 to 8: 71 68 47 79 84 86 against 8 11 20 48 64 65; s30 up to 99 to 100 won). Splits continue
  after fight 1 (4 to 79 splits by fight 8, merges from fight 4, 40 kinds in use at the cap): the library's size was part of the second ceiling.
  Mind alone for needW is not part of the rule (only stackW, sleepW minds were run): not read.
- **Decides (TeraThunder only; ERHEA_PI pending)**: `need=1` goes on with the kept library. Sleep is CONSOLIDATED and not WORSE: it is the base for the memory
  that grows, but BETTER is not shown for the library, so seed 31 for sleep. The combined arm (`sel=1,slpN=256,slp=20,need=1,kinds=64`) against `needW` waits for ERHEA_PI (1262, 1264) and seed 31.
- **Pending**: ERHEA_PI jobs 1241, 1242 (rule `skill-fight-stack`) and 1262, 1264 (rules sleep and need). Final verdicts need them.

## 5. Jobs

- **1241 to 1246** (`stack-ERHEA_PI`, `stack-TeraThunder`, seeds 26 to 28; rule `skill-fight-stack`, arms `tsW stackW`), submitted 2026-11-19 15:23 at
  1446e037 (smoke PASS). Read: `python3 native/fight/fice_stack_verdict.py native/results/fight/stack-BOT BOT 8 26,27,28 tsW stackW`. Verdict: section 9.
- **1261, 1263** (`sn-TeraThunder`, seeds 29, 30; 3.5 h each) and **1262, 1264** (`sn-ERHEA_PI`, seeds 29, 30; 9 h each, 16 GB), submitted 2026-11-19
  about 16:35 at 1bb53b12: `run_sleep.sh SEED 8 100 sn-BOT BOT 30 needW`, arms `stackW sleepW needW` side by side, then the mind alone of `stackW`
  and `sleepW` (30 rounds). The job prints both verdicts at its end; over both seeds:
  `python3 native/fight/fice_sleep_verdict.py native/results/fight/sn-BOT BOT 8 29,30` (rule skill-fight-sleep) and the same with `stackW needW`
  after it (rule skill-fight-need); `fice_stack_verdict.py native/results/fight/sn-BOT BOT 8 29,30 stackW sleepW needW` for the climb.
- The queue packs the WORKING TREE when a job starts, not a commit: keep `native/src` and `native/fight` building and unchanged in meaning
  while a job of this line is queued.

## 6. Handoff (2026-11-19, about 16:40)

1. **Read 1241 to 1246** when `BATCH-DONE` for `stack-TeraThunder` and `stack-ERHEA_PI` is in the inbox; write section 9 by the rule of section 3
   (STACKS or not for each arm and bot; the mean step at a fight's start; the pair `stackW` less `tsW` on the first third of fights 2 to 8:
   the verdict script prints the first thirds of every fight, the pair is their difference over fights 2 to 8, seed by seed).
2. **Read 1261 to 1264** by sections 8 and 11 (lines in section 5). Third seed (31) only where a pair is over 20 in one seed. If `sleepW` is
   BETTER or CONSOLIDATED and `needW` BETTER: one arm with both (`sel=1,slpN=256,slp=20,need=1,kinds=64`) against the better of the two.
3. **Known weak points, in the order worth fixing**: (a) sleep imitates a skill of several acts on one centre (store with each skill the senses
   its later acts began on); (b) the steady trickle of pressure (a record's latest try always weighs 1/64) still brings a sleep about every 10
   rounds when nothing is new: subtract the calibrated share (0.8 / window) if the fights show sleeps that dream the same kinds; (c) by need
   splits along one sense and over-splits (36 places for 24 situations): judge a split like a challenger after 2 windows and merge it back if
   its halves hold the same best skill; (d) the store on disk, never reset (the user's design: memory/sleep-pressure.md), worth-based forgetting
   beyond `kinds` places; (e) `b4_imitate` on the GPU path runs on the CPU after `b4_host` (not yet tried on a mind kept on the GPU).
4. **Probes** (laptop, minutes): `python3 native/fight/probe_sleep.py native/build2/libbrain4.so SEEDS` and `probe_grow.py LIB SEEDS "name=settings"`.
   Seeds used: sleep 1 to 16 tuning, 17 to 48 verdicts; grow 1 to 4 tuning, 5 to 8 verdict. Fights: 3 (smokes), 26 to 28 (stack), 29, 30 (sleep and need).
   Four seeds do not carry a waking-score clause in these bandits (spread about 0.15 a seed): use 16.

## 13. `skill-fight-stack` against ERHEA_PI: the verdict of seeds 26 to 28 as the files give it, and seeds 31 to 33 (written 2026-11-20 before their lives; for the paper's 5 seeds a cell)

- **Seeds 26 to 28, read from `native/results/fight/stack-ERHEA_PI` with `fice_stack_verdict.py` (jobs 1241 to 1243; not lived again, strict rule 14)**: `stackW`
  STACKS 3 of 3. Rounds won of 100 over the 8 fights: 39 90 97 95 97 99 99 100 (slope +5.71), 50 89 78 96 93 97 99 89 (+4.49), 79 85 85 93 94 83 82 88 (+0.51);
  the last two fights' first third +273, +227, +167 health a round against fight 1's -257, -171, +132; mean step at a fight's start -1, -2, -5.
- **New lives**: the `stackW` arm alone (the one new thing: the seeds), `run_stack.sh S 8 100 stack-ERHEA_PI ERHEA_PI stackW` for S = 31, 32, 33 (fight l has game seed S + 100 (l - 1)),
  8 fights of 100 rounds, sync mode, settings and build as section 3 (this branch as it stands). `tsW` is not lived for these seeds, so the pair is read on 26 to 28 only.
- **Rule (section 3's, per seed, unchanged)**: a seed is yes if the slope of rounds won over the 8 fights is over 0 AND the mean first third of fights 7 and 8 is over fight 1's.
  **Over the six seeds `stackW` STACKS if 4 of 6 are yes** (section 3's 2 of 3, kept in proportion); the three new seeds are also given alone. Reported whatever they are.
- **Known limit, stated with the result**: ERHEA_PI searches by its own clock, so its strength moves with the machine. Seeds 26 and 27 ran on the server beside another arm, 28 on
  Google beside another arm; 31 to 33 run on AWS 8-vCPU spot machines with one arm alone, so the bot has more free cores than before (if anything a stronger bot).
- **Cost**: one arm, 800 rounds at 16 to 30 s: 3.5 to 7 h a seed on 8 vCPU, about 0.13 USD an hour spot: under 1 USD a seed of the AWS credit; `--max-usd 2` each.

