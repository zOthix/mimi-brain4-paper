# Pretrained brain v4 minds

A mind file (`.b4`) is a generic libbrain4 file: settings, action spec, and every float the mind keeps. It knows nothing of the game.

## v4_meta3.b4 (the standard mind), v4_meta3_plain.b4 (2026-11-15; native/findings/brain_v4_meta3.md)

`v4_meta3.b4`: recognition on a shared core (`ex=4,rec=1,recMerge=1,recHys=1,recS=0,exShare=1`), meta-trained on the ten training
families and `pairs*3`, 128 lives as one learner, 200 stretches of 3,000 thoughts (group 0 of a six-learner run, 101 minutes for
all six on a free GPU; seeds 400000). 420 KB. `v4_meta3_plain.b4`: the plain brain, the same families (seeds 350000), 389 KB.

96 lives a family (seed sets 700000-720000 held-out, 800000-820000 training); Harlow is near transfer (pairs is in training):

| mind, way of living | held-out 10 | training 10 | Harlow trial 2 | memory |
|---|---|---|---|---|
| v4_meta2, `b4_load_pretrained` (the old standard) | 0.205 | 0.790 | 0.504 | 0.908 |
| **v4_meta3, evolved settings** | **0.343** | 0.610 | 0.542 | 0.393 |
| v4_meta3, `b4_load_pretrained` | 0.291 | 0.685 | 0.672 | 0.691 |
| **v4_meta3, guarded settings D with `exWhole=1` (the recommended base; second measurement, below; with EVO, self-imitation in life and the whole-life failure memory on top it is the recommended way now, below)** | **0.358** | **0.737** | 0.777 | 0.781 |
| v4_meta3, guarded settings D without `exWhole` | 0.325 | 0.714 | 0.668 | 0.675 |
| v4_meta3, evolved settings with `exWhole=1` | 0.360 | 0.627 | 0.609 | 0.411 |
| v4_meta3, `b4_load_pretrained` with `exWhole=1` | 0.324 | 0.710 | 0.739 | 0.718 |
| v4_meta3, `lr=0` | 0.178 | 0.406 | 0.912 | 0.726 |
| v4_meta3_plain, `b4_load_pretrained` | 0.276 | 0.772 | 0.740 | 0.708 |
| v4_meta3_plain, gated fast links | 0.243 | 0.796 | 0.879 | 0.670 |

How to load:

- **Recommended (v4_meta3)**: `b4_load_path`, then `b4_retune(b, D)` and `b4_fast_clear(b)`, with D = `B4_RECOMMENDED_D` of
  `native/src/brain4_recommended.h` (the one copy since 2026-11-25; `b4_recommended()` gives D with self-imitation and thaw=8, and
  `native/tools/b4-recommended.sh D` prints it for scripts)
  (`GDB` in tools/meta4-ways.sh plus `exWhole=1`: a new expert starts as a whole copy. Found by `tools/b4-evolve.mjs` on a
  validation split with a guard that match, pairs and sequence must not fall; chosen on validation and guard before the held-out
  table was run; native/findings/brain_v4_meta5.md). It has the evolved settings' held-out score and keeps what the core knows:
  match 0.94, sequence 0.93, memory 0.78, and the best training score of any way measured. The rows with `exWhole` and D are a
  second measurement on the same seeds (run m5-confirm2/3; there the evolved settings alone gave 0.344 / 0.616 and
  `b4_load_pretrained` 0.294 / 0.688). About half of `exWhole`'s held-out gain is Harlow (near transfer).
- **Add `thaw=8,thawK=300` to D (confirmed 2026-11-15 on blocks kept for it; native/findings/brain_v4_meta5.md, section 13)**:
  `b4_retune(b, D ",thaw=8,thawK=300")`. Under `frz`, the links into the core from senses this mind never used when it was
  raised (their step's moments are still exactly 0; `b4_retune` marks them; for v4_meta3: `AUX`, `LX`, `LY`, `DEMO`, `DEMO_R`)
  go on learning in life at 300 times the step. Nothing names a sense or a task, and a life in which no new sense fires is the
  frozen life to the last bit. In single-family lives of 12,000 thoughts, 96 lives a family on seed blocks 760000-780000:
  held-out 0.436 against D alone's 0.368 (standard error 0.006 each; ahead in all three blocks by 0.066-0.070), training the same
  (0.717). **The whole gain is one family**: observe 0.000 to 0.685 (0.023), 94 of 96 lives reaching its criterion; the other 19
  are unchanged (tool and distract stay at 0). With the pairing below: 0.457 against 0.393, training 0.719 both, observe 0.642
  (0.026). Fresh seeds, not fresh families; `thawK` 100 does about as well. The marks are in the mind's link mask, so a saved mind keeps them (not measured: what a mind saved after such a life carries over).
- **Best measured, two ways chosen as it lives (v4_meta3)**: load and retune with D as above, then hand the mind to the arbiter
  with the planner off and give it EVO (below) as a second way: `B4M *m = b4m_adopt(b, plan, mset, seed)` with `force=1` in the
  arbiter's settings, `b4m_ways(m, NULL, EVO)` (the second way inherits the first's `thaw`), then `b4m_step` (native/src/brain4_modes.h; gym: `B4M_WAY2="$EVO" b4_gym_lib
  --arm modes --mset force=1`, arm `dbe` of tools/recog7-ways.sh). It lives D, tries EVO in blocks of 256 thoughts and keeps
  whichever brings more, at no extra compute: EVO ends up lived in 15-30% of thoughts. Against D alone, in single-family lives
  of 12,000 thoughts: held-out 0.391 against 0.370 on blocks kept for the confirmation (96 lives a family; ahead in all three
  blocks) and 0.381 against 0.353 on the standard blocks (72 lives), training level (0.720 / 0.722 and 0.731 / 0.728); it gains
  the open fields (detour 0.12 to 0.27, forage 0.40 to 0.58, water maze 0.55 to 0.65), keeps match (0.93) and gives up some
  memory (0.76 to 0.66) and Harlow (0.66 to 0.58). D alone (`b4_retune` only) stays the simple way.
- **Recommended way of living now (2026-11-17), the best measured: the two ways above, with self-imitation in life**
  (native/findings/brain_think.md, sections 6 to 10; merged into the core line `playmix-brain4-meta4` from `playmix-brain4-sil`
  70009b13: `B4Set sil` and `b4_with_sil` are in libbrain4; `sil` is 0 by default, so it is on only when asked as below, and
  with it off a mind gives the same bits as before the merge). The mind keeps up to 4
  of the best stretches of its present life and now and then lives one again as a teacher of what learns in life (the fast
  links and what is thawed); nothing is carried from one life or problem to the next (`b4_fast_clear` empties them).
  `b4_load_path`; `B4 *w = b4_with_sil(b, 4)` (room for the stretches; the old mind is then freed); `b4_retune(w, D
  ",thaw=8,thawK=300,silP=0.025,silW=0.05,silV=0.01")` (`silD` stays 0.03); `b4_fast_clear(w)`; then the arbiter and
  `b4m_ways(m, NULL, EVO)` as above (EVO inherits the stretches' settings). Gym: the same command with
  `--set "$D,thaw=8,thawK=300,sil=4,silP=0.025,silW=0.05,silV=0.01"` (native/gym/meta5-silconf.sh).
  **On by default in the scripts since 2026-11-17**: wherever the scripts define D (native/gym/meta5-toolcause.sh, -toolwarm.sh,
  -newsense.sh; tools/meta4-ways.sh's `D`, used by tools/recog7-ways.sh's `gdb`, `dbf`, `dbe` and tools/meta5-kinder.sh), D and
  D-then-EVO now carry `sil=4,silP=0.025,silW=0.05,silV=0.01`. **`DWAY=nosil`** (tools/meta4-ways.sh: `D_NOSIL`) gives D as it was
  before, D_nosil, with the same bits: every result published before 2026-11-17 that used D is reproduced by running its script
  with `DWAY=nosil`. The SIL comparisons themselves (meta5-sil.sh, -sillife.sh, -silconf.sh) set `DWAY=nosil` on their own, since
  their arms name self-imitation explicitly. Raising stays without it: `sil` is 0 in the library's defaults and no raising script
  (`--curric`, `--save`) sets it (at a raising's strength it was a closed negative, section 7). On the benchmark's lives
  (native/findings/brain_v4_meta5.md, section 21) it raised all three raisings of the recipe in both ways: held-out ten
  0.442 against 0.432 (D then EVO, thaw) and 0.427 against 0.416 (D, thaw), mean of three raisings, `sil-bench` PASS. The library itself is unchanged:
  `b4_load_pretrained` and `b4_retune` turn on nothing by themselves; a program of its own asks as above.
  Evidence: confirmed on six blocks never used before (910000-940000, 960000, 970000; 192 lives a family, 22 families, lives of
  12,000 thoughts, CPU, both arms in one job; rule written before the run, `sil-confirm` PASS): held-out 10 **0.458 (0.004)
  against 0.441 (0.005)**, +0.018 (se 0.006), ahead in all six blocks; training 10 0.722 against 0.722; Harlow 0.584 to 0.634
  (+6.7 se), reversal +3.1 se, bandit4 +2.6 se, water maze 0.628 to 0.675 (+2.0 se); no family of the 22 more than 2 se down
  (the largest: forage 0.624 to 0.588, -1.3 se). Before it, on the tuning blocks with D alone (96 lives): v4_meta3 0.426
  against 0.418 and Harlow +4.4 se. Limits: one mind; a third of the held-out gain is Harlow (near transfer); these settings
  are a tenth of the first guess and were not tuned further; at ten times this strength in a raising it destroyed the mind
  (section 7), so do not raise `silP` or `silW` without measuring. Cost: about one more learning pass in ten.
- **Recommended way of living now (2026-11-18): the way above, with a whole-life memory of what failed beside the mind**
  (native/findings/brain_v4_failmem.md; `native/src/brain4_fmem.h`, header only, merged into the core line
  `playmix-brain4-meta4` from `playmix-brain4-failmem`). A small table beside the mind, nothing inside it: no new sense, no
  link changed, the reward the mind feels unchanged. It remembers, for the whole life, the acts after which nothing that is
  sensed changed (the body held by a wall or an edge) and the acts that were followed by a felt loss, keyed by what was
  sensed there, and leans the next act at the same key away from them. Where it holds nothing it passes the acts to the
  last bit. In C, after the mind is loaded as above:
  `B4FSet s = b4f_set_life(); s.skip = 1u << 6 | 1u << 7;` (the settings `pos=0,keep=1,slots=65536,k=1.5`; `skip`: the senses
  that are outcomes and not where the mind is, here the felt reward's two, GO_RP and GO_RN) `B4F *f = b4f_new(24, 3, s);`
  then each thought `const float *u = b4m_step(m, obs, rew, 0); b4f_map(f, obs, rew, u, a);` and the world is given `a`
  (`rew` the reward of the last act); `b4f_reset(f)` at a new life. **With a body map** (brain4_body.h: plv5, bornr5) the
  store goes after the map and the map must be told the act that was sent: `b4y_map_gated(y, obs, u, g, ya);
  b4f_map(f, obs, rew, ya, a); b4y_sent(y, a);` (untold, the map learns a wrong act for the movement it sees: its explained
  share falls 0.95 to 0.89 behind walls). Gym: `B4_FMEM="pos=0,keep=1,slots=65536,k=1.5"` with `--arm modes` (and
  `B4_FMEM_AT=tell` with `B4_BODY`).
  **On by default in the scripts since 2026-11-18**: wherever the scripts define D (native/gym/meta5-toolcause.sh,
  -toolwarm.sh, -newsense.sh; tools/meta4-ways.sh's `FMD`, used by tools/recog7-ways.sh's `gdb`, `dbf`, `dbe`), D and
  D-then-EVO now carry the store; in meta5-toolcause.sh an arm with a body map carries it with the map told.
  **`FMWAY=nofm`** gives every way as it was before, with the same bits: every result published before 2026-11-18 that used
  D with self-imitation is reproduced by running its script with `FMWAY=nofm` (and those from before 2026-11-17 with
  `DWAY=nosil FMWAY=nofm`); one arm alone: `FMEM_arm=0`. The store's own comparisons (native/gym/failmem.sh) set
  `FMWAY=nofm` themselves, since their arms name it. Checked at the merge (CPU, to the last digit): `FMWAY=nofm` gives the
  stored arms without a store under D, D then EVO and plv5, and D without self-imitation as measured before (lived on
  other machines); on one machine the default gives the same lives as the store named by hand under each of the three ways.
  **Across machines the store's lives are not the same to the last digit in the field families** (the cued families are):
  the confirmation's `fmT` arm lived on Google gives detour 0.373 and wallgrid 0.495 for a block, the same block on the
  laptop 0.358 and 0.473 (the maze and Harlow the same digits). The store calls the C library's `tanhf`, `atan2f`, `cosf`,
  `sinf`, whose last bit differs between systems (read from the code, not traced further); the mind itself does not. So
  arms to be compared with a store must live in one job on one machine, as every read here did. **Raising stays without it**, and so does the gym's
  plain `--arm v4` (the GPU evaluations): the store is wired only into `--arm modes`, the lives the arbiter leads; the
  library turns nothing on by itself (`b4_load_pretrained`, `b4_retune` are unchanged).
  Evidence, each under a rule written before its lives, on blocks no line had lived (lives of 12,000 thoughts, CPU, every
  arm of a mind in one job; `failmem-tuned`, blocks 2160000-2180000): held-out 10, mean of three raisings of the recipe,
  **D then EVO 0.432 to 0.491 (+0.059; each raising +0.056 to +0.060), D 0.424 to 0.487 (+0.063), plv5 0.485 to 0.546
  (+0.060, one raising, 192 lives a family)**; training 10 +0.041 to +0.050; no family of the 20 down by 2 standard errors
  under any way. With the first-guess lean of 0.5 (`fmL`) it had passed four reads (+0.019 to +0.033 under D, D then EVO,
  plv5, bornr5k); the lean was the one setting of seven that mattered and was tuned on the tuning blocks only. The gain is
  in the families whose errors are marked by a felt loss or a held body: the maze 0.37 to 0.77, gonogo 0.35 to 0.69, detour
  0.32 to 0.52, cuereward 0.53 to 0.64 (D then EVO). Harlow, the bandits, delay and observe are the same lives to the last
  digit. Kept for the whole life it brings back, after 18,000 thoughts of other mazes, which sides of a maze were wrong
  (first answers right 61% against 54% for the mind alone or a store that fades; `failmem-recall2`).
  Limits: three raisings of one recipe (plv5 and bornr5k one each; bornr5k read only with the lean at 0.5 and its map not
  told); lives of one family; against the weaker lean it gives up a little of sequence (-2.2 se under D) and context
  (-2.7 se under D then EVO), level against no store; when the world changes under the mind it helps where the change is a wall (a wall
  added in mid-life: late failed share 0.32 to 0.21 under plv5, 0.37 to 0.27 under D then EVO) and is level where the
  change is the goal (the water maze's place moved); both on tuning blocks without a rule (section 14 of the findings); **a store that also remembers what
  paid (`pos=1`) is not part of this way**: alone it costs every family whose rule changes (Harlow -16 to -20 se); inside
  the router, on the place specialist only, see brain_v4_failmem.md section 13.
- Widest in open fields at the cost of what the core knows: EVO =
  `"frz=1,lr=0.000265,fast=38.55,ent=0.008498,ext=3.575,cPred=0.7729,cVal=1.303,noise=4.594,ar=1.633,gamma=0.97931,lam=0.87150,every=4,clip=0.7084,fastF=1.718,slowK=0.361,cons=1.873,kap=0.001024,exWhole=1"`
  (found by `tools/b4-evolve.mjs --one` without a guard): forage 0.67, water maze 0.72, detour 0.37 against D's 0.52, 0.56, 0.10,
  but match 0.35, memory 0.41 and Harlow trial 2 0.61. `b4_load_pretrained` is the plain middle way. Do not run this mind with
  `lr=0`: its field tasks live in the fast links.
- Best at the kinds it was trained on, the learning set kept (v4_meta3_plain): `b4_load_path`, then
  `b4_retune(b, "frz=1,lr=0.0003,fastF=3,fg=200")` and `b4_fast_clear(b)` (gated fast links; plain minds only). It loses the maze
  and the water maze; `b4_load_pretrained` keeps those and loses part of Harlow.

To make them again (both come from six-learner runs; alone, a group is the same to the last bit only as group 0):

```
ALL="bandit,reversal,delay,memory,sequence,nav,forage,cuereward,match,gonogo,pairs*3"
native/build/b4_gym_lib --arm v4 --fams "$ALL" --curric 200 --share 4 --life 3000 --n 128 --seed0 400000 --quiet \
    --set "fastF=0,slowK=0,lr=0.003,ex=4,rec=1,recMerge=1,recHys=1,recS=0,exShare=1" --save v4_meta3.b4
```

### The same recipe raised again: v4_meta3_s1.b4, v4_meta3_s2.b4, v4_meta3_s3.b4 (2026-11-17; brain_v4_meta5.md, section 20)

The command above alone with `--seed0` 410000 (`s1`, raised as `born0`), 460000 (`s2`) and 480000 (`s3`); about 21 minutes
each on the laptop's GPU. On the benchmark's lives (held-out ten, 32 lives a family, blocks 700000-720000), D then EVO with
thaw / D with thaw: v4_meta3 0.439 / 0.417, `s1` 0.413 / 0.407, `s2` 0.398 / 0.395, `s3` 0.459 / 0.436. **The recipe's
number is the mean, 0.43 with a standard deviation of 0.03 between raisings**; compare a new recipe on three raisings
against these, not against v4_meta3 alone.

## v4_meta2.b4, v4_meta2_ex4.b4, v4_meta2_pairs.b4 (2026-11-14; native/findings/brain_v4_meta2.md)

`v4_meta.b4` no longer loads (the mind format changed when the add-ons were merged). `v4_meta2.b4` is the same recipe run again
(its training curve is the same to the last digit): held-out 0.134 frozen, 0.201 loaded with `b4_load_pretrained`.
`v4_meta2_ex4.b4`: the same with experts (`ex=4,exGrow=0`); held-out 0.200, no better. `v4_meta2_pairs.b4`: trained further with
the object families weighted and `pairs`, a near neighbour of Harlow; Harlow second-trial accuracy 0.90 with weights frozen
(`b4_retune(b, "lr=0")`), held-out 0.271 with `b4_load_pretrained` (Harlow's row is near transfer for this mind).

## v4_meta.b4 (older; does not load in this build)

Meta-trained on Brain Gym's 10 training families (24 observations, 3 outputs, H=64), 256 lives as one learner, 40 rounds of 10
stretches of 3,000 thoughts (about 90 minutes on a shared GPU). Training efficiency went 0.06 to 0.83. 388 KB. To make it again:

```
native/build/b4_gym_lib --arm v4 --fams train --curric 400 --share 4 --life 3000 --n 256 --seed0 300000 --quiet \
    --set "fastF=0,slowK=0,lr=0.003" --save native/minds/v4_meta.b4
```

Its held-out table is in `native/findings/gym_heldout/v4_meta/` (made by `tools/gym-heldout.sh native/minds/v4_meta.b4 outdir`). Mean
efficiency on the 10 held-out families, 32 lives each: an untrained brain 0.124, this mind with weights frozen 0.134, this mind loaded
with `b4_load_pretrained` 0.201. It is fast at reversals, bandits and rule switches it never saw; it does not form a learning set
(Harlow second-trial accuracy 0.50).

## Loading one

C (link libbrain4; `native/src/brain4.h`):

```c
B4 *b = b4_load_pretrained("native/minds/v4_meta.b4");   // slow weights frozen, fast links on and empty
const float *act = b4_step(b, obs, reward, done);         // obs: 24 floats laid out as native/gym/gym.h's GO_* list
```

Python (`python/brain4.py`, ctypes over `native/build/libbrain4.so`; a full example is `python/example_pretrained.py`):

```python
from brain4 import Brain
b = Brain.load_pretrained("native/minds/v4_meta.b4")
act = b.step(obs, reward)          # obs: 24 numbers, act: 3 numbers in -1..1
```

`b4_load_pretrained` is `b4_load_path`, then `b4_retune(b, "frz=1,lr=0.0003,fastF=3")` and `b4_fast_clear(b)`. This is the way of
living that did best on held-out families. For weights fully frozen (learning only in the recurrent state; a little faster at
reversals, but it cannot learn a maze or a place) use `b4_load_path` and `b4_retune(b, "lr=0")` (Python: `Brain.load(path)`, then
`b.retune("lr=0")`).

Brain Gym: `native/build/b4_gym_lib --arm v4 --load native/minds/v4_meta.b4 --set "frz=1,lr=0.0003,fastF=3" --fams heldout --n 32`.

A mind is tied to its observation layout: this one expects the gym's 24 observations (index 0 a constant 1, 1 a go signal, 2-5 cues
or the left object, 6 and 7 the last reward's good and bad parts, ...; `native/gym/gym.h`). Another project must either present its
task in that layout or meta-train its own mind with `b4_blend` on its own tasks (native/findings/libbrain4_api.md, "Many lives, one
learner").
