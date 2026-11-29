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
| **v4_meta3, guarded settings D with `exWhole=1` (the recommended way; second measurement, below)** | **0.358** | **0.737** | 0.777 | 0.781 |
| v4_meta3, guarded settings D without `exWhole` | 0.325 | 0.714 | 0.668 | 0.675 |
| v4_meta3, evolved settings with `exWhole=1` | 0.360 | 0.627 | 0.609 | 0.411 |
| v4_meta3, `b4_load_pretrained` with `exWhole=1` | 0.324 | 0.710 | 0.739 | 0.718 |
| v4_meta3, `lr=0` | 0.178 | 0.406 | 0.912 | 0.726 |
| v4_meta3_plain, `b4_load_pretrained` | 0.276 | 0.772 | 0.740 | 0.708 |
| v4_meta3_plain, gated fast links | 0.243 | 0.796 | 0.879 | 0.670 |

How to load:

- **Recommended (v4_meta3)**: `b4_load_path`, then `b4_retune(b, D)` and `b4_fast_clear(b)`, with D =
  `"frz=1,lr=0.000104,fast=32.11,ent=0.01268,ext=9.02,cPred=0.8655,cVal=3.296,noise=1.456,ar=1.671,gamma=0.98837,lam=0.92093,every=3,clip=1,fastF=2.235,slowK=0.9914,cons=2.71,kap=0.0006928,exWhole=1"`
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
