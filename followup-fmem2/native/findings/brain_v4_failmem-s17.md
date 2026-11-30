## 17. Failure memory v2: three generic fixes from the paper's E2 learn-why, each learned in her own life (rule `fmem2`, written before any life)

Why (paper worker #10, paper-e1 native/findings/paper_e2_why.md; one mind m3, one block): on the 8 sealed blind families the store hurts (E2: with it 0.067,
without 0.084), because (a) "nothing sensed changed after the act" is counted a failure on every thought where the senses stand still (bandit3 11,473 of 12,000
thoughts); that rule alone off: blind 0.061 -> 0.127, cuemap5 0.151 -> 0.565; (b) failures only (pos=0) pushes away from the best arm's occasional losses where
outcomes are chancy; (c) only act[0..1] are leaned, while bandit3, delaymatch and sequence4 choose by the largest of all three outputs. On the held-out ten the store
is the headline's gain (E1-CURRENT, BATCH 4: fm 0.4633 vs nofm 0.4067, ten raisings), most of it in the maze and the detour, through its wall failures.

Reuse first: the registry (docs/brain-parts.json) has the body map (brain4_body.h, how my acts change my senses) as the natural judge of (a), but the store lives alone
in E1/E2 (no body map in those ways) and the body map is one global act-to-sense map, not per place, so the store's own per-place history is used (the learn-why's
second option). The registry's other "do my acts steer my senses" measure is the modes arbiter's acts_steer_senses (row ways-wctl, FAILED as a gate on
trying EVO): also one number for the whole life, so not used. Registry rows touched: failmem-store (DEFAULT) gets the switches as its v2; failmem-signed (pos=1) is the hand-set form of pc. Earlier variants in git: the signed store (pos=1, section 13) and the fading store (keep 0.9995) are the only paid/fading forms; both were set by hand
for the whole life. The new switches are not knobs: each is a share she counts in her own life; the only constants are the rule of succession's one look (sa) and
the binomial spread's 4 p (1-p) (pc), which are definitions, not tuned numbers.

| switch | what she learns | the failure memory then |
|---|---|---|
| `sa=1` | per place and act sector: how often the act was followed by nothing changed, against her other acts there (pulled toward the whole life's share by one look) | "nothing changed" weighs (this act's still share - the others'), at least 0: about 0 where nothing she does changes what she senses, about 1 at a wall |
| `pc=1` | per place and act sector: paid and failed outcomes of the act right after it | a felt gain is given back with weight max(pos, 4p(1-p)): stored where the same act here both pays and fails, not where it always pays (the tuned pos=0 kept there) |
| `ad=1` | per place, for each output after the first two: scores of acts with it above 0 and not | that output is leaned by k (above - not) / (abs above + abs not): no lean for an output whose two sides fare alike |

Probe (native/tests/b4_fmem2_probe.c, no mind; PASS): P1 still senses: weight of a still act 0.000 with sa (1 before); P2 6x6 field with walls: 0.87, the act into the
wall scored worst; P3 a cue redrawn each thought: 0.04; P4 (trail off) a 0.8 arm among 0.2 arms: scored -186 with failures only, +314 and the best with pc; P5 a third
output whose high side fails: leaned 0.50 -> 0.25 with ad (less than the full lean: the trail of lam 0.7 also blames the acts before), an unread one 0.50 -> 0.51.
Known limit seen in the probe: the trail (lam 0.7, by hand) spreads each outcome over the acts before it; on one-thought choices that blames the other arms' pulls.
Not changed here (one change at a time); next candidate if the blind families stay low.

Bits: every switch off = the store as before (the old code path is kept, the v2 path runs only with a switch on). Checked by `fmem2.sh bits`: (1) the probe; (2) arm fm and nofm,
mind c1, block 8710000, held-out ten, way dbe, on this build = E1-CURRENT's own files (BATCH 4 4716503e build): this also makes E1-CURRENT's fm and nofm files valid
baselines on this core (rule 14: reused, not re-run); (3) sa=0,pc=0,ad=0 given = fm; (4) the blind 8 with fm: this build = the build without v2 (git archive of the port commit).

Plan. Minds: E1-CURRENT's CPU raisings c1..c6 (sha256 in native/results/fmem2/minds). Lives as E1-CURRENT: 32 lives a family, 12,000 thoughts, way dbe (the headline way),
fresh blocks 8710000 8720000 8730000. Arms: blind 8: nofm, fm, sa, pc, ad, all (= sa+pc+ad); held-out ten: all (fm, nofm reused from E1-CURRENT). One change per arm against fm.
Smoke first (one job): bits + c1 block 8710000, every blind arm and held-out all; compared with the learn-why's m3 numbers (fm 0.061, nofm 0.079, no-still 0.127).
Cost (machine time): a 32-life read of one block about 4 min on 16 threads (E1-CURRENT); full = 6 minds x 3 blocks x (6 blind + 1 held-out arms) = 126 reads, about 8.4 h on
16 threads (135 vCPU-h, about $2 on AWS spot c6a); smoke about 45 min on 16 threads.

Rule `fmem2` (native/gym/fmem2-verdict.py; per mind, mean over the three blocks; paired over the six minds, se of the mean difference):
- PASS: blind-8 mean efficiency all - fm > 2 se, AND held-out score all - fm > -2 se, AND maze and detour each all - fm > -2 se.
- FAIL: blind all - fm <= 0, or any held-out check <= -2 se. Else INCONCLUSIVE.
- Reported whatever: nofm, each single switch on the blind 8 against fm and nofm, per family.
What we do: PASS -> candidate for the core (the recommended FMEM string gets sa=1,pc=1,ad=1 via the candidate-branch rule, DISPATCH.md), port to the PPO wrapper
(paper-e34 native/bench_fair/fmem.py) and re-run its E3 case; FAIL on the held-out ten -> keep only the switches that do not cost there (from the single-switch read, which
then needs held-out arms of its own); blind not up -> learn-why from the per-family table and the store counts.

Prediction (written now): blind 8: fm about 0.06-0.07, nofm about 0.08, all about 0.11-0.13 (mostly sa: cuemap5 up a lot, bandit3 up to about nofm's level with pc and ad);
sa alone the biggest single gain; ad alone small. Held-out ten: all within 0.01 of fm (0.46): the walls of the maze and the detour keep their weight (P2: 0.87), so their gain stays.

### 17.1 Smoke (job 3565, lab-server, 28 Nov): bits PASS; one mind (c1), one block (8710000): not a result
Bits (fmem2.sh bits): probe PASS; held-out ten fm and nofm on this build = E1-CURRENT's own files (SAME); sa=0,pc=0,ad=0 = fm (SAME); blind 8 fm = the build without v2 (SAME, 8 lines).
| blind 8 (c1, 8710000) | bandit3 | cuemap5 | relfeat | delaymatch | hiddengoal | cuecorner | seq4 | linrule | mean |
|---|---|---|---|---|---|---|---|---|---|
| nofm | 0.158 | 0.100 | 0.093 | 0.005 | 0.103 | 0.008 | 0.007 | 0.147 | 0.0776 |
| fm | 0.024 | 0.192 | 0.094 | 0.001 | 0.075 | 0.003 | 0.002 | 0.143 | 0.0668 |
| sa | 0.107 | **0.523** | 0.094 | 0.001 | 0.108 | 0 | 0 | 0.143 | **0.1220** |
| pc v1 | **0.265** | 0.131 | 0.094 | 0.001 | 0.096 | 0.001 | 0.009 | 0.143 | 0.0925 |
| ad | 0.031 | 0.193 | 0.094 | 0.001 | 0.098 | 0.001 | 0.002 | 0.143 | 0.0704 |
| all v1 | 0.201 | 0.129 | 0.094 | 0.001 | 0.124 | 0.001 | 0.010 | 0.143 | 0.0879 |
The current core repeats E2 (fm below nofm, bandit3 0.024). sa alone = the learn-why's no-still arm (0.127 there): bandit3's weighted "nothing changed" failures 1 a life (11,251 counted unweighted),
cuemap5 68 of 2,279. pc v1 lifts bandit3 to 0.265 (the fixed-act floor 0.28) but undoes sa's cuemap5 gain. ad alone: nothing.
Held-out ten, all v1: 0.4225 vs fm 0.4704 (nofm 0.4236): maze 0.701 (fm 0.691), detour 0.520 (0.540) kept, but distract 0.478 -> 0.246 and context 0.529 -> 0.232.
Learn-why (paid vs failed): pc v1 judged "chancy" by the overall paid/failed share of an act in a place over the whole life (keep=1). In cuemap5 a cue's right side is
redrawn with every new problem, so the same act there pays for one problem and fails in the next: 50/50 over a life, read as a coin, and its old pays were stored and held
against the new answer. A rule that switches is not chance. Fix (pc v2, the same switch): v = twice the share of an act's outcomes here that differed from its outcome the
time before: equal to 4p(1-p) for a coin, near 0 for long runs (probe P6: switching rule 0.039, coin 1.000). Which switch costs distract/context is not known yet (sa, pc
or ad): job diag reads the held-out ten with each alone, and pc v2 / all v2 on the blind 8 (c1, 8710000). v1 lives kept as blind/pc1, blind/all1, ho/all1.

### 17.2 Diag (job 3595, lab-server, 12 min; c1, 8710000) and the amended rule (written before any full-run life)
| held-out ten (c1, 8710000) | maze | detour | distract | context | heldout |
|---|---|---|---|---|---|
| fm (E1-CURRENT) | 0.691 | 0.540 | 0.478 | 0.529 | 0.4704 |
| sa | 0.698 | 0.517 | 0.451 | 0.529 | 0.4703 |
| ad | 0.697 | 0.584 | 0.435 | 0.537 | 0.4708 |
| pc v2 | 0.691 | 0.540 | 0.265 | 0.312 | 0.4275 |
| all v2 | 0.701 | 0.520 | 0.246 | 0.351 | 0.4344 |
Blind 8 (c1, 8710000): pc v2 alone 0.1606 (bandit3 0.317, above the fixed-act floor 0.28; cuemap5 0.621), all v2 0.1467 (bandit3 0.204, cuemap5 0.588); sa 0.122, fm 0.067.
So pc v2 (runs, not shares) mends cuemap5 and is the biggest blind gain, but still costs distract and context. Learn-why (paid vs failed): context's two rules take turns
every 40-60 trials; each cue's answer holds for runs of about 20 and flips, so the spread is about 0.1 and, kept for the whole life (keep=1), pays of both answers pile up
and hold the lean against each switch (paid 2,414 a life, failed 1,012 vs 489 with sa): perseveration. The store's pays need a "this regime" scope (pays forgotten at a
switch, or the trail's own size learned) before they are safe; not done here (one change at a time).
Amendment: the candidate arm is `saad` = sa=1,ad=1 (both level on the held-out ten on c1). pc is read on both suites as its own arm, a specialist (bandit-like
worlds), not the candidate. Rule fmem2 otherwise unchanged with saad in place of all. Full read: minds c1..c6, fresh blocks; blind: nofm fm sa pc ad saad; held-out:
saad pc (fm, nofm reused). One job a mind (`fmem2.sh mind cN`, about 50 min on 16 threads).
Prediction: blind saad 0.11-0.13 (sa's gain, ad adds nothing), PASS on the blind; held-out saad within 0.01 of fm, maze and detour level: PASS. pc: blind about 0.15,
held-out about -0.04 (FAIL there).

### 17.3 Full read fm2full (jobs 3615-3620, minds c1..c6 x blocks 8710000-8730000, way dbe): VERDICT PASS fmem2 (candidate saad = sa+ad)
`python3 native/gym/fmem2-verdict.py`: blind saad - fm +0.0552 (se 0.0017, 32 se); held-out ten saad - fm +0.0015 (se 0.0019); maze +0.0037 (0.0021), detour -0.0031 (0.0205).
| blind 8 (6 minds) | bandit3 | cuemap5 | hiddengoal | mean |   | held-out ten (6 minds) | distract | context | maze | detour | heldout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nofm | 0.178 | 0.099 | 0.089 | 0.0668 | | nofm (E1-CURRENT) | 0.479 | 0.496 | 0.294 | 0.284 | 0.4025 |
| fm | 0.052 | 0.232 | 0.062 | 0.0626 | | fm (E1-CURRENT) | 0.434 | 0.488 | 0.728 | 0.478 | 0.4580 |
| sa | 0.144 | 0.543 | 0.109 | 0.1187 | | saad | 0.421 | 0.487 | 0.732 | 0.475 | 0.4594 |
| ad | 0.052 | 0.231 | 0.065 | 0.0630 | | pc | 0.254 | 0.254 | 0.728 | 0.478 | 0.4165 |
| saad | 0.142 | 0.545 | 0.100 | 0.1178 | | | | | | | |
| pc | 0.322 | 0.614 | 0.095 | 0.1489 | | | | | | | |
(other blind families equal in every arm to 0.001.) Prediction (s.17.2) held: saad 0.118 (said 0.11-0.13), all of it sa's (ad alone +0.0003, se 0.0008); held-out level.
pc as its own arm: blind +0.0863 (se 0.0042) over fm, the best on the blind 8, but held-out -0.0415 (se 0.0023): distract -0.180 (se 0.019), context -0.235 (se 0.023); maze and
detour exactly equal (pc never acts there). A specialist for bandit-like worlds, not a default.
ad vs pc on distract/context (bug hunter #33's note: ad leans at full size from the first stored outcome): on six minds saad - fm distract -0.013 (se 0.0125, 1 se), context -0.001
(se 0.0008); pc -0.180 and -0.235. So the large distract/context cost is pc's, not ad's. ad also adds nothing on the blind 8 (its job: bandit3/delaymatch/seq4 outputs).
Sizing ad's lean by its own evidence (no hand number) stays a small candidate fix; it is not where the cost is.
What we do (rule): PASS -> candidate branch for the core: B4_RECOMMENDED_FMEM += sa=1,ad=1 on a batch candidate off allround 4.10 (DISPATCH.md), with this branch's
brain4_fmem.h v2 (allround's header has no switches), then the gate. Not done by worker #2 (usage stop): first item of the HANDOFF. (Since ad adds nothing, sa=1 alone is
the leaner choice; the rule named saad, so saad goes in unless the coordinator decides sa only.)
