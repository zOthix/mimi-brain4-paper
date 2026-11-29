# Paper E8: Omniglot in the standard Vinyals form, Lake's 20 runs, and a protonet at 14 x 14 (rule `paper-e8`)

Written 2026-11-26 by worker paper-e8, BEFORE any run. Branch `paper-e8`, branched from `d8cc2800` (the recorded image-eval4 core: playmix-brain4-image at the allround merge
25f1fb8b, s.11t of `brain_v4_image.md`). Scripts only, plus ONE harness flag in `native/image/b4_omni.c` (`--runs N`, Lake's runs; off = the same code path, checked
bit for bit by the smoke below). No brain code (libbrain4) is changed. Batch B approved by the user 2026-11-26 ("yes to credits use aws"): AWS free credits, never Google.

## Honest note (part of the rule)
The Vinyals test classes are all drawn from Lake's EVALUATION alphabets (checked: all 423 test characters come from `images_evaluation`, 12 alphabets whole plus part of
Gurmukhi), and that set has been opened by us four times (image-eval, -eval2, -eval3, -eval4). So this is a FIFTH opening, in the standard Vinyals form, NOT an untouched
test set. No unopened Omniglot test set exists for us. Nothing below is chosen on it: the eye recipe is frozen (it is the s.11q/s.11t recipe), the three initialisations
are fixed in advance by seed, the eyes are raised on Lake's BACKGROUND alphabets 0-24 only (the Vinyals trainval list also contains 8 evaluation alphabets; we do not use it,
so no test character was ever shown to an eye or to the protonet). Lake's 20 runs (b) are also evaluation-alphabet items: the same fifth opening.

## Design
- (a) **Standard form.** Test classes = `native/image/splits/vinyals_test.txt` (Snell et al.'s list, 423 characters x rotations 0/90/180/270 = 1,692 classes, each rotated
  character a class; sha256 845264cc5c156180). `paper-e8-prep.py` makes `vinyals_test.bin` (28 x 28, BOX average of the 105 x 105 drawings, rotation exact). Cells: 5-way and
  20-way, 1 and 5 showings, **2,000 problems (lives) a cell**, one query a class (our read's form; Snell/Vinyals use more queries a problem, same expected accuracy), problem seed 910000
  (the same problems for every initialisation), the standard read (5 glances), the still mind (frz=1, lr=0), memory shw=64 (5-way) / 128 (20-way). 5-way = the raised mind itself;
  20-way = a newborn of that way carrying the eye (`--eyefrom`), exactly as image-eval4. Eyes: **3 initialisations** (INIT 1, 2, 3: newborn seed 900000 / 900001 / 900002, raising
  seed 46001 / 46002 / 46003; INIT 1 uses image-c5's own seeds), each raised by the image-c5 recipe on this commit (eye 64 + 32 filters, 14 x 14, failed recalls only, step 0.0003,
  200 stretches x 3,000 thoughts, 32 lives one learner, alphabets 0-24, no rotation in the raising, as every earlier read of this line). Script `native/image/paper-e8.sh`.
- (b) **Lake's within-alphabet 20 runs**, once per initialisation: `lake_runs.bin` (Lake's `all_runs.zip`, sha256 437c1eeab0af8484...; class_labels.txt maps each test item to its training
  class); 20-way, 1 showing, the training image studied and the test image the query, the run's classes in a random label order a life; 2,000 lives = 100 a run (`--runs 20`).
  Reported as accuracy and error; published rows beside it for context only.
- (c) **Prototypical network** (`native/image/paper-e8-protonet.py`; Snell et al. 2017, arXiv 1703.05175 s.3.1), same pixels at **14 x 14** (the 28 x 28 file's 2 x 2 means), the 4-block
  conv encoder with 64 filters (3x3 conv, batch norm, ReLU, 2x2 max pool). **One forced change:** at 14 x 14 the fourth max-pool is left out (14 -> 7 -> 3 -> 1; a fourth leaves nothing); the
  output is 64-d as in the paper. Trained on Lake's background alphabets 0-24 only (the eye's pool; 25-29 validate), rotation classes as Snell, 60-way episodes with 5 query points a class,
  the training shot matched to the test shot (a model for 1-shot, one for 5-shot), Adam 1e-3 halved every 2,000 episodes, 12,000 episodes, best validation checkpoint (5-way, 400 fixed
  episodes on alphabets 25-29). 3 training seeds; the same four cells on the same test classes, 2,000 problems a cell, one query a class. Also one 28 x 28 run (4 blocks, seed 1) as an
  implementation sanity check only. Differences from Snell (stated): 25 background alphabets (about 770 characters) rather than 1,200 characters of the Vinyals trainval list; 12,000 episodes, no
  patience rule; 14 x 14 input. Machine: laptop GPU or AWS GPU, never Google.

## Published numbers (context only, 28 x 28, Vinyals split, rotation classes; read from the papers' own tables on 2026-11-26)
Snell, Swersky, Zemel 2017, Table 1 ("Few-shot classification accuracies on Omniglot"; 5-way 1-shot / 5-shot, 20-way 1-shot / 5-shot):
Matching Networks (cosine, no fine tune) 98.1 / 98.9 / 93.8 / 98.5; Matching Networks (fine tune) 97.9 / 98.7 / 93.5 / 98.7; Neural Statistician 98.1 / 99.5 / 93.2 / 98.1;
Prototypical Networks (Euclid.) 98.8 / 99.7 / 96.0 / 98.9 (percent). Vinyals et al. 2016 (arXiv 1606.04080) Table 1: Matching Nets 98.1 / 98.9 / 93.8 / 98.5 (no fine tune), 97.9 / 98.7 / 93.5 / 98.7 (fine tune),
Pixels (cosine) 41.7 / 63.2 / 26.7 / 42.6, convolutional Siamese net 96.7 / 98.4 / 88.0 / 96.5 (97.3 / 98.4 / 88.1 / 97.0 fine tuned). Lake, Salakhutdinov, Tenenbaum 2015 (Science 350:1332):
within-alphabet 20-way one-shot, people 4.5% error, BPL 3.3%, deep convnet 13.5%, deep Siamese convnet 8.0%; Lake et al. 2019 Table 1 (as quoted in `brain_v4_image.md` s.7):
Prototypical Net 13.7% (6.0% with class augmentation). These are at 28 x 28 with other training sets and are NEVER like for like with our 14 x 14 numbers; the protonet at 14 x 14 is the like-for-like row.

## Rule `paper-e8` (verbatim; script `native/image/paper-e8-verdict.py`, prints the VERDICT line)
Report, for each of the four cells, our accuracy: the mean over the 3 eye initialisations, the sd between initialisations, the 95% t_2 interval over initialisations (half-width
4.303 sd / sqrt 3), and the 95% interval over problems (1.96 x the standard error of the average of the three, each init's se from its 2,000 problems); the same for the protonet at 14 x 14
over its 3 training seeds; the gap; Lake's 20 runs for the three eyes; published rows beside, context only.
- **PASS:** our 5-way 1-shot mean over the 3 initialisations is at or above the LOWER end of the protonet-14x14's 95% interval (its mean minus the WIDER of its t_2 half-width over 3 seeds and its
  problems half-width). **FAIL:** below that lower end.
- **INCONCLUSIVE:** fewer than 3 initialisations or 3 protonet seeds finished, or the protonet's 28 x 28 sanity read (5-way 1-shot) is under 0.95 (published 0.988; the baseline would be suspect).
- Per-cell reporting regardless of the verdict. Nothing in the rule may be changed after a result.
- A VOID guard: INIT 1's eye is the same recipe, seeds and commit lineage as image-c5's w64.b4; its md5 is compared with the image-c5 file (reported, not a gate: AWS and lab-server may differ in the last
  bits of a thread-count-dependent sum).

## Prediction (written before the run)
Our eye is raised without rotation and reads by a memory of the eye's features, no end-to-end training for the test form; on Lake's evaluation set at 14 x 14 it read 0.882 / 0.971 / 0.739 / 0.911
(image-eval4, 1,000 lives, 5 random alphabets-mixed characters). The Vinyals test classes are mostly the same evaluation characters in four rotations, so the cells should land close to those:
**ours about 0.87-0.89 (5-way 1-shot), 0.96-0.97 (5-way 5-shot), 0.72-0.75 (20-way 1-shot), 0.90-0.92 (20-way 5-shot)**, between-init sd about 0.005. The protonet at 14 x 14 (about 770 training characters
times four rotations, trained end to end on this task form) should land well above: about **0.95-0.98 / 0.98-0.995 / 0.88-0.94 / 0.96-0.985**. **Predicted verdict: FAIL** (about 95%), the gap about -0.07 to -0.10 at
5-way 1-shot; the gap is widest at 20-way 1-shot. Lake's runs: accuracy about 0.55-0.62 (error 38-45%; image-c5's validation within-alphabet read 0.5845), far from people (4.5% error) and from every published convnet row.
The point of the row is the size of the gap to an end-to-end learner at equal resolution, not a win.

## Cost and caps
3 raisings (about 12-13 h each on 32 vCPU as image-c5 took 12.7 h) + reads (about 10-20 min each), AWS spot c6a.8xlarge (about $0.5 an hour): expected about $15-20 for the three (the plan's $10 assumed a faster
raising); `--max-usd 13` a job, so the worst case (on-demand after two cuts) is $39 for all three, matching the plan's $38 worst. Protonet: laptop GPU or AWS T4, about 4 trainings x 8 min, under $1. A cut spot raising
resumes from its `.part` file (`RESUMED` lines in `train.txt`).

## Results, jobs, commits
(filled in by the reader after the runs; see the board todo for the exact verdict command)

### State 28 Nov 2026 (paper lead #8, HANDOFF)
- Eye raisings and reads (a)+(b): DONE for all three inits (jobs 2727 lab-server, 2728 + 2729 AWS after spot cuts; read.txt in native/results/paper/e8/i1..i3; w64 md5 i1 e0876801, i2 1a9d1eb7, i3 7aa1ff9b; i1 equals image-c5? compare with e34d2133 as the todo says, NOT yet done). Lake 20-run 20-way 1-shot accuracy per init 0.690, 0.6725, 0.6775 (mean 0.680, error 0.320). Init 2 Vinyals 20-way 1-shot 0.7514, 5-shot 0.9197 (full table: run paper-e8-verdict.py once the protonet files exist).
- Verdict now: INCONCLUSIVE (protonet files missing: needs ROOT/proto/pn_s1..3_14.json and pn_s1_28.json). Protonet (c) was never submitted by the earlier lead.
- Protonet job script: native/image/paper-e8-proto-job.sh (committed f548f0ad on paper-e8; CPU torch venv, no GPU needed). Local smoke (lab-server, 500 episodes, shot 1, 14x14): 5-way 1-shot 0.919, 20-way 1-shot 0.773, 0.16 s an episode on 8 threads. AWS smoke job 3325 (e8-pn-smoke, 500 episodes) is what proves the CLOUD path (venv + torch install + data files) before the real jobs; its report is in the inbox/seen (look for 'env ok' and a 5_1 line).
- NEXT (plan, cost): if 3325 is fine, from lab-server paper-e8: four jobs, `jobq submit --agent paper --label e8-pn-s<S> --kind cpu --threads 16 --hours 2 --max-usd 3 --batch paper-e8pn -- env SIDE=14 SEED=<S> SHOTS=1,5 bash native/image/paper-e8-proto-job.sh` for S=1,2,3 (about 85 min each on 8 threads, both shots 12,000 episodes), and `env SIDE=28 SEED=1 SHOTS=1 OUTN=pn_s1_28` (sanity, about 2 h, --hours 3). About 120 vCPU-h, about $2 spot ($5 worst). Then copy results to native/results/paper/e8/proto (jobq does), run `python3 native/image/paper-e8-verdict.py` (system python), fill this section, commit. If the 28x28 sanity is under 0.95 the verdict is INCONCLUSIVE by rule (baseline suspect).

### VERDICT 28 Nov 2026 (paper lead #9): FAIL (as predicted, about 95%)
- The protonet files (3 x 14x14 seeds + 28x28 sanity seed 1, laptop GPU, run 26-27 Nov by the original worker, commit 85674328, rule commit c04cfafd recorded in proto/commit.txt) were ALREADY on origin/paper-e8; the HANDOFF of lead 8 did not know (its local branch was behind). No protonet job was submitted (rule 14); smoke 3325 cancelled.
- Sanity 28x28 5-way 1-shot 0.9819 (rule floor 0.95, published 0.988): baseline accepted.
- python3 native/image/paper-e8-verdict.py: ours (3 inits) vs protonet 14x14, 5-way 1-shot 0.8832 vs 0.9631 (lower CI end 0.9596), gap -0.0799; 5-way 5-shot 0.9723 vs 0.9905; 20-way 1-shot 0.7520 vs 0.8915; 20-way 5-shot 0.9194 vs 0.9671. Lake 20 runs 20-way 1-shot accuracy 0.6800 (error 0.3200) mean over inits [0.69, 0.6725, 0.6775].
- Caveats: fifth opening of the Lake evaluation alphabets; protonet is trained end to end on the task form, ours is a still mind with a frozen raised eye; protonet at 14x14 (same pixels as the eye), baseline sanity at 28x28 only seed 1; torch/GPU numbers, not brain bits.
- i1 w64.b4 md5 e0876801 does NOT equal image-c5 e34d2133 (the rule said INIT 1 reuses c5 seeds; different commit/hardware; not bit-equal). Record only; not a claim.
