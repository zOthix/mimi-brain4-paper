// Brain v4's kernel (brain4.h): everything one brain works out in one thought, written once and compiled twice: by the C compiler for the
// CPU (brain4.c) and by nvcc for the GPU (native/cuda/brain4_cuda.cu), where one block of threads runs one brain.
// The two give the same bits. That holds because: every number is a float worked out by +, -, *, / and sqrt alone (exactly rounded on
// both; no fused multiply-add: -ffp-contract=off here, -fmad=false there); exp, tanh and the logistic are built from those below, not
// taken from a maths library; and every sum has a fixed order: B4_PAR loops give each element to one thread, which adds its terms in index
// order, and b4_dot is eight running sums by index mod 8, joined in one fixed order (which the CPU's vector units also compute).
// Rules for this file: shared data is only read after the B4_SYNC that follows its writing; a local variable may hold only what every
// thread works out alike (loop counters, sizes); B4_SEQ blocks are one thread's.
#ifndef GOD_BRAIN4_KERN_H
#define GOD_BRAIN4_KERN_H
#include <stdint.h>
#ifdef __CUDACC__
#define B4_FN __device__
#define B4_TID ((int)threadIdx.x)
#define B4_NT ((int)blockDim.x)
#define B4_SYNC __syncthreads()
#elif defined(B4_PROFILE) // (profiling builds only: every kernel function its own, so a profile can name it; the same sums)
#define B4_FN static __attribute__((unused, noinline))
#define B4_TID 0
#define B4_NT 1
#define B4_SYNC ((void)0)
#else
#define B4_FN static inline __attribute__((unused))
#define B4_TID 0
#define B4_NT 1
#define B4_SYNC ((void)0)
#endif
#define B4_PAR(i, n) for (int i = B4_TID; i < (n); i += B4_NT)
#define B4_SEQ if (B4_TID == 0)
#define B4_LANES 256
#define B4_PLAN_MAX 32
#define B4_EPW (B4_NI + B4_NO + 2) // an episode: the senses, the act, how it went, and whether the place is used
// How many senses and outputs a brain has is its own (B4Set ni, no): a number of the mind, not of the build. Everywhere below, k is the
// brain in hand (a B4K), and these read its sizes; so do the places of things in its input, output and window.
#define B4_NI (k->s.ni)
#define B4_NO (k->s.no)
#define B4_DI (B4_NI + B4_NO) // what the core is fed each thought: the senses and what it last did
// (width0, 2026-11-26, native/findings/brain_v4_width0.md) Silent slots cost nothing. A mind born with sense-making slots (B4Set sense)
// has its last B4_NL senses as slots; B4_NIA senses come before them. While a slot sense is 0 the mind lives as the mind without it, bit
// for bit: its links into the core are drawn at birth from a stream of their own (the others' draws are the narrow mind's), its weights
// come last in the gradient norm's order (B4K_GNI, b4k_gn_lane), and a unit born later draws them apart too. Everything else is already
// width-free for a sense that is 0 (sums skip zero inputs, the predictions and doubt count only senses that have changed). When a slot
// first carries signal its links start as a newborn's: drawn, never stepped (their moments 0), so thaw 8 frees them in a frozen mind.
#define B4_NL(k) ((k)->s.sense > 0 && 2 * (k)->s.sense < (k)->s.ni ? 2 * (k)->s.sense : 0)
#define B4_NIA(k) ((k)->s.ni - B4_NL(k))

// The header's floats (whole numbers are held exactly), then what a thought is given and gives back.
#define B4_HDR 64 // the header's room (B4H_N of it used)
#define B4_RCS 6 // (the sixth: how much better than knowing nothing its picture of the senses has fitted lately, B4Set recNow) a pattern's own numbers (B4Set rec): the evidence that it fits better than the one in charge; its recent error; its error on the last thought; what it has felt a thought while in charge; the part of its evidence earned where its expert would have done as the one in charge meant to (B4Set recMerge)
#define B4_REC_NL (1 + B4_NI + B4_NO)                     // what predicts each sense's change: a constant, the senses, the act
#define B4_REC_NF (1 + B4_NI + B4_NO + B4_NI * B4_NO)     // what predicts the outcome: those, and each sense with each act
#define B4_REC_W (B4_REC_NF + B4_NI * B4_REC_NL)          // a pattern's predictor
#define B4_SITS 16 // a situation's own numbers: there or not; thoughts in it; the expert last in charge in it (+ 1); 3: not used; from B4_SITU0 on: its user's (B4_SITU of them). After the last situation, one more row for all: the situation now, thoughts its look has not fitted, the expert wanted next (+ 1; -1: a new one), the misfit's running mean, how many situations, changes, registered
#define B4_SITU0 4
#define B4_SITU 12
#define B4_INSIT(k, q) ((k)->s.sit <= 0 || (int)(k)->exSit[q] == (int)(k)->sitS[(k)->s.sit * B4_SITS])
#define B4_SG_MIN (-4.6f) // the least a sense's gain into the core can be (B4Set gainK): a hundredth, as a logarithm
#define B4_FGS 6 // an expert's own gate (B4Set fg, a brain of several experts): as B4H_FG, FGAGE, FGSUM, FGM0, FGM1, FGK
#define B4_EXS 4 // an expert's own numbers: there (1) or not (0); thoughts it has been in charge; thoughts since it last was; what it felt a thought in its last turn (and, while the experts are tried in turn, whether it has had its turn: + 1e6)
enum { B4H_POS, B4H_FILL, B4H_PHASE, B4H_B1T, B4H_B2T, B4H_VARD, B4H_STEPS, B4H_RBAR, B4H_RFAST, B4H_RSLOW, B4H_RVAR, B4H_AROUSAL, B4H_APRED, B4H_PV, B4H_CAD, B4H_CAA, B4H_CDD, B4H_TRUST, B4H_EPPOS, B4H_EPN, B4H_SEGN, B4H_SEGAGE, B4H_REPLAYS, B4H_LINKS, B4H_LINKS_OF, B4H_PRUNED, B4H_GROWN, B4H_UNITS, B4H_PEF, B4H_PES, B4H_BORN, B4H_DIED, B4H_ENDED, B4H_RMID, B4H_EXCUR, B4H_EXAGE, B4H_EXMODE, B4H_EXSUM, B4H_EXSPAWN, B4H_EXSW, B4H_EXN, B4H_EXLOST, B4H_RECDN, B4H_RECDS, B4H_RECRUN, B4H_RECSW, B4H_RECNEW, B4H_RECLOW, B4H_RECDIR, B4H_RECCALM, B4H_RECHOT, B4H_RECMERGE, B4H_RECPRUNE, B4H_RECFROM, B4H_RECSEQHIT, B4H_SGFELT, B4H_SGSUM, B4H_SGN, B4H_RECNOW, B4H_FG, B4H_FGAGE, B4H_FGSUM, B4H_FGM0, B4H_FGM1, B4H_N }; /* FG..FGM1: the fast links' gate (B4Set fg): whether they are in charge with the core (1) or the core is alone (0), thoughts into this turn, what it has felt in it, and what a thought has felt lately in the core's turns and in theirs. The header is full (B4H_N is B4_HDR). */ // RMID: what it has felt over the last minute or so; EXCUR: the expert in charge; EXAGE: for how many thoughts; EXMODE: 0 calm, 1 trying its experts in turn, 2 settled on one while the trouble lasts; EXSUM: what it has felt in this turn; EXSPAWN, EXSW, EXLOST: experts added, changes of the expert in charge, experts lost to disuse; EXN: experts it has // ENDED: its last thought was an episode's end (mode 1), so the thought that follows starts another: what that one is given as the last act's outcome is not one (the end already took it in) // UNITS: its core's living units; PEF, PES: its error predicting its senses, over the last minute and over ten; BORN, DIED: units grown and lost in its life // LINKS, LINKS_OF: how many of its prunable links it has, of how many places for one; PRUNED, GROWN: how many it has lost and grown in its life // APRED: how much better than its other imagined acts it expected the last act to be; PV: the value it gave the state it made it in; CAD, CAA, CDD: the running products of that expectation and how the act did turn out; TRUST: how far they go together (0 to 1), which is how far imagination is given the choice // RBAR: what it usually feels a thought; its returns are of what it feels beyond that (reward centering), so a value is of better or worse than usual and stays small
#define B4H_FGK B4H_EXAGE // the gate's schedule, in a place only a brain of several experts uses otherwise (the gate is for a brain of one): 1024 x (every how many turns the other way is tried; 0: neither has had its first turn) + turns since it last was
#define B4I_X 0
#define B4I_XI (B4_NI)
#define B4I_DRV_ON (B4_NI + B4_NO)
#define B4I_DRV (B4_NI + 2 * B4_NO)
#define B4I_R (B4_NI + 3 * B4_NO)
#define B4I_SIG (B4I_R + 1)
#define B4I_TERM (B4I_R + 2)
#define B4I_MODE (B4I_R + 3)
#define B4I_SEED (B4I_R + 4) // a whole number under 2^24, from which the acts it imagines are drawn
#define B4I_N (B4I_R + 5)
#define B4I_FLOATS(ni, no) ((ni) + 3 * (no) + 5) // the same count, from the two sizes (for whoever holds many brains' inputs)
#define B4O_A 0 // the acts first, then what the thought has to say of itself. RERR: its error predicting what the last act would bring; PICK: which imagined act it took (0: the one first drawn); GAIN: how much better it expected that one to be
#define B4O_V (B4_NO + 0)
#define B4O_DELTA (B4_NO + 1)
#define B4O_PERR (B4_NO + 2)
#define B4O_GNORM (B4_NO + 3)
#define B4O_LOSS_V (B4_NO + 4)
#define B4O_LOSS_P (B4_NO + 5)
#define B4O_RATIO (B4_NO + 6)
#define B4O_RERR (B4_NO + 7)
#define B4O_PICK (B4_NO + 8)
#define B4O_GAIN (B4_NO + 9)
#define B4O_TRUST (B4_NO + 10)
#define B4O_AROUSAL (B4_NO + 11)
#define B4O_LINKS (B4_NO + 12)
#define B4O_LINKS_OF (B4_NO + 13)
#define B4O_UNITS (B4_NO + 14)
#define B4O_EXCUR (B4_NO + 15) // experts: the one in charge, how many it has, changes of the one in charge
#define B4O_EXN (B4_NO + 16)
#define B4O_EXSW (B4_NO + 17)
#define B4O_N (B4_NO + 18)
#define B4O_FLOATS(no) ((no) + 18)
// A window entry: one thought it has lived, as it was.
#define B4W_X 0
#define B4W_M (B4_NI)
#define B4W_MU (B4_NI + B4_NO)
#define B4W_AP (B4_NI + 2 * B4_NO)
#define B4W_A (B4_NI + 3 * B4_NO)
#define B4W_R (B4_NI + 4 * B4_NO)
#define B4W_SIG (B4W_R + 1)
#define B4W_TERM (B4W_R + 2)
#define B4W_PAD (B4W_R + 3) // 1: an episode ended with this thought (what followed is another episode's)
#define B4W_EX (B4W_R + 4)  // which expert made the thought (B4Set ex)
#define B4W_HIN (B4W_R + 5)

typedef struct B4Set { // a brain's settings: sizes, and how it learns
  int H, T, every;              // hidden size; the window of recent thoughts it learns over; it learns every so many thoughts
  float lr, gamma, lam, clip;   // the step; the discount and trace of its returns; how far a reused thought may move its policy
  float fast;                   // how many times the step the direct links (senses to outputs and to the value) take: few inputs reach them, so a larger step moves them no further than the core's moves it
  float ar;                     // how strongly arousal (outcomes running worse than usual) widens its exploration
  float noise;                  // its exploration: how many times the spread its body gives it (the explore gene's) its acts are drawn with
  float cVal, cPred, cMu, gclip; // the value's and the prediction's weights in what it descends; a pull of its acts' means to zero; the largest step's norm
  int Z;                        // its imagination layer's size: units that see the state and an act together, from which what the act will change and bring is predicted (an act's effect depends on where it is made)
  int plan, depth;              // imagination: how many acts it tries in its head before each one it makes (1 or less: none), and how many thoughts ahead it follows each (brain4.h)
  int ep;                       // episodes: how many moments it keeps whole (0: none): what it sensed, what it did, and how much better or worse than expected that went. Before an act it recalls the moments most like now and weighs each imagined act by how acts like it went then (one meeting is enough to count)
  float epK, epSal, epKx, epKa; // how much recalled episodes weigh beside what it imagines; how far from expected an outcome must be to be kept (in its usual spreads); how sharply likeness falls with difference in the senses and in the act
  float unc, cUnc;              // doubt: how much it is drawn to acts whose results it predicts badly (it learns to predict its own error, and tries what it is unsure of); that learning's weight
  float fastF, slowK, cons, kap, fdec; // two speeds for the direct links (senses to outputs), as memory has: a fast set (fastF: its step as a multiple of the direct links'; 0: none) that fades only if fdec > 0 (fdec a learning step; fdec=0 is the default and not in D: they never fade) and settles into the slow set (kap a step), and the slow set (slowK: its step's multiple), each of whose links stiffens with all it has already taken on (cons): what was learned first is kept under what is learned after, and comes back when the later lesson stops paying
  float trustK;                 // how readily imagination is given the choice: the chance it is, as a multiple of how far what it expected of its acts has gone with how they turned out
  float cRew, fastM;            // the weight of predicting what an act brings in what it descends; how many times the step its world model's heads (the senses' and the outcome's predictions) take
  // Pruning and growth (the user's decision, 2026-11-13: links that stay unused are pruned, by disuse alone and the same at every age; new
  // links grow between co-active units; so a net's working size follows its life). prune: every so many learning steps it looks its links
  // over (0: never, and every link stays). A link's use is the signal it carries: its weight's size times how active the unit feeding it
  // has been over the last minutes. A link is lost when its use is under prM of the mean use of the links beside it (the same weights'
  // block) and nothing is teaching it (its gradient, lately and over minutes, under grG of the usual gradient there). A missing link
  // grows (from nothing: a weight of 0, which learning then moves) when the gradient where it would be is above grG of the usual: the
  // unit that would feed it is active when the unit it would reach is in error. dens0: the share of a newborn's links that are there at
  // birth (1: all); wsc: its newborn weights' size, as a multiple of the usual (brain4.c b4_new).
  int prune; float prM, grG, dens0, wsc;
  // Growing its core in life (the user, 2026-11-13: "allow the brain to increase its size as well"). H is the most units its core can
  // have (what its memory and its thinking's cost are laid out for); H0 is how many are alive at birth (0: all). An unborn unit has no
  // links (each place for one is marked -1 in mk) and stays at 0, so the net is exactly the narrower one. ngen: every so many learning
  // steps it may grow one unit (0: never): when its error predicting its senses over the last minute is above ngErr and no longer
  // falling (against the last ten minutes'), and none of its living units is idle. The new unit's links in are small and its links out
  // are born at 0, so what it does is unchanged at that moment and learning takes the unit into use. A living unit that has gone silent
  // is returned to unborn. No age is in any of it.
  int H0, ngen; float ngErr;
  float ent, ext;               // openness: how strongly each act's mean is drawn back from where its squashing saturates (the entropy of what it does, kept up), and how many times stronger for each unit an outcome fell short of what it expected (an act that disappoints is loosened: extinction)
  int ni, no;                   // how many senses it has and how many outputs (set when it is made: b4_set_for; never changed after)
  int frz;                      // 1: a pretrained mind's way of living (native/findings/brain_gym.md): its slow weights (the core, the heads, the slow direct links) stay as they are; what adapts in life is its recurrent state and its fast direct links (the fast links do not settle into the slow set; with fdec=0, the default, they also never fade, so in a read they accumulate for the whole life)
  // ---- The add-ons, each off as a brain is usually made (ex 1, dis 0, disO 0, qT 0, qR 0, qA 0) ----
  // Experts (the user's decisions, 2026-11-13: "multiple v4 brains that work together so each specialize in specific skills", and "it
  // can add itself more v4 brains to itself if needed"). ex: how many experts a brain has room for (1 or less: it is one brain, as
  // before). The core is split into ex parts with no links between them, each a small recurrent core of its own that senses everything;
  // each expert has its own part and its own way from it (and from the senses) to the outputs. One expert is in charge at a time: it
  // alone acts, and it alone learns to act from what follows (a thought is credited to the expert that made it). The value and the
  // world model are shared and read every part. Nothing labels an expert: what each becomes is what it was in charge for.
  // Who is in charge follows from how things go, by the body's own felt outcomes alone. While things go as usual, nothing changes. When
  // what it has felt over the last minute falls clearly below what it usually feels (exZ of that mean's own chance spreads), its other
  // experts are tried in turn (exHold thoughts each, the most experienced first); one whose turn goes about as usual stays in charge
  // (an old skill that fits again is back within a turn). If none does, the one whose turn went best stays; or, if the fall is deep
  // (exZnew) and there is room, a new expert is added (exGrow 1; with exGrow 0 all are there from birth) and stays in charge: the new
  // situation is learned by it, and the old experts keep what they knew. A new expert starts with exCopy of the direct links of the
  // expert that did best. [exCopy and exIdle were removed: a new expert gets 0 x its parent's links unless exWhole (see exWhole below and b4k_experts), and nothing removes an expert by disuse; the settings still parse and are ignored (B4_GONE_OFF in brain4.c).]
  int ex, exGrow, exHold; float exZ, exZnew;// [exClone was removed: a new expert's part of the core is its parent's copy only under exShare/exWhole, see exWhole below and b4k_experts]
  // disO: how strongly being aroused draws its acts' means back from where they saturate, so that a habit that stopped paying loosens
  // while it looks for another. (dis, disappointment widening exploration, was removed on 2026-11-25: superseded; disO stays, neuromod reads it.)
  float disO;
  // The worth of an act (2026-11-14). qT 1: what it predicts of an act (from its state and the act, through the imagination layer) is no
  // longer what the act brings at the next thought but how much better or worse than expected things go after it (the act's advantage
  // over its window, in its usual spreads). With plan > 1 the acts it tries in its head are weighed by this model alone. (qA, the step up
  // the model's slope, and qR, the same from replay, were removed on 2026-11-25: no result anywhere; qT stays, the long-past line reads it.)
  int qT;
  // Recognition (the user, 2026-11-14: "the brain should make some kinda pattern based decisions to know what kinda algo that brain
  // already made for similar problem can work here, else start registering a new pattern"; native/findings/brain_v4_recognition.md).
  // rec 1 (with ex > 1): each expert has a pattern of the situations it was in charge of: a small predictor of its own, of what an
  // act brings and of how the senses change, from the senses and the act (and, for what it brings, each sense with each act). Only
  // the pattern in charge learns, from what the brain lives. Every thought every pattern predicts what just happened, and each one's
  // error (in the outcome's and the senses' usual spreads) is weighed against that of the one in charge: evidence that another
  // pattern fits better is summed (it fades slowly, and never falls below nothing), and past recZ that pattern's expert takes charge
  // at once: an old situation is recognised by what it does, with no need to fail first and no trying of experts in turn. Beside
  // the stored patterns stands the pattern of nothing known (what it usually feels, and senses that stay as they are); when that
  // one beats the pattern in charge by recNew, and no stored pattern does better, nothing it knows fits: a new pattern is registered
  // with a new expert (started from the nearest pattern's expert, as any new expert is: exCopy and exClone were removed). With rec on, who is
  // in charge is decided by this alone (exZ, exZnew and exHold's turns are not used); (exIdle was removed: no pattern or expert is lost by disuse.)
  // recLr: the step of a settled pattern's predictor (a young one's is larger, 1 at first); recS: the weight of the senses' part of
  // the error beside the outcome's. Patterns are part of the mind: saved and loaded with it.
  int rec; float recZ, recNew, recLr, recS;
  // Phase 1b (native/findings/brain_v4_recognition.md, "Over-switching"): the evidence as a sequential test with a hold-down. [recK, recClip and recHold were removed 2026-11-25: recK 0, recClip 0.75 and no hold-down are now fixed in the code; the text below is their old meaning.] recK: a
  // slack taken from every thought's evidence (a pattern must fit better by more than this a thought, or its sum falls back to
  // nothing). recClip: the most one thought may add, as a share of recZ (0.75 was the first version's: two thoughts could decide;
  // 0.25 needs four that agree). recHys: each recent change of the one in charge raises what the next needs (recZ and recNew times
  // 1 + recHys for each change in about the last 4 exHold thoughts). recHold: after a change, no other for this many thoughts (the
  // evidence still builds). recMerge 1: a stored pattern recognised outright where its expert would have done as the one in charge
  // meant to is the same skill held twice: the less practised of the two is lost. recPrune: an expert found not to fit, practised,
  // whose time in charge has felt this many chance spreads below what the brain usually feels is lost (0: never): stuck at chance.
  float recHys; int recMerge;
  // Phase 2, first parts ("Patterns for parts of a problem"). [recFade, recSeq and sgK were removed: no evidence fade setting, no take-over table, no subgoal feeling; the subgoal store is still updated but nothing reads it.] recFade: how slowly the evidence fades (0.99 a thought: stretches of
  // hundreds of thoughts; 0.9 with a short exHold: parts of a task a few thoughts long). recSeq: which pattern has followed which
  // (a small table, kept): when the one in charge stops fitting, the pattern that took over for good after it before is tried
  // first; its past share of such take-overs counts as recSeq units of evidence (0: the first version's order, by evidence then by
  // how well things went). A known order of situations (A, B, A, B) is then run without trying the others.
  // Subgoals (the user, 2026-11-14: a felt signal for reaching a self-chosen subgoal is allowed for the brain; a gene, off at 0).
  // Where a pattern's part of a task has ended before with another taking over for good and things going no worse than usual,
  // the senses at that hand-over are kept as that pattern's subgoal (a running mean). While the pattern is in charge, coming
  // nearer its subgoal is felt (sgK for each usual step's worth of approach; going away is felt the other way: a potential, so
  // going round in circles earns nothing). It is added to what learning is told the act brought; nothing else reads it (not the
  // evidence, not what it usually feels, not a task's score).
  // [recC was removed.] recC: what a situation looks like (phase 2: a part of a task, or a kind of task, is told first by what is sensed in it). Each
  // pattern also keeps where each sense usually is while its expert is in charge (a mean and a spread); how far the senses now are
  // from that, against how far from where the one in charge has them, is evidence like the senses' changes (weighed by recC; it
  // joins the senses' part of every sum, the pattern of nothing known's too: for that one, where the senses have been over its
  // whole life). 0: none (the first version).
  // Phase 2b (native/findings/brain_v4_recognition.md, "The four blockers").
  // exShare 1: the experts share one core (no split): each expert is a way from the whole core and the senses to the outputs (a head),
  // so every skill has the whole core's memory and features, and a new expert starts with what the core already knows.
  // tr: a memory all experts share, in what is sensed: for each sense, tr traces (1 to 3) of what it lately was: the latest value
  // that was larger than what is left of the older ones, fading by trD a thought (the first trace; each further one three times as
  // slowly). The brain then has (1 + tr) times the senses (nx: how many it is given from outside; set when it is made), predicts
  // them as it does every sense, and its direct links, its patterns and its core all read them: what was sensed some thoughts ago
  // is still there when the answer is due.
  // recCons: a pattern in two copies. The one in charge learns the present at its usual step (the fast copy); its slow copy, the one
  // every judgement reads (the evidence for and against it, whether it is recognised later), is the fast one while the pattern is
  // young and then only moves toward it by recCons a thought, and less the more there is against it: an established pattern stays
  // a picture of the situation it was made in, and does not follow the present into another. When another takes charge the fast
  // copy goes back to the slow one; a pattern registered then starts from the fast copy (what was learned of the new situation
  // while the evidence built). The picture of where the senses usually are (recC) moves no faster than recCons once it is made.
  // [recNow was removed.] recNow 1 (with recC or recS): a situation that looks like nothing known is registered at once: when the senses fit the pattern
  // in charge clearly worse than they fit knowing nothing (by recNew) and no stored pattern's picture fits them better than that,
  // a new pattern and expert are made without trying the stored ones first (trying is for where only acting can tell).
  int exShare, tr; float trD; int nx; float recCons;
  // The fast links' gate (native/findings/brain_v4_meta3.md; for a brain of one expert). A pretrained mind's fast links are needed
  // where its core has no answer and hurt where it has one (frz against lr=0, family by family). fg: with fg > 0 the brain lives in
  // turns of fg thoughts, each either the core's own way (the fast links neither act nor learn nor fade: they are kept as they are)
  // or the core with its fast links (they act and learn). Which way is in charge is decided by what the body feels alone: each way
  // has a running mean of what a thought of its turns felt, the better one is in charge (the fast links must be better by fgZ), and
  // every so many turns the other is given one turn. That is every fgP turns at first, twice as rarely each time the try confirms
  // the one in charge (up to fgPmax), and back to fgP when the one in charge changes. No task is named and nothing is scored: it
  // is the experts' rule (try the other, keep what goes better) for two ways of using one core.
  int fg, fgP, fgPmax; float fgZ;
  // Situations (native/findings/brain_v4_recognition.md, "Phase 3"). sit: room for so many situations (0: none; needs rec). A
  // situation is told by its look: which senses are in use (for each sense, how much of the last 20 thoughts or so it was not 0),
  // and each situation keeps where that usually is and how far it wanders. An expert belongs to the situation it was made in, and
  // only a situation's own experts are tried, recognised, merged or made way for in it: the first expert is no longer in charge at
  // the start of every new kind of task, so it does not come to cover them all. When the look has not fitted the situation's
  // picture for a while (its misfit, a running mean, above sitZ): a stored situation that fits takes over at once and brings back
  // the expert last in charge in it (no failing first); if none fits for 64 thoughts, a new situation is registered with an expert
  // of its own (sitCopy 1: a copy of the one in charge, which has acted in it so far; 0: blank). Each situation also has
  // B4_SITU numbers of its user's (brain4_modes keeps there what each way of thinking brought in it), kept with the mind.
  int sit; float sitZ; int sitCopy;
  // The gate for a brain of several experts (native/findings/brain_v4_meta4.md): each expert has its own fast links, so each has
  // its own gate (its own turns, counted in the thoughts it is in charge; what each way felt under it; its own schedule): where
  // recognition has one expert for one kind of situation, the fast links are used in the kinds that need them and kept out of the
  // kinds the core already answers. A new expert starts with the gate unset (a turn of the core alone, then its first try).
  // (removed 2026-11-25: fgSh, the shadow learning, and fgF, the first try's length, now always 1 turn; neither was a win.)
  // exWhole 1: a new expert starts as its parent whole (its links from the core, its direct links, its biases), not from a share
  // of its direct links with no links from the core. For a mind whose slow weights are frozen (frz): there a new expert's links
  // from the core could never be learned, and it would act from the senses alone, without what the core knows.
  // 2: and its parent's fast links, whole: what the parent has learned in this life (which way the body's acts move it, say) is
  // not lost when a change in what acts bring registers a new pattern.
  int exWhole;
  // thaw (with frz; 0: none): parts of a frozen mind's slow weights that go on learning in life, at thawK times the step. The fast
  // direct links are a linear map from the senses of the moment to the outputs: they cannot answer from what the core remembers, nor
  // take up a sense the core was never trained on. 1: each expert's links from the core to the outputs (a new readout of the state
  // the core already keeps); 2: the links from the senses and the last act into the core (a sense it never used reaches its state);
  // 4: the core's own links and biases. Added up (3: both ends, the recurrence kept). What is thawed does not fade and is not given
  // back: a mind lived this way and saved is a changed mind. 8: only the links into the core from senses (and acts) new to it:
  // those nothing has ever reached (their step's moments are still 0 when the setting is given: b4_retune marks them, 2 in mk).
  // A sense the mind was never raised with can so come into its state, and what it knows of its other senses is not touched.
  // 16: the links into the core that nothing has ever reached are set to 0 when the setting is given (alone: a sense new to the mind
  // does not reach its core at all; with 8, 24: it comes in from nothing by learning, not from the draw it was born with).
  int thaw; float thawK;
  // (removed 2026-11-25, native/findings/brain_v4_clean.md: fvar, the fast links' step by how much a sense changes; gainK, gainD, gainL, gainV,
  // a learned gain a sense into the core under frz. Both were harmful and closed. The gains' floats, sgain, stay in the mind, always 0.)
  // Self-imitation (sil; 0: none; Oh et al. 2018; native/findings/brain_think.md): its own best stretches of this life as a teacher
  // of its weights, never as an actor. sil: how many stretches (a window of thoughts each) it keeps. Every window's length of thoughts
  // the window is scored by how much better than usual it felt (the sum of what its acts brought over what acts usually bring, in the
  // usual spread of that sum); one that felt better than usual is kept, over the kept stretch that scores least if there is no room.
  // A kept score fades by silD each window's length, and a stretch whose score has faded to nothing is let go, so what is imitated is
  // what paid lately. With chance silP a thought it lives one kept stretch through again with the weights it has now: for each thought
  // of it, the return that really followed inside the stretch (R, discounted, over the usual; nothing is guessed past the stretch's
  // end) is set against the value it now expects there (V); where R is above V its act's mean is drawn toward the act it made then
  // (silW times (R - V), in the advantage's units, capped as advantages are) and its value toward R (silV times the value's weight).
  // Where R is not above V nothing is learned: a past act is copied only while it did better than is now expected. Nothing else is
  // learned in that pass (the world model is not learned here; the old replay, B4Set seg, was removed). The step is the usual one, so what learns is what learns in life:
  // every weight while it is raised; under frz the fast direct links and what is thawed (the value is frozen there, so the pull lasts
  // until the mean is at the remembered act or the score fades). b4_fast_clear empties the kept stretches (a new problem begins).
  int sil; float silP, silW, silV, silD;
  // A choice as a draw (the choice agent, 2026-11-18; native/findings/brain_choice.md). cat 1: each group of outputs that is a choice
  // (the action spec's, brain4.h B4Spec) holds its options' preferences, and the option taken is drawn with chances that are the
  // softmax of them (at a temperature that follows its exploration: at the usual spread 1 for a choice of 16 or more and half that
  // for one of 4 or fewer, times catT, wider when aroused; none at no exploration: the largest). Its output is 1 for the option taken and -1 for the rest. It learns by the choice's own likelihood
  // (the option taken made likelier or less by its advantage; the others move the other way by their chances), and openness draws an
  // option's preference back by how far its chance is above an even share (catO times ent's pull; nothing pulls at the options it
  // rarely takes), so how often it still tries the others is about the same whatever the number of options. Before this a choice was the largest of its outputs after noise on each, and openness pulled every
  // output's mean back from its end, so the more options a choice had the more pull there was against the one that paid: a choice
  // among 16 stayed half wrong on a task where one option always pays. 0 (the usual): as before, to the bit.
  int cat; float catT, catO;
  float catX; // extinction for a choice: how strongly the option taken is drawn back when that thought's own outcome fell short of what was expected there (catX times ent's pull times ext times how far short, by how far the option's chance is above an even share). The thought's own step, not the look ahead: a thought before a mistake is not a disappointment. Apart from catO, the pull on every thought
  // The eye (eye; 0: none; native/findings/brain_v4_image.md s.6f): a small learned front-end for a field of senses that is a picture.
  // Senses eyeAt .. eyeAt + eyeW x eyeH - 1 are read as an eyeW x eyeH image (rows of eyeW). Two layers of 3 x 3 filters (the edges
  // padded with nothing): `eye` filters on the image, each kept where it is above 0, and the largest of each 2 x 2 taken; then eye2
  // filters (0: as many as eye) on those maps, kept where above 0. What the second layer gives (eye2 x ceil(eyeW/2) x ceil(eyeH/2)
  // numbers) feeds the core beside the senses, by links of its own. The senses stay what they were: the core, the direct links and
  // the predictions still get the pixels, so nothing the mind predicts is of the eye's own making. The filters and the links learn by
  // the same gradient as the rest (b4k_learn: through the core's gates, for every thought of the window, from the pixels the window
  // keeps), with the core's step; they are slow weights (blended, frozen under frz, saved). For a brain of one expert. A size: set when
  // the brain is made. Off, a brain is the one it was, to the bit.
  int eye, eye2, eyeW, eyeH, eyeAt;
  // What keeps the eye alive under the mind's own gradient (s.6h: the gradient drove every second-layer filter's weights down together until
  // nothing was above 0 for any picture, and a unit at 0 passes nothing back, so it never returned). eyeK: the filters' and their biases' step as
  // a share of the core's (1: the core's; 0: the mind's gradient does not move the filters at all, only the links from them). eyeFl 1: a unit
  // of the eye that is at 0 still takes the part of the gradient that would RAISE it (never what would push it further down), so being at 0 is
  // not for ever; what the eye gives for a picture is the same either way.
  float eyeK; int eyeFl;
  // dclip (0: off, the same bits): the policy step's dual clip (Ye et al. 2020, "Mastering Complex Control in MOBA Games with Deep
  // Reinforcement Learning", AAAI). The usual clip stops a thought's step only on the side its advantage pushes; with a negative advantage an act
  // now far likelier than when it was made (an act the memory drove, or made under a narrow exploration) has a ratio without bound
  // (s.10h of brain_v4_image.md: 1e10, the gradient's norm 1e15 before it is held to gclip, and its direction all that one thought's).
  // With dclip D the step stops there too when the ratio is over D (and the log of the ratio is held to 30 first, so it cannot be infinite).
  // (Ported from playmix-brain4-image c61327c8, where it sits after eye3, eyeP: on merging keep eye3, eyeP, then dclip.)
  float dclip;
  // crOwn (0: off, the same bits): method marks (native/findings/brain_v4_credit.md). A thought that is given an outcome of its own
  // (b4_credit, or b4_mark for the last thought) learns from that outcome and the value just after it, not from the outcomes that come
  // later for other acts: the trace of its advantage (and of its value's return) is cut there. A window entry is one float longer (the mark).
  // crOwn 2: also, an act the world says will be marked (b4_await, as it is made) is cut from the start and takes no policy step until its
  // own outcome is in (the tag waits for its outcome): what the value says while it waits is not charged to it.
  int crOwn;
  // crUse (0: off, the same bits; 0 to 1): an outcome uses up the trace (tag and capture: a tag that an outcome has turned into a lasting change is
  // not turned again). At every thought that brought an outcome (its kept reward is not 0: a world's reward or a b4_credit), the trace of the
  // advantage through it is kept only by 1 - crUse, so later outcomes reach the acts before it that much less. crOwn without the marks.
  // crRev (0: off, the same bits): replay at a surprising outcome (reverse replay at reward, Foster & Wilson 2006; its rate scales with the
  // reward's change, Ambrose, Pfeiffer & Foster 2016). When what a thought brought is more than crRev of its usual spread away from what it
  // usually brings (RSLOW, RVAR), the window is learned from once more at once (a replay pass), at any thought, not only every `every`.
  float crUse, crRev;
  // crCause c (0: off, the same bits): contingent credit without marks (OFC contingent learning, Walton et al. 2010; findings s.5.4). At a
  // thought that brought an outcome, u = min(1, c |dA| / |r|), dA = what the outcome head predicts with the act made minus with no act
  // (the imagination units seen both ways): the share of the outcome the act itself explains. That share of the thought's TD error is
  // not passed back to the acts before it (their policy credit); the act keeps all of its own. The value learns its return as off.
  float crCause;
  // crCm (0: crCause as built, s.5.5; findings brain_v4_credit.md s.5.8). Which side of the act crCause cuts. 0: the explained share u of
  // an outcome is not passed back to the acts before it (they lose the outcome they prepared; the act keeps all later ones). 1: the act's
  // own trace is used up by u of its own outcome: adv_j = d_j + (1 - u_j) gam lam adv_{j+1} (later outcomes reach it, and through it the
  // acts before it, only by 1 - u; its own outcome still reaches its preparers), the policy only. 2: also the value's return (as crUse /
  // crOwn cut both). With u = 1 at every outcome, crCm=2 is crUse=1. Needs crCause > 0 (u is computed only then).
  // 3 (findings s.5.13-s.5.14): as 2 with u_j x |r_j| / (|r_j| + |gam V_{j+1}| + 0.001): an outcome uses up the trace only by the share of what was
  // still expected from here that it is (a problem's last mark, little value after it: as 2; a small outcome with much value ahead: little cut).
  // 4 (credit-mend, brain_v4_credit_mend.md; dopamine's adaptive coding, Tobler et al. 2005): the policy's trace as 2; the value's return is used up
  // by u_j x min(1, |r_j| / R), R = the larger of the reward's spread (sqrt RVAR) and the largest |r| in the window: a felt reward far smaller
  // than the outcomes about it (play's pay, a bonus) no longer ends the far goal's return; an outcome as large as the usual is cut as 2.
  int crCm;
  // sense (2026-11-26, brain_v4_sense.md s.23): the slots of the sense-making loop (brain4_sense.h) this mind was born with beside it
  // (its senses end with 2 x sense slot inputs); 0: none. It is the mind's own record, kept in its file, so a program that adds the loop
  // knows from the mind itself whether to (a mind file saved before the field was added has none: 0, off). Its default is 0 here; whether
  // a newborn gets the loop is the program's (B4_RECOMMENDED_SENSE, brain4_recommended.h). Since 2026-11-26 (width0,
  // native/findings/brain_v4_width0.md) the core reads it for one thing: the last B4_NL senses are slots, and while they are silent the
  // mind is the mind without them, to the bit (their links drawn from a stream of their own, the gradient norm's order: B4_NL below).
  int sense;
} B4Set;

typedef struct B4K { // one brain's memory, as the kernel sees it
  B4Set s; int P, nKeep;
  float *hdr, *in, *out, *on;                 // header, the thought's input and output, which outputs it has (NO)
  float *th, *am, *av, *g;                    // weights, Adam's two moments, the gradient (P each)
  float *ua, *ng, *uo;                        // which of its core's units are alive (H; kept), and growing's working (uo: each unit's links out that are there)
  float *mk, *pact, *wPre, *lanes2, *lanes3;  // which links it has (P: 1 there, 0 missing; kept), how active each unit that feeds links has been (the mean of its square over minutes: senses, core, acts, imagination units; kept), and pruning's working
  float *h, *sdv;                             // the core's state (H); each sense's usual squared change (NI)
  float *win;                                 // T entries of WS
  float *sr, *sz, *sn, *sghn, *sho;           // per step (T + 1) x H: gates, the candidate, its recurrent part, the state after
  float *smu, *sdmu, *sV, *sdV;               // per step: the means now and their gradients (NO each), the value, its gradient
  float *dh, *dhn, *gx, *gh, *dgx, *dgh;      // H, H, 3H x 4
  float *nzI, *nzV, *nzN, *perr, *pl, *ak, *lanes; // the thought's nonzero inputs; prediction errors and the senses predicted; an act; partial sums
  int oWx, oUh, oB, oBnh, oWmu, oSmu, oBmu, oWv, oSv, oBv, oWp, oBp, oWr, oBr, oWz, oBz, oWpz, oWrz, oWu, oBu, oFmu, oAdd, WS; // (oAdd: where the optional parts' blocks begin; they lie from there to oFmu: see B4K_GNI)
  float *omg;                                 // each slow direct link's stiffness: all the change it has taken on (kept)
  float *ep, *epD, *epWt, *sAdv, *imU;        // the episodes (kept); each one's unlikeness to now in the senses, and its weight for the act in hand; each window thought's advantage; each imagined act's doubt
  float *zz, *dza;                            // the imagination layer's units this thought, and the gradient at them
  float *imX, *imA, *imBase, *imSc, *imM;     // imagination's working: the senses and the act imagined, the predictions' part that is the same for every act, each act's worth, the acts tried
  // Learning's working, a row for each thought of the window (b4k_learn): what the core was fed (the senses and the last act), the inputs'
  // part of its gates, the senses' part of the means and of the value, its state before each thought (and after the last), the acts, the
  // imagination layer's units and the gradient at them, each sense's prediction error (as a gradient, and squared), the outcome's and the
  // doubt's, the gradients at the gates, what reaches each state from its own thought's heads, and each thought's policy terms.
  float *wU, *wGX, *wSm, *wSv, *sh, *wA, *zzA, *dzaA, *perrA, *pqA, *geR, *gU, *dgxA, *dghA, *d0, *sLp, *sCf, *sOp, *one;
  float *sitM, *sitS, *sitF, *exSit; // situations (B4Set sit; all kept): each one's picture of its look (a mean and a spread a sense), its numbers (B4_SITS), the look now, and the situation each expert belongs to (-1: none any more)
  float *recW, *recS, *recT, *recG, *recB, *recM, *recV;                         // recognition (B4Set rec): each pattern's predictor and its own numbers (B4_RCS; both kept)
  float *silS, *silB; // self-imitation (B4Set sil; both kept): each kept stretch's score (0: an empty place), then thoughts since a window was last scored, stretches lived again, and the place the window goes to now (working); the stretches, each a window and where its ring stood
  float *sgain; // each sense's gain on its links into the core, as a logarithm (B4Set gainK; NI; kept)
  float *fgS, *sdmuF; // each expert's gate (B4_FGS; kept, the last of what a mind keeps), and learning's working: the policy gradient at the fast links (none in a thought they did not act in)
  float *imW; // an imitation step's one thought (mode 2), laid out as a window's row; working
  float *sPc; // choices as draws (B4Set cat), working: each window thought's chances of every option (rows T to T + 2: the draw it makes, and an imagined draw and its chances), then each thought's ratio of the chance of what it chose now to then, then how far each thought's own outcome fell short of what was expected there (in the usual spreads; 0 where it did not)
  int oE1, oEb1, oE2, oEb2, oWe, eC1, eC2, eW2, eH2, eN1, eF; float *eP, *eI, *eFt, *edF, *edP, *eNowP, *eNowI, *eNow, *eA, *eT; /* the eye (B4Set eye): its filters', biases' and links' places among the weights; its sizes (filters, the pooled map, the first layer's and the second's numbers); learning's working, a row a thought: the pooled first layer, where each largest was, the second layer, the gradients at both; the same for the thought in hand; the CPU's own working */ int E; float *exS, *sdmuE, *wEx, *zqA;            // experts: how many it has room for; each one's own numbers (B4_EXS; kept); learning's working: each thought's policy gradient laid out by expert, and which expert made each thought
} B4K;

// Where everything sits in a brain's block of floats. Returns the block's length.
B4_FN int b4_layout(B4K *k, B4Set s, float *blk) {
  const int H = s.H, T = s.T, E = s.ex > 1 ? s.ex : 1; int o = 0; k->s = s; k->E = E;
  k->oWx = o; o += B4_DI * 3 * H; k->oUh = o; o += 3 * H * H; k->oB = o; o += 3 * H; k->oBnh = o; o += H;
  k->oWmu = o; o += E * B4_NO * H; k->oSmu = o; o += E * B4_NI * B4_NO; k->oBmu = o; o += E * B4_NO; // an expert after another: each one's links from the core, from the senses, and its biases
  k->oWv = o; o += H; k->oSv = o; o += B4_NI; k->oBv = o; o += 1;
  k->oWp = o; o += B4_NI * (H + B4_NO); k->oBp = o; o += B4_NI; k->oWr = o; o += H + B4_NO; k->oBr = o; o += 1; k->oWz = o; o += s.Z * (H + B4_NO); k->oBz = o; o += s.Z; k->oWpz = o; o += B4_NI * s.Z; k->oWrz = o; o += s.Z; k->oWu = o; o += s.Z; k->oBu = o; o += 1; { const int ev = s.eye > 0 && s.eyeW >= 2 && s.eyeH >= 2 && s.eyeAt >= 0 && s.eyeAt + s.eyeW * s.eyeH <= s.ni && E <= 1; k->eC1 = ev ? s.eye : 0; k->eC2 = ev ? (s.eye2 > 0 ? s.eye2 : s.eye) : 0; k->eW2 = ev ? (s.eyeW + 1) / 2 : 0; k->eH2 = ev ? (s.eyeH + 1) / 2 : 0; k->eN1 = k->eC1 * k->eW2 * k->eH2; k->eF = k->eC2 * k->eW2 * k->eH2; }
  k->oAdd = o; /* the optional parts' blocks (the eye first, then any part added later, each in its fixed place before the fast set; none: no room): the gradient norm sums them last (B4K_GNI) */
  k->oE1 = o; o += k->eC1 * 9; k->oEb1 = o; o += k->eC1; k->oE2 = o; o += k->eC2 * 9 * k->eC1; k->oEb2 = o; o += k->eC2; k->oWe = o; o += k->eF * 3 * H; /* the eye (none: no room, and everything after is where it was) */
  k->oFmu = o; o += E * B4_NI * B4_NO; /* each expert's fast set, as oSmu holds each one's slow set */ k->P = o; k->WS = B4W_HIN + H + (s.crOwn > 0 ? 1 : 0); /* (crOwn: the mark, after the state) */
  int q = 0;
#define B4_TAKE(name, n) k->name = blk ? blk + q : (float *)0; q += (n);
  B4_TAKE(hdr, B4_HDR) B4_TAKE(in, B4I_N) B4_TAKE(out, B4O_N) B4_TAKE(on, B4_NO)
  B4_TAKE(th, k->P) B4_TAKE(am, k->P) B4_TAKE(av, k->P) B4_TAKE(mk, k->P) B4_TAKE(pact, B4_NI + H + B4_NO + s.Z) B4_TAKE(ua, H)
  B4_TAKE(h, H) B4_TAKE(sdv, B4_NI) B4_TAKE(win, T * k->WS) B4_TAKE(omg, E * B4_NI * B4_NO) B4_TAKE(ep, s.ep * B4_EPW) B4_TAKE(exS, E * B4_EXS) B4_TAKE(recW, s.rec > 0 && E > 1 ? E * B4_REC_W : 0) B4_TAKE(recS, s.rec > 0 && E > 1 ? E * B4_RCS : 0) B4_TAKE(recT, s.rec > 0 && E > 1 ? E * E : 0) B4_TAKE(recG, s.rec > 0 && E > 1 ? E * (B4_NI + 1) : 0) B4_TAKE(recB, s.rec > 0 && E > 1 ? B4_NI : 0) B4_TAKE(recM, s.rec > 0 && E > 1 ? (E + 1) * 2 * B4_NI : 0) B4_TAKE(recV, s.rec > 0 && E > 1 && s.recCons > 0 ? E * B4_REC_W : 0) /* recV: each pattern's slow copy (B4Set recCons) */ B4_TAKE(sitM, s.sit > 0 ? s.sit * 2 * B4_NI : 0) B4_TAKE(sitS, s.sit > 0 ? (s.sit + 1) * B4_SITS : 0) B4_TAKE(sitF, s.sit > 0 ? B4_NI : 0) B4_TAKE(exSit, s.sit > 0 ? E : 0) B4_TAKE(fgS, E > 1 ? E * B4_FGS : 0) B4_TAKE(sgain, B4_NI) /* each sense's gain into the core (B4Set gainK), as a logarithm: the last of what a mind keeps (a mind saved before it lacks it: 0, none) */ B4_TAKE(silS, s.sil > 0 ? s.sil + 3 : 0) B4_TAKE(silB, s.sil > 0 ? s.sil * (T * k->WS + 1) : 0) /* (B4Set sil: after those, in a mind that has it) */
  k->nKeep = q; // a mind is the floats up to here; the rest is each thought's working, written before it is read
  B4_TAKE(g, k->P)
  B4_TAKE(sr, (T + 1) * H) B4_TAKE(sz, (T + 1) * H) B4_TAKE(sn, (T + 1) * H) B4_TAKE(sghn, (T + 1) * H) B4_TAKE(sho, (T + 1) * H)
  B4_TAKE(smu, (T + 1) * B4_NO) B4_TAKE(sdmu, (T + 1) * B4_NO) B4_TAKE(sV, T + 2) B4_TAKE(sdV, T + 2)
  B4_TAKE(dh, H) B4_TAKE(dhn, H) B4_TAKE(gx, 3 * H) B4_TAKE(gh, 3 * H) B4_TAKE(dgx, 3 * H) B4_TAKE(dgh, 3 * H)
  B4_TAKE(nzI, B4_DI) B4_TAKE(nzV, B4_DI) B4_TAKE(nzN, 4) B4_TAKE(perr, B4_NI) B4_TAKE(pl, B4_NI + 4) B4_TAKE(ak, B4_NO) B4_TAKE(lanes, B4_LANES)
  B4_TAKE(imX, B4_NI) B4_TAKE(imA, B4_NO) B4_TAKE(imBase, B4_NI) B4_TAKE(imSc, B4_PLAN_MAX + 4) B4_TAKE(imM, B4_PLAN_MAX * B4_NO) B4_TAKE(zz, s.Z) B4_TAKE(dza, s.Z) B4_TAKE(epD, s.ep + 1) B4_TAKE(epWt, s.ep + 1) B4_TAKE(sAdv, T + 2) B4_TAKE(imU, B4_PLAN_MAX)
  B4_TAKE(wU, (T + 1) * B4_DI) B4_TAKE(wGX, (T + 1) * 3 * H) B4_TAKE(wSm, (T + 1) * B4_NO) B4_TAKE(wSv, T + 1) B4_TAKE(sh, (T + 2) * H) B4_TAKE(wA, T * B4_NO) B4_TAKE(zzA, T * s.Z) B4_TAKE(dzaA, T * s.Z) B4_TAKE(perrA, T * B4_NI) B4_TAKE(pqA, T * B4_NI)
  B4_TAKE(geR, T + 1) B4_TAKE(gU, T + 1) B4_TAKE(dgxA, T * 3 * H) B4_TAKE(dghA, T * 3 * H) B4_TAKE(d0, T * H) B4_TAKE(sLp, T + 1) B4_TAKE(sCf, T + 1) B4_TAKE(sOp, T + 1) B4_TAKE(one, 1) B4_TAKE(wPre, B4_DI) B4_TAKE(lanes2, B4_LANES) B4_TAKE(lanes3, B4_LANES) B4_TAKE(ng, 4) B4_TAKE(uo, H) B4_TAKE(sdmuE, E > 1 ? T * E * B4_NO : T * B4_NO) B4_TAKE(wEx, T + 2) B4_TAKE(zqA, T * s.Z) B4_TAKE(sdmuF, E > 1 ? T * E * B4_NO : 0) B4_TAKE(sPc, s.cat > 0 ? (T + 3) * B4_NO + 2 * (T + 2) : 0) B4_TAKE(imW, k->WS)
  B4_TAKE(eP, (T + 1) * k->eN1) B4_TAKE(eI, (T + 1) * k->eN1) B4_TAKE(eFt, (T + 1) * k->eF) B4_TAKE(edF, T * k->eF) B4_TAKE(edP, T * k->eN1) B4_TAKE(eNowP, k->eN1) B4_TAKE(eNowI, k->eN1) B4_TAKE(eNow, k->eF) B4_TAKE(eA, k->eC1 * (k->eC1 > 0 ? s.eyeW * s.eyeH : 0)) B4_TAKE(eT, (T + 1) * k->eN1)
#undef B4_TAKE
  return q;
}
B4_FN int b4k_fg_on(const B4K *k, int c) { return k->E > 1 ? k->fgS[c * B4_FGS] != 0 : k->hdr[B4H_FG] != 0; } // the gate (B4Set fg): do expert c's fast links act now

B4_FN float b4_exp(float x) {
  if (x > 30.f) x = 30.f;
  if (x < -30.f) x = -30.f;
  const float t = x * 1.44269504f; const int n = (int)(t + (t >= 0 ? 0.5f : -0.5f)); const float nf = (float)n;
  const float r = (x - nf * 0.693359375f) + nf * 2.12194440e-4f;
  const float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));
  union { float f; uint32_t u; } sc; sc.u = (uint32_t)(n + 127) << 23; return p * sc.f;
}
B4_FN float b4_tanh(float x) { const float e = b4_exp(2.f * x); return (e - 1.f) / (e + 1.f); }
B4_FN float b4_sig(float x) { return 1.f / (1.f + b4_exp(-x)); }
B4_FN float b4_dot(const float *a, const float *b, int n) {
  float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}; int i = 0;
  for (; i + 8 <= n; i += 8) for (int l = 0; l < 8; l++) s[l] += a[i + l] * b[i + l];
  for (int l = 0; i < n; i++, l++) s[l] += a[i] * b[i];
  return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
}

// Imagination's own draws: whole-number hashing and sums alone, so the GPU's are the CPU's.
B4_FN uint32_t b4_hash(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
B4_FN float b4_gauss(uint32_t seed, int c, int o) { const uint32_t a = b4_hash(seed + 0x9e3779b9U * (uint32_t)(c * 64 + o + 1)), b = b4_hash(a ^ 0x85ebca6bU); const int q = (int)(a & 0xffff) + (int)(a >> 16) + (int)(b & 0xffff) + (int)(b >> 16); return (float)(q - 131070) * 2.6429e-5f; } // four uniform draws summed: near enough a unit normal

// Choices as draws (B4Set cat). An output that is one of a choice's options has its group's number + 2 in `on` (1: an output of the
// usual kind); a group's outputs are side by side. All of these are one thread's work.
B4_FN int b4k_cat(const B4K *k, int o) { return k->s.cat > 0 && k->on[o] >= 2.f; }
B4_FN int b4k_cat_n(const B4K *k, int o) { int n = 1; for (int q = o - 1; q >= 0 && k->on[q] == k->on[o]; q--) n++; for (int q = o + 1; q < B4_NO && k->on[q] == k->on[o]; q++) n++; return n; } // how many options the choice that output o belongs to has
// The temperature of a choice of n options: 1 at the usual exploration for 16 options or more, half that for 4 or fewer, between for
// between (a choice of few is learned faster drawn sharply; a choice of many needs the softness to stay learned), times catT.
B4_FN float b4k_tau(const B4K *k, float sig, int n) { const float f = n <= 4 ? 0.5f : n >= 16 ? 1.f : 0.5f + (float)(n - 4) / 24.f, t = 2.f * sig * k->s.catT * f; return t < 0.05f ? 0.05f : t; }
// every choice's chances from its options' preferences l (into p; 0 at an output that is not an option)
B4_FN void b4k_soft(const B4K *k, const float *l, float sig, float *p) {
  int o = 0; while (o < B4_NO) { if (!b4k_cat(k, o)) { p[o] = 0; o++; continue; }
    int e = o; float mx = l[o], sum = 0; while (e < B4_NO && k->on[e] == k->on[o]) { if (l[e] > mx) mx = l[e]; e++; }
    const float tau = b4k_tau(k, sig, e - o);
    for (int q = o; q < e; q++) { p[q] = b4_exp((l[q] - mx) / tau); sum += p[q]; }
    for (int q = o; q < e; q++) p[q] /= sum;
    o = e; } }
// openness for a choice's option: how far its chance is above an even share (0 at or under it, 1 when it is always taken)
B4_FN float b4k_cat_open(const B4K *k, int o, float p) { const float u = 1.f / (float)b4k_cat_n(k, o); return p > u ? (p - u) / (1.f - u) : 0.f; }
// how many times likelier (or less) what a thought chose is now (chances p) than when it chose (preferences l0; m: 1 at each option taken)
B4_FN float b4k_cat_ratio(const B4K *k, const float *p, const float *l0, const float *m, float sig) {
  float r = 1.f; int o = 0; while (o < B4_NO) { if (!b4k_cat(k, o)) { o++; continue; }
    int e = o, c = o; float mx = l0[o], sum = 0; while (e < B4_NO && k->on[e] == k->on[o]) { if (l0[e] > mx) mx = l0[e]; if (m[e] > 0.5f) c = e; e++; }
    const float tau = b4k_tau(k, sig, e - o);
    for (int q = o; q < e; q++) sum += b4_exp((l0[q] - mx) / tau);
    const float p0 = b4_exp((l0[c] - mx) / tau) / sum; r *= p[c] / (p0 > 1e-12f ? p0 : 1e-12f); o = e; }
  return r > 1e6f ? 1e6f : r; }
// the draw: for each choice, the option taken (m: 1 there, 0 at its others); c: which of this thought's draws (0: the one it makes; others: imagined). drv: an option driven from outside (brain4.h b4_feed) is the one taken (the most driven, if several)
B4_FN void b4k_cat_draw(const B4K *k, const float *l, float sig, uint32_t seed, int c, float *m, float *p, int drv) {
  b4k_soft(k, l, sig, p);
  int o = 0, g = 0; while (o < B4_NO) { if (!b4k_cat(k, o)) { o++; continue; }
    int e = o, take = -1; while (e < B4_NO && k->on[e] == k->on[o]) e++;
    if (drv) for (int q = o; q < e; q++) if (k->in[B4I_DRV_ON + q] != 0 && (take < 0 || k->in[B4I_DRV + q] > k->in[B4I_DRV + take])) take = q;
    if (take < 0 && !(sig > 0)) { take = o; for (int q = o + 1; q < e; q++) if (l[q] > l[take]) take = q; }
    if (take < 0) { const float u = (float)(b4_hash((seed + 0x9e3779b9U * (uint32_t)(c * 64 + g + 1)) ^ 0x1b873593U) >> 8) * 5.9604645e-8f; float acc = 0; take = e - 1; for (int q = o; q < e; q++) { acc += p[q]; if (u < acc) { take = q; break; } } }
    for (int q = o; q < e; q++) m[q] = q == take ? 1.f : 0.f;
    o = e; g++; } }

// The thought's nonzero inputs: senses first, then what it last did.
B4_FN void b4k_mm(float *G, int gs, int R, int C, const float *A, int sat, int sar, const float *B, int sb, int n, int mode, const float *init);
// The eye (B4Set eye): from `rows` images (row j at X + j * xs, eyeW x eyeH) the first layer pooled (P1: filter, then place; I1: the
// pixel each largest was at) and the second layer (F: filter, then place). A filter's weights: the first layer's 9 by place (row by
// row); the second layer's by place, then by the map they read. Each number is one sum in a fixed order (the bias, then its terms
// by place and map), so the GPU's (an element a thread) and the CPU's (a term at a time over whole rows) are the same bits: a term
// of exactly 0 changes no sum's value.
B4_FN void b4k_eye_fwd(const B4K *k, const float *X, int xs, int rows, float *P1, float *I1, float *F) {
  const int C1 = k->eC1, C2 = k->eC2, W = k->s.eyeW, Hh = k->s.eyeH, W2 = k->eW2, H2 = k->eH2, S2 = W2 * H2, N1 = k->eN1, NF = k->eF; const float *th = k->th;
#ifdef __CUDACC__
  B4_PAR(e, rows * N1) { const int j = e / N1, q = e - j * N1, c = q / S2, p = q - c * S2, py = p / W2, px = p - py * W2; const float *img = X + j * xs, *w = th + k->oE1 + c * 9; float best = 0; int bi = (2 * py) * W + 2 * px;
    for (int d = 0; d < 4; d++) { const int y = 2 * py + (d >> 1), x = 2 * px + (d & 1); if (y >= Hh || x >= W) continue; float acc = th[k->oEb1 + c];
      for (int t = 0; t < 9; t++) { const int yy = y + t / 3 - 1, xx = x + t % 3 - 1; if (yy < 0 || yy >= Hh || xx < 0 || xx >= W) continue; const float v = img[yy * W + xx]; if (v != 0) acc += w[t] * v; }
      if (acc > best) { best = acc; bi = y * W + x; } }
    P1[e] = best; I1[e] = (float)bi; }
  B4_SYNC;
  B4_PAR(e, rows * NF) { const int j = e / NF, q = e - j * NF, c = q / S2, p = q - c * S2, y = p / W2, x = p - y * W2; const float *in = P1 + j * N1, *w = th + k->oE2 + c * 9 * C1; float acc = th[k->oEb2 + c];
    for (int t = 0; t < 9; t++) { const int yy = y + t / 3 - 1, xx = x + t % 3 - 1; if (yy < 0 || yy >= H2 || xx < 0 || xx >= W2) continue; for (int a = 0; a < C1; a++) { const float v = in[a * S2 + yy * W2 + xx]; if (v != 0) acc += w[t * C1 + a] * v; } }
    F[e] = acc > 0 ? acc : 0.f; }
  B4_SYNC;
#else
  for (int j = 0; j < rows; j++) { const float *img = X + j * xs; float *A = k->eA, *Pj = P1 + j * N1, *Ij = I1 + j * N1, *Fj = F + j * NF;
    for (int c = 0; c < C1; c++) { float *Ac = A + c * W * Hh; const float b = th[k->oEb1 + c]; for (int i = 0; i < W * Hh; i++) Ac[i] = b;
      for (int t = 0; t < 9; t++) { const int dy = t / 3 - 1, dx = t % 3 - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? Hh - 1 : Hh, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W; const float w = th[k->oE1 + c * 9 + t];
        for (int y = y0; y < y1; y++) { float *o = Ac + y * W; const float *in = img + (y + dy) * W + dx; for (int x = x0; x < x1; x++) o[x] += w * in[x]; } }
      for (int py = 0; py < H2; py++) for (int px = 0; px < W2; px++) { float best = 0; int bi = (2 * py) * W + 2 * px;
        for (int d = 0; d < 4; d++) { const int y = 2 * py + (d >> 1), x = 2 * px + (d & 1); if (y >= Hh || x >= W) continue; const float acc = Ac[y * W + x]; if (acc > best) { best = acc; bi = y * W + x; } }
        Pj[c * S2 + py * W2 + px] = best; Ij[c * S2 + py * W2 + px] = (float)bi; } }
    for (int c = 0; c < C2; c++) { float *Fc = Fj + c * S2; const float b = th[k->oEb2 + c]; for (int i = 0; i < S2; i++) Fc[i] = b;
      for (int t = 0; t < 9; t++) { const int dy = t / 3 - 1, dx = t % 3 - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H2 - 1 : H2, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W2 - 1 : W2;
        for (int a = 0; a < C1; a++) { const float w = th[k->oE2 + (c * 9 + t) * C1 + a]; const float *Pa = Pj + a * S2;
          for (int y = y0; y < y1; y++) { float *o = Fc + y * W2; const float *in = Pa + (y + dy) * W2 + dx; for (int x = x0; x < x1; x++) o[x] += w * in[x]; } } }
      for (int i = 0; i < S2; i++) Fc[i] = Fc[i] > 0 ? Fc[i] : 0.f; } }
#endif
}
// The eye's part of b4k_learn's way back: from the gradients at the core's gates (dgxA, n thoughts) to the gradient at each of the
// second layer's numbers (through the eye's links), at the links, at the second layer's filters, at the pooled first layer, and at
// the first layer's filters (each where its largest was). Every gradient is one sum in a fixed order, written once.
B4_FN void b4k_eye_back(const B4K *k, const float *X, int xs, int n) {
  const int C1 = k->eC1, C2 = k->eC2, W = k->s.eyeW, Hh = k->s.eyeH, W2 = k->eW2, H2 = k->eH2, S2 = W2 * H2, N1 = k->eN1, NF = k->eF, H3 = 3 * k->s.H; const float *th = k->th, *P1 = k->eP, *I1 = k->eI, *F = k->eFt; float *g = k->g, *dF = k->edF, *dP = k->edP;
  { const int fl = k->s.eyeFl != 0; B4_PAR(e, n * NF) { const int j = e / NF, f = e - j * NF; const float d = F[e] > 0 || fl ? b4_dot(k->dgxA + j * H3, th + k->oWe + f * H3, H3) : 0.f; dF[e] = F[e] > 0 || d < 0 ? d : 0.f; } } // (eyeFl) a unit at 0: only what would raise it
  b4k_mm(g + k->oWe, H3, NF, H3, F, NF, 1, k->dgxA, H3, n, 0, (const float *)0);
  B4_SYNC;
  B4_PAR(c, C2) { float acc = 0; for (int j = 0; j < n; j++) { const float *d = dF + j * NF + c * S2; for (int p = 0; p < S2; p++) acc += d[p]; } g[k->oEb2 + c] = acc; }
#ifdef __CUDACC__
  B4_PAR(e, C2 * 9 * C1) { const int c = e / (9 * C1), r = e - c * 9 * C1, t = r / C1, a = r - t * C1, dy = t / 3 - 1, dx = t % 3 - 1; float acc = 0;
    for (int j = 0; j < n; j++) { const float *d = dF + j * NF + c * S2, *in = P1 + j * N1 + a * S2; for (int p = 0; p < S2; p++) { const float dv = d[p]; if (dv == 0) continue; const int y = p / W2 + dy, x = p % W2 + dx; if (y < 0 || y >= H2 || x < 0 || x >= W2) continue; acc += dv * in[y * W2 + x]; } }
    g[k->oE2 + e] = acc; }
  B4_PAR(e, n * N1) { const int j = e / N1, q = e - j * N1, a = q / S2, p = q - a * S2, y = p / W2, x = p - y * W2; float acc = 0;
    if (P1[e] > 0 || k->s.eyeFl != 0) for (int c = 0; c < C2; c++) { const float *d = dF + j * NF + c * S2; for (int t = 0; t < 9; t++) { const int yo = y - (t / 3 - 1), xo = x - (t % 3 - 1); if (yo < 0 || yo >= H2 || xo < 0 || xo >= W2) continue; acc += th[k->oE2 + (c * 9 + t) * C1 + a] * d[yo * W2 + xo]; } }
    dP[e] = P1[e] > 0 || acc < 0 ? acc : 0.f; }
#else
  { float *PT = k->eT; for (int j = 0; j < n; j++) for (int a = 0; a < C1; a++) for (int p = 0; p < S2; p++) PT[j * N1 + p * C1 + a] = P1[j * N1 + a * S2 + p];
    for (int i = 0; i < C2 * 9 * C1; i++) g[k->oE2 + i] = 0;
    for (int c = 0; c < C2; c++) for (int j = 0; j < n; j++) { const float *d = dF + j * NF + c * S2; for (int p = 0; p < S2; p++) { const float dv = d[p]; if (dv == 0) continue; const int y0 = p / W2, x0 = p % W2;
        for (int t = 0; t < 9; t++) { const int y = y0 + t / 3 - 1, x = x0 + t % 3 - 1; if (y < 0 || y >= H2 || x < 0 || x >= W2) continue; float *gr = g + k->oE2 + (c * 9 + t) * C1; const float *in = PT + j * N1 + (y * W2 + x) * C1; for (int a = 0; a < C1; a++) gr[a] += dv * in[a]; } } }
    for (int i = 0; i < n * N1; i++) dP[i] = 0;
    for (int j = 0; j < n; j++) for (int c = 0; c < C2; c++) { const float *d = dF + j * NF + c * S2;
      for (int t = 0; t < 9; t++) { const int dy = t / 3 - 1, dx = t % 3 - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H2 - 1 : H2, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W2 - 1 : W2;
        for (int a = 0; a < C1; a++) { const float w = th[k->oE2 + (c * 9 + t) * C1 + a]; float *da = dP + j * N1 + a * S2;
          for (int y = y0; y < y1; y++) { float *o = da + (y + dy) * W2 + dx; const float *in = d + y * W2; for (int x = x0; x < x1; x++) o[x] += w * in[x]; } } } }
    { const int fl = k->s.eyeFl != 0; for (int i = 0; i < n * N1; i++) if (!(P1[i] > 0) && !(fl && dP[i] < 0)) dP[i] = 0; } }
#endif
  B4_SYNC;
  B4_PAR(e, C1 * 10) { const int c = e / 10, t = e - c * 10; float acc = 0;
    for (int j = 0; j < n; j++) { const float *d = dP + j * N1 + c * S2, *ii = I1 + j * N1 + c * S2, *img = X + j * xs;
      for (int p = 0; p < S2; p++) { const float dv = d[p]; if (dv == 0) continue; if (t == 9) { acc += dv; continue; } const int bi = (int)ii[p], y = bi / W + t / 3 - 1, x = bi % W + t % 3 - 1; if (y < 0 || y >= Hh || x < 0 || x >= W) continue; acc += dv * img[y * W + x]; } }
    g[t == 9 ? k->oEb1 + c : k->oE1 + c * 9 + t] = acc; }
  B4_SYNC;
}
B4_FN void b4k_nz(const B4K *k, const float *x, const float *ap) {
  B4_SEQ { int n = 0, nx = 0;
    for (int j = 0; j < B4_NI; j++) if (x[j] != 0) { k->nzI[n] = (float)j; k->nzV[n] = x[j]; n++; }
    nx = n;
    for (int o = 0; o < B4_NO; o++) if (ap[o] != 0) { k->nzI[n] = (float)(B4_NI + o); k->nzV[n] = ap[o]; n++; }
    k->nzN[0] = (float)n; k->nzN[1] = (float)nx; }
  B4_SYNC;
}
// The core's step: from the state hin and the inputs b4k_nz listed, into slot's gates and state.
B4_FN void b4k_gru(const B4K *k, const float *hin, int slot) {
  const int H = k->s.H, H3 = 3 * H, n = (int)k->nzN[0]; const float *th = k->th;
#ifdef __CUDACC__
  B4_PAR(i, H3) { float acc = th[k->oB + i]; for (int q = 0; q < n; q++) acc += th[k->oWx + (int)k->nzI[q] * H3 + i] * k->nzV[q]; for (int f = 0; f < k->eF; f++) { const float v = k->eNow[f]; if (v != 0) acc += th[k->oWe + f * H3 + i] * v; } /* the eye (b4k_eye_fwd's, for this thought) */ k->gx[i] = acc; k->gh[i] = b4_dot(th + k->oUh + i * H, hin, H); }
#else // the same sums in the same order, an input at a time (B4_CPU_ORDER: each element still adds its terms by rising index)
  for (int i = 0; i < H3; i++) k->gx[i] = th[k->oB + i];
  for (int q = 0; q < n; q++) { const float *w = th + k->oWx + (int)k->nzI[q] * H3; const float v = k->nzV[q]; for (int i = 0; i < H3; i++) k->gx[i] += w[i] * v; }
  for (int f = 0; f < k->eF; f++) { const float v = k->eNow[f]; if (v == 0) continue; const float *w = th + k->oWe + f * H3; for (int i = 0; i < H3; i++) k->gx[i] += w[i] * v; }
  for (int i = 0; i < H3; i++) k->gh[i] = b4_dot(th + k->oUh + i * H, hin, H);
#endif
  B4_SYNC;
  float *r = k->sr + slot * H, *z = k->sz + slot * H, *nn = k->sn + slot * H, *ghn = k->sghn + slot * H, *ho = k->sho + slot * H;
  B4_PAR(i, H) { r[i] = b4_sig(k->gx[i] + k->gh[i]); z[i] = b4_sig(k->gx[H + i] + k->gh[H + i]); ghn[i] = k->gh[2 * H + i] + th[k->oBnh + i]; nn[i] = b4_tanh(k->gx[2 * H + i] + r[i] * ghn[i]); ho[i] = nn[i] + z[i] * (hin[i] - nn[i]); }
  B4_SYNC;
}
// The policy's means and the value, from slot's state and the senses b4k_nz listed.
B4_FN void b4k_heads(const B4K *k, int slot) {
  const int H = k->s.H, nx = (int)k->nzN[1], c = k->E > 1 ? (int)k->hdr[B4H_EXCUR] : 0, oS = k->oSmu + c * B4_NI * B4_NO, oB = k->oBmu + c * B4_NO, oW = k->oWmu + c * B4_NO * H, oF = k->oFmu + c * B4_NI * B4_NO; const int fgOff = k->s.fg > 0 && !b4k_fg_on(k, c); /* the core's own turn: its fast links do not act */ const float *th = k->th, *ho = k->sho + slot * H; float *mu = k->smu + slot * B4_NO; // c: the expert in charge
  B4_PAR(o, B4_NO) { float acc = 0; if (k->on[o] != 0) { float sm = 0; for (int q = 0; q < nx; q++) sm += k->nzV[q] * th[oS + (int)k->nzI[q] * B4_NO + o]; if (!fgOff) for (int q = 0; q < nx; q++) sm += k->nzV[q] * th[oF + (int)k->nzI[q] * B4_NO + o]; acc = (th[oB + o] + b4_dot(th + oW + o * H, ho, H)) + sm; } mu[o] = acc; }
  B4_SEQ { float sv = 0; for (int q = 0; q < nx; q++) sv += k->nzV[q] * th[k->oSv + (int)k->nzI[q]]; k->sV[slot] = (th[k->oBv] + b4_dot(th + k->oWv, ho, H)) + sv; }
  B4_SYNC;
}
// The imagination layer: from a state and an act, its units (into zz).
B4_FN void b4k_imag(const B4K *k, const float *ho, const float *a) {
  const int H = k->s.H, Z = k->s.Z; const float *th = k->th;
  B4_PAR(i, Z) { const float *w = th + k->oWz + i * (H + B4_NO); float acc = th[k->oBz + i] + b4_dot(w, ho, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) acc += w[H + o] * a[o]; k->zz[i] = b4_tanh(acc); }
  B4_SYNC;
}
B4_FN int b4k_at(const B4K *k, int pos, int j, int n) { const int T = k->s.T; int e = pos - n + j; while (e < 0) e += T; return e % T; } // the j-th of the n thoughts before pos in a ring
B4_FN int b4k_entry(const B4K *k, int j, int n) { return b4k_at(k, (int)k->hdr[B4H_POS], j, n); } // the j-th of the last n thoughts

// A product summed over a run of rows: G[r][c] = start + the sum over t (rising; a zero A is passed over) of A[t][r] * B[t][c], for R x C
// elements, each worked out whole by one thread and written once. G[r][c] is G[r * gs + c], A[t][r] is A[t * sat + r * sar], B[t][c] is
// B[t * sb + c]. mode 0: start at 0; 1: at init[c]; 2: at what G[r][c] holds. Every gradient of b4k_learn is one of these (a weight's
// gradient is the sum, over the window's thoughts, of what reached its unit times what fed it), and so are the products that carry the
// gradients back. The GPU gives each element to a thread; the CPU takes a row of G at a time and adds whole rows of B to it. Either way
// an element's terms are added in the same order, so the bits are the same. No B4_SYNC here: the caller places it.
B4_FN void b4k_mm(float *G, int gs, int R, int C, const float *A, int sat, int sar, const float *B, int sb, int n, int mode, const float *init) {
#ifdef __CUDACC__
  B4_PAR(e, R * C) { const int r = e / C, c = e - r * C; const float *a = A + r * sar, *b = B + c; float acc = mode == 0 ? 0.f : mode == 1 ? init[c] : G[r * gs + c];
    for (int t = 0; t < n; t++) { const float av = a[t * sat]; if (av != 0) acc += av * b[t * sb]; }
    G[r * gs + c] = acc; }
#else
  for (int r = 0; r < R; r++) { float *g = G + r * gs; const float *a = A + r * sar;
    if (mode == 0) for (int c = 0; c < C; c++) g[c] = 0; else if (mode == 1) for (int c = 0; c < C; c++) g[c] = init[c];
    for (int t = 0; t < n; t++) { const float av = a[t * sat]; if (av == 0) continue; const float *b = B + t * sb; for (int c = 0; c < C; c++) g[c] += av * b[c]; } }
#endif
}

// A core's parts, for growing and shrinking its width (b4k_learn's tail). One part unless experts split the core (the add-ons define
// these from their own settings: how many parts, which is in charge, and whether it may widen now).
#define B4_PARTS(k) ((k)->s.exShare ? 1 : (k)->E)
#define B4_PART_NOW(k) ((k)->E > 1 && !(k)->s.exShare ? (int)(k)->hdr[B4H_EXCUR] : 0)
#define B4_PART_MAY(k) 1
#ifndef B4_PARTS
#define B4_PARTS(k) 1
#define B4_PART_NOW(k) 0
#define B4_PART_MAY(k) 1
#endif
#define B4_PART_FLOOR 2 // the fewest living units a part keeps (the user: "maybe some skills will keep 2 brain cells")
// Part p's units from its lo-th on, given life or returned to unborn (alive 1 or 0), for when a whole expert is added or lost; a
// part's units are p * H / parts on. Called by every thread alike, as b4k_unit is.
// A unit of the core born (mode 1) or returned to unborn (mode 0): every link that touches it. Born: its links in (from the senses, the
// last act and the living units) get small weights drawn from seed, its links out (to the living units' gates, the acts, the value,
// the predictions, the imagination layer) are there at 0. Unborn: all are marked -1 and zeroed. Each loop's writes are its own thread's.
B4_FN void b4k_unit(const B4K *k, int u, int mode, uint32_t seed) {
  const int H = k->s.H, H3 = 3 * H, HA = H + B4_NO, Z = k->s.Z; const float mv = mode ? 1.f : -1.f, sx = 0.3f * k->s.wsc, su = 0.7f * k->s.wsc / sqrtf((float)H);
  float *th = k->th, *mk = k->mk, *am = k->am, *av = k->av;
#define B4_LINK(i, w) { const int i_ = (i); if (mk[i_] != -2.f) { mk[i_] = mv; th[i_] = mode ? (w) : 0.f; am[i_] = 0; av[i_] = 0; } } // -2: never a link (another expert's part), left as it is
  B4_PAR(e, 3 * B4_DI) { const int q = e / 3, g = e - q * 3, nl = B4_NL(k), qn = q < B4_NI - nl ? q : q >= B4_NI ? q - nl : -1, en = qn >= 0 ? qn * 3 + g : e; /* (width0) the draws of the mind without its slots; a slot's from a seed of its own */ B4_LINK(k->oWx + q * H3 + g * H + u, sx * b4_gauss(qn >= 0 ? seed : seed ^ 0x5107c0deU, en >> 6, en & 63)) }
  B4_PAR(e, H3) { const int g = e / H, c = e - g * H; if (mode == 0 || c == u || k->ua[c] != 0) { B4_LINK(k->oUh + (g * H + u) * H + c, su * b4_gauss(seed ^ 0x51ed270bU, e >> 6, e & 63)) } // in, from the living units (and itself)
    if (c != u && (mode == 0 || k->ua[c] != 0)) { B4_LINK(k->oUh + e * H + u, 0.f) } }                                                                                            // out, to the living units' gates
  B4_PAR(e, 3 * k->eF) { const int f = e / 3, gq = e - f * 3; B4_LINK(k->oWe + f * H3 + gq * H + u, 0.f) } // the eye's links to it: from nothing
  B4_PAR(g, 3) { B4_LINK(k->oB + g * H + u, 0.f) }
  B4_PAR(o, k->E * B4_NO) { B4_LINK(k->oWmu + o * H + u, 0.f) }
  B4_PAR(s, B4_NI) { B4_LINK(k->oWp + s * HA + u, 0.f) }
  B4_PAR(i, Z) { B4_LINK(k->oWz + i * HA + u, 0.f) }
  B4_SEQ { B4_LINK(k->oBnh + u, 0.f) B4_LINK(k->oWv + u, 0.f) B4_LINK(k->oWr + u, 0.f) }
#undef B4_LINK
  B4_SYNC;
  B4_SEQ { k->ua[u] = mode ? 1.f : 0.f; k->pact[B4_NI + u] = mode ? 1e-4f : 0.f; k->hdr[B4H_UNITS] += mode ? 1.f : -1.f; k->hdr[mode ? B4H_BORN : B4H_DIED] += 1.f; }
  B4_SYNC;
}

B4_FN void b4k_part_units(const B4K *k, int p, int parts, int lo, int hi, int alive, uint32_t seed) {
  const int Hp = k->s.H / (parts > 0 ? parts : 1);
  for (int j = lo; j < hi && j < Hp; j++) { const int u = p * Hp + j; if ((k->ua[u] != 0) != (alive != 0)) b4k_unit(k, u, alive, seed + 2246822519U * (uint32_t)u); }
}

// Pruning and growth over one block of weights (B4Set prune): R x C links at th + off; the unit feeding link (r, c) has been active by
// preR[r] (if preR) or preC[c] (the mean of its square). First the block's means over the links that are there (use, and the gradient's
// usual size), each summed in lanes in a fixed order; then every link is judged against them, each by one thread.
B4_FN void b4k_prune(const B4K *k, int off, int R, int C, const float *preR, const float *preC) {
  const int n = R * C; const float *th = k->th + off, *av = k->av + off; float *mk = k->mk + off;
  for (int l = B4_TID; l < B4_LANES; l += B4_NT) { float su = 0, sg = 0, cn = 0;
    for (int e = l; e < n; e += B4_LANES) if (mk[e] > 0) { const float w = th[e] < 0 ? -th[e] : th[e]; su += w * sqrtf(preR ? preR[e / C] : preC[e % C]); sg += sqrtf(av[e]); cn += 1.f; }
    k->lanes[l] = su; k->lanes2[l] = sg; k->lanes3[l] = cn; }
  B4_SYNC;
  B4_SEQ { float su = 0, sg = 0, cn = 0; for (int l = 0; l < B4_LANES; l++) { su += k->lanes[l]; sg += k->lanes2[l]; cn += k->lanes3[l]; }
    k->hdr[B4H_LINKS] += cn; k->hdr[B4H_LINKS_OF] += (float)n; k->pl[B4_NI + 2] = cn > 0 ? k->s.prM * su / cn : 0.f; k->pl[B4_NI + 3] = cn > 0 ? k->s.grG * sg / cn : 0.f; }
  B4_SYNC;
  { const float tU = k->pl[B4_NI + 2], tG = k->pl[B4_NI + 3]; float *thw = k->th + off, *am = k->am + off;
    for (int l = B4_TID; l < B4_LANES; l += B4_NT) { float lost = 0, grown = 0;
      for (int e = l; e < n; e += B4_LANES) { const float ga = am[e] < 0 ? -am[e] : am[e];
        if (mk[e] > 0) { const float w = thw[e] < 0 ? -thw[e] : thw[e]; if (w * sqrtf(preR ? preR[e / C] : preC[e % C]) < tU && ga < tG && sqrtf(av[e]) < tG) { mk[e] = 0; thw[e] = 0; am[e] = 0; lost += 1.f; } }
        else if (mk[e] == 0 && tG > 0 && ga > tG) { mk[e] = 1.f; grown += 1.f; } }
      k->lanes[l] = lost; k->lanes2[l] = grown; } }
  B4_SYNC;
  B4_SEQ { float lost = 0, grown = 0; for (int l = 0; l < B4_LANES; l++) { lost += k->lanes[l]; grown += k->lanes2[l]; } k->hdr[B4H_PRUNED] += lost; k->hdr[B4H_GROWN] += grown; }
  B4_SYNC;
}

// Learning: one step down the gradient over the window of recent thoughts (truncated backpropagation through time). What it descends:
// its policy's surrogate (the advantage of what it did, by temporal differences on what it felt, with a clip on how far a reused
// thought may move it), its value's error against the returns, and its error predicting how its senses change next.
// win, pos, n: the thoughts learned from (the n before pos in the ring win); xNow: the senses that followed the last of them; rp: a kept
// stretch lived again (self-imitation, sil; the old replay and its B4Set seg were removed): the world model and the values learn from it, the acts do not, and nothing of its present is touched.
// How it is laid out (native/findings/brain_v4_evo.md, the GPU): only the core's own recurrence goes a thought at a time (forward, then
// back). Everything else is worked out for all the window's thoughts at once, and each weight's gradient is summed over the window in
// one pass and written once (b4k_mm), not added to at every thought.
// The gradient norm's summing order (b4k_learn): the ic-th weight summed is weight B4K_GNI(k, ic, P). L = oFmu - oAdd is the optional parts'
// room; the order is the base mind's weights (0 .. oAdd - 1), its fast set (oFmu .. P - 1), then the optional blocks (oAdd .. oFmu - 1).
// With no optional part (L 0) it is the identity: the same lanes in the same order as before the fix. A new optional part with weights
// among th must be laid out between oAdd and oFmu (after the eye), so it is summed last too; a part with its own room (the key, attention,
// the self models) never enters this sum. B4K_GNI_OLD (a build flag, for the silent check only): the order as it was before the fix.
#ifdef B4K_GNI_OLD
#define B4K_GNI(k, ic, P) (ic)
#else
#define B4K_GNI(k, ic, P) ((ic) < (k)->oAdd ? (ic) : (ic) < (P) - ((k)->oFmu - (k)->oAdd) ? (ic) + ((k)->oFmu - (k)->oAdd) : (k)->oAdd + (ic) - ((P) - ((k)->oFmu - (k)->oAdd)))
#endif
// (width0, B4_NL) A mind with slots sums its gradient norm in the order of the same mind without them (B4K_GNI's order with every slot
// weight left out: the base mind's, its fast set, the optional blocks), then its slots' weights in their layout order. A silent slot's
// gradients are all 0, so each lane holds the narrow mind's sum to the bit. The slots' weights lie in these ranges (address order):
// their rows of the links into the core, of each expert's slow direct links, of the value's direct links, of the senses' predictions
// (weights, biases, from the imagination layer), and of each expert's fast set.
#define B4_SLOTSEG (2 * 32 + 6)
B4_FN int b4k_slot_segs(const B4K *k, int *sa, int *sb) {
  const int NI = B4_NI, NA = B4_NIA(k), NO = B4_NO, H3 = 3 * k->s.H, HA = k->s.H + NO, Z = k->s.Z, E = k->E; int n = 0;
  if (NA >= NI) return 0;
  sa[n] = k->oWx + NA * H3; sb[n++] = k->oWx + NI * H3;
  for (int e = 0; e < E; e++) { sa[n] = k->oSmu + e * NI * NO + NA * NO; sb[n++] = k->oSmu + (e + 1) * NI * NO; }
  sa[n] = k->oSv + NA; sb[n++] = k->oSv + NI;
  sa[n] = k->oWp + NA * HA; sb[n++] = k->oWp + NI * HA;
  sa[n] = k->oBp + NA; sb[n++] = k->oBp + NI;
  sa[n] = k->oWpz + NA * Z; sb[n++] = k->oWpz + NI * Z;
  for (int e = 0; e < E; e++) { sa[n] = k->oFmu + e * NI * NO + NA * NO; sb[n++] = k->oFmu + (e + 1) * NI * NO; }
  return n;
}
// Lane l's part of the norm: the squares of the weights whose place in that order is l mod B4_LANES, added in that order (as the lanes
// of the usual sum are). c: the place in the order of the run's first weight.
B4_FN float b4k_gn_run(const float *g, int x, int y, int *c, int l, float s) {
  int j = (l - *c) % B4_LANES; if (j < 0) j += B4_LANES;
  for (int i = x + j; i < y; i += B4_LANES) s += g[i] * g[i];
  *c += y - x; return s;
}
B4_FN float b4k_gn_lane(const B4K *k, const float *g, int P, int l, const int *sa, const int *sb, int ns) {
  float s = 0; int c = 0;
  for (int ps = 0; ps < 3; ps++) { const int a = ps == 0 ? 0 : ps == 1 ? k->oFmu : k->oAdd, b = ps == 0 ? k->oAdd : ps == 1 ? P : k->oFmu; int x = a, q = 0;
    while (x < b) { while (q < ns && sb[q] <= x) q++;
      if (q < ns && sa[q] <= x) { x = sb[q] < b ? sb[q] : b; continue; } // in a slot's range: summed last
      const int y = q < ns && sa[q] < b ? sa[q] : b; s = b4k_gn_run(g, x, y, &c, l, s); x = y; } }
  for (int q = 0; q < ns; q++) s = b4k_gn_run(g, sa[q], sb[q], &c, l, s);
  return s;
}
#ifndef __CUDACC__
#define B4K_UST_B 7 /* (brain4.h b4_dbg_ust) outcome-size bins by |r|: under 0.01, 0.05, 0.2, 0.5, 1.5, over; the last row counts every read thought */
#define B4K_UST_K 10
static _Thread_local double *b4k_ust = 0; /* (brain4.h b4_dbg_ust) this thread's u read-out: B4K_UST_B x B4K_UST_K sums (changes nothing) */
static void b4k_ust_add(float r, float u, float gv, float rbar) { double *a = b4k_ust; const float ar = r < 0 ? -r : r, ag = gv < 0 ? -gv : gv, gb = gv - rbar, agb = gb < 0 ? -gb : gb;
  const int b = ar < 0.01f ? 0 : ar < 0.05f ? 1 : ar < 0.2f ? 2 : ar < 0.5f ? 3 : ar < 1.5f ? 4 : 5; double *q = a + b * B4K_UST_K; const double s1 = ar / (ar + ag + 1e-3f), s2 = ar / (ar + agb + 1e-3f);
  q[0] += 1; q[1] += u; q[2] += u >= 0.9f; q[3] += s1; q[4] += u * s1; q[5] += s2; q[6] += u * s2; q[7] += ag; q[8] += ar; q[9] += u * s1 >= 0.5; }
static float *b4k_dbg_u = 0; /* (brain4.h b4_dbg_u) each window thought's crCause u at the regular learning step, as b4k_dbg_adv */ static float *b4k_dbg_adv = 0; // (brain4.h b4_dbg_adv) where the regular learning step writes its window's advantages: n, then n values
#endif
B4_FN void b4k_learn(const B4K *k, float *win, int pos, int n, const float *xNow, int rp) {
  const int H = k->s.H, H3 = 3 * H, WS = k->WS, P = k->P, Z = k->s.Z, HA = H + B4_NO; const float *th = k->th; float *g = k->g;
  if (n < 2 && rp != 3) return;
  float *U = k->wU, *SH = k->sh, *AC = k->wA; const float inv = 1.f / (float)n; const int E = k->E, EN = E * B4_NO; const float *SE = E > 1 ? k->sdmuE : k->sdmu;
  // the window laid out in rows: what the core was fed at each thought (row n: now), the acts, and the state it starts from
  B4_PAR(i, P) g[i] = 0;
  B4_PAR(e, (n + 1) * B4_DI) { const int j = e / B4_DI, q = e - j * B4_DI; const float *w = win + b4k_at(k, pos, j < n ? j : n - 1, n) * WS; U[e] = j < n ? (q < B4_NI ? w[B4W_X + q] : w[B4W_AP + q - B4_NI]) : (q < B4_NI ? xNow[q] : w[B4W_A + q - B4_NI]); }
  B4_PAR(e, n * B4_NO) { const int j = e / B4_NO, o = e - j * B4_NO; AC[e] = win[b4k_at(k, pos, j, n) * WS + B4W_A + o]; }
  B4_PAR(e, n * B4_NI) { k->perrA[e] = 0; k->pqA[e] = 0; }
  B4_PAR(i, H) SH[i] = win[b4k_at(k, pos, 0, n) * WS + B4W_HIN + i];
  B4_PAR(j, n + 1) { float c = 0; if (E > 1) { c = j < n ? win[b4k_at(k, pos, j, n) * WS + B4W_EX] : k->hdr[B4H_EXCUR] + (k->s.fg > 0 && !b4k_fg_on(k, (int)k->hdr[B4H_EXCUR]) ? 0.5f : 0.f); if (!(c >= 0 && c < (float)E)) c = 0; } /* (gated, several experts: the expert + 0.5 where its fast links did not act) */ else if (k->s.fg > 0) c = j < n ? win[b4k_at(k, pos, j, n) * WS + B4W_EX] : k->hdr[B4H_FG]; /* one expert, gated fast links: whether they acted in that thought */ k->wEx[j] = c; } // which expert made each thought (row n: the one in charge now)
  B4_SEQ { k->one[0] = 1.f; }
  B4_SYNC;
  if (k->eF > 0) b4k_eye_fwd(k, U + k->s.eyeAt, B4_DI, n + 1, k->eP, k->eI, k->eFt); // the eye, on every thought's pixels, with the filters as they are now
  // forward through the window, with the weights as they are now. The inputs' part of every thought's gates, means and value first
  // (none of it waits on the state), then the core, a thought at a time; then every thought's means and value (row n: where it is now).
  b4k_mm(k->wGX, H3, n + 1, H3, U, 1, B4_DI, th + k->oWx, H3, B4_DI, 1, th + k->oB);
  if (E <= 1) b4k_mm(k->wSm, B4_NO, n + 1, B4_NO, U, 1, B4_DI, th + k->oSmu, B4_NO, B4_NI, 0, (const float *)0);
  else B4_PAR(e, (n + 1) * B4_NO) { const int j = e / B4_NO, o = e - j * B4_NO; const float *sm = th + k->oSmu + (int)k->wEx[j] * B4_NI * B4_NO + o, *u = U + j * B4_DI; float acc = 0; for (int q = 0; q < B4_NI; q++) if (u[q] != 0) acc += u[q] * sm[q * B4_NO]; k->wSm[e] = acc; } // each thought's by its own expert's links
  b4k_mm(k->wSv, 1, n + 1, 1, U, 1, B4_DI, th + k->oSv, 1, B4_NI, 0, (const float *)0);
  B4_SYNC;
  if (k->eF > 0) { b4k_mm(k->wGX, H3, n + 1, H3, k->eFt, 1, k->eF, th + k->oWe, H3, k->eF, 2, (const float *)0); B4_SYNC; } // and the eye's part of the gates
  if (E <= 1 && k->s.fg <= 0) b4k_mm(k->wSm, B4_NO, n + 1, B4_NO, U, 1, B4_DI, th + k->oFmu, B4_NO, B4_NI, 2, (const float *)0); // and the fast set of direct links, on top of the slow
  else B4_PAR(e, (n + 1) * B4_NO) { const int j = e / B4_NO, o = e - j * B4_NO, c = E > 1 ? (int)k->wEx[j] : 0; const float *fm = th + k->oFmu + c * B4_NI * B4_NO + o, *u = U + j * B4_DI; float acc = k->wSm[e]; if (E > 1 ? k->wEx[j] == (float)c : k->wEx[j] != 0) for (int q = 0; q < B4_NI; q++) if (u[q] != 0) acc += u[q] * fm[q * B4_NO]; k->wSm[e] = acc; } // (gated, B4Set fg: only in the thoughts they acted in)
  B4_SYNC;
  for (int j = 0; j <= n; j++) { const float *hin = SH + j * H, *gx = k->wGX + j * H3;
    B4_PAR(i, H3) k->gh[i] = b4_dot(th + k->oUh + i * H, hin, H);
    B4_SYNC;
    B4_PAR(i, H) { const float r = b4_sig(gx[i] + k->gh[i]), z = b4_sig(gx[H + i] + k->gh[H + i]), ghn = k->gh[2 * H + i] + th[k->oBnh + i], nn = b4_tanh(gx[2 * H + i] + r * ghn);
      k->sr[j * H + i] = r; k->sz[j * H + i] = z; k->sghn[j * H + i] = ghn; k->sn[j * H + i] = nn; SH[(j + 1) * H + i] = nn + z * (hin[i] - nn); }
    B4_SYNC; }
  B4_PAR(e, n * H) { const int j = e / H, i = e - j * H; win[b4k_at(k, pos, j, n) * WS + B4W_HIN + i] = SH[e]; } // its state at each thought, made afresh
  B4_PAR(e, (n + 1) * (B4_NO + 1)) { const int j = e / (B4_NO + 1), o = e - j * (B4_NO + 1); const float *ho = SH + (j + 1) * H;
    if (o < B4_NO) { const int c = (int)k->wEx[j] * B4_NO + o; k->smu[j * B4_NO + o] = k->on[o] != 0 ? (th[k->oBmu + c] + b4_dot(th + k->oWmu + c * H, ho, H)) + k->wSm[j * B4_NO + o] : 0.f; }
    else k->sV[j] = (th[k->oBv] + b4_dot(th + k->oWv, ho, H)) + k->wSv[j]; }
  B4_SYNC;
  B4_PAR(j, n) { const float *e = win + b4k_at(k, pos, j, n) * WS, *mu = k->smu + j * B4_NO; float s2 = e[B4W_SIG] * e[B4W_SIG]; if (s2 < 1e-4f) s2 = 1e-4f; float lp = 0; // how much likelier (or less) its act there is now than when it made it
    for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0 && !b4k_cat(k, o)) { const float dn = e[B4W_M + o] - mu[o], dl = e[B4W_M + o] - e[B4W_MU + o]; lp += (dl * dl - dn * dn) / (2.f * s2); }
    k->sLp[j] = lp;
    if (k->s.cat > 0) { float *pc = k->sPc + j * B4_NO; b4k_soft(k, mu, e[B4W_SIG], pc); k->sPc[(k->s.T + 3) * B4_NO + j] = b4k_cat_ratio(k, pc, e + B4W_MU, e + B4W_M, e[B4W_SIG]); } }
  B4_SYNC;
  #ifndef __CUDACC__
  const int ustOn = !rp && b4k_ust != 0; /* (b4_dbg_ust) u is computed for the read-out even with crCause 0 (as crCause=1 would); sCf is written over below before any use, so nothing changes */
#else
  const int ustOn = 0;
#endif
  if (k->s.crCause > 0 || ustOn) { const float cC = k->s.crCause > 0 ? k->s.crCause : 1.f; B4_PAR(j, n) { const float *e = win + b4k_at(k, pos, j, n) * WS; float u = 0.f; // (crCause) the share of what the thought brought that its act explains: the outcome head with the act made against with none
      if (e[B4W_R] != 0) { const float *ho = SH + (j + 1) * H, *a = AC + j * B4_NO, *wr = th + k->oWr; float dA = 0; for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) dA += wr[H + o] * a[o];
        for (int i = 0; i < Z; i++) { const float *w = th + k->oWz + i * HA; const float b = th[k->oBz + i] + b4_dot(w, ho, H); float acc = b; for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) acc += w[H + o] * a[o]; dA += th[k->oWrz + i] * (b4_tanh(acc) - b4_tanh(b)); }
        const float rr = e[B4W_R] < 0 ? -e[B4W_R] : e[B4W_R]; u = cC * (dA < 0 ? -dA : dA) / (rr + 1e-3f); u = u > 1.f ? 1.f : u; }
      k->sCf[j] = u; } B4_SYNC; } // (kept in sCf until the loop below writes each thought's own over it)
  B4_SEQ { // advantages by temporal differences with a trace, and the gradients at the policy and the value
    float advP = 0, passP = 0; // (crCause) the policy's trace: what is passed back leaves out the share of each outcome its own act explains
    float adv = 0, lossV = 0, rsum = 0; const float gam = k->s.gamma, lam = k->s.lam; float varD = k->hdr[B4H_VARD]; const float rbar = k->hdr[B4H_RBAR];
    { const float *e = win + b4k_at(k, pos, n - 1, n) * WS; const float d = (e[B4W_R] - rbar) + (e[B4W_TERM] != 0 ? 0.f : gam * k->sV[n]) - k->sV[n - 1]; if (!rp) { varD += 0.01f * (d * d - varD); k->hdr[B4H_VARD] = varD; k->out[B4O_DELTA] = d; } }
    const float scale = 1.f / sqrtf(varD + 0.01f);
    float rRef = 0; if (k->s.crCm == 4 && k->s.crCause > 0) { rRef = sqrtf(k->hdr[B4H_RVAR] > 0 ? k->hdr[B4H_RVAR] : 0.f); for (int j = 0; j < n; j++) { const float a = fabsf(win[b4k_at(k, pos, j, n) * WS + B4W_R]); if (a > rRef) rRef = a; } } /* (crCm 4) the usual size of an outcome here */
    for (int j = n - 1; j >= 0; j--) { const float *e = win + b4k_at(k, pos, j, n) * WS; const float live = e[B4W_TERM] != 0 ? 0.f : 1.f;
      float uj = k->s.crCause > 0 ? k->sCf[j] : 0.f; /* (crCause) this thought's u, read before sCf is written below */ if (k->s.crCm == 3 && uj > 0) { const float ar = fabsf(e[B4W_R]), gv = fabsf(live * gam * k->sV[j + 1]); uj *= ar / (ar + gv + 1e-3f); } /* (crCm 3) u scaled by the outcome's share of what was expected from here: |r| / (|r| + |gam V after it|) */ float uv = uj; if (k->s.crCm == 4 && uj > 0) { const float ar = fabsf(e[B4W_R]); if (ar < rRef) uv = uj * ar / rRef; } /* (crCm 4) the value's cut by the outcome's size against the usual */ const float d = (e[B4W_R] - rbar) + live * gam * k->sV[j + 1] - k->sV[j]; adv = k->s.crOwn > 0 || k->s.crUse > 0 ? d + (k->s.crOwn > 0 && e[B4W_HIN + H] != 0 ? 0.f : k->s.crUse > 0 && e[B4W_R] != 0 ? 1.f - k->s.crUse : 1.f) * live * gam * lam * adv : d + (k->s.crCm > 1 ? 1.f - uv : 1.f) * live * gam * lam * adv; /* (crCm 2: the value's return is used up by u too) (crOwn: a thought with its own mark is not charged for what came later) */ k->sdV[j] = -k->s.cVal * adv * inv; lossV += adv * adv; if (k->s.cat > 0) { float dn = -d * scale; k->sPc[(k->s.T + 3) * B4_NO + k->s.T + 2 + j] = dn < 0 ? 0.f : dn > 5.f ? 5.f : dn; }
      if (k->s.crCause > 0 && k->s.crOwn == 0 && k->s.crUse == 0) { /* (crCause gives way to crOwn / crUse: with either on, crCause on by default changes nothing) */ if (k->s.crCm > 0) advP = d + (1.f - uj) * live * gam * lam * advP; /* (crCm: the act's own trace used up by u) */ else { advP = d + live * gam * lam * passP; passP = advP - k->sCf[j] * d; } }
#ifndef __CUDACC__
      if (!rp && b4k_dbg_u) b4k_dbg_u[1 + j] = uj;
      if (ustOn) { const int Ev = k->s.every > 0 ? k->s.every : 1; if (j >= n - 2 * Ev && j < n - Ev) { b4k_ust[(B4K_UST_B - 1) * B4K_UST_K] += 1; if (e[B4W_R] != 0) b4k_ust_add(e[B4W_R], k->sCf[j], live * gam * k->sV[j + 1], rbar); } } /* (b4_dbg_ust) each thought once, at the step after it left the newest `every`: its u (sCf still holds it here) */
#endif
     
      float an = (k->s.crCause > 0 && k->s.crOwn == 0 && k->s.crUse == 0 ? advP : adv) * scale; if (an > 5.f) an = 5.f; if (an < -5.f) an = -5.f; k->sAdv[j] = an;
      k->sOp[j] = 2.f * k->s.ent * ((1.f + k->s.ext * (an < 0 ? -an : 0.f)) + (rp ? 0.f : k->s.disO * k->hdr[B4H_AROUSAL]));
      float ratio = b4_exp(k->s.dclip > 0 && k->sLp[j] > 30.f ? 30.f : k->sLp[j]); if (k->s.cat > 0) ratio *= k->sPc[(k->s.T + 3) * B4_NO + j]; rsum += ratio; const int stop = (an > 0 && ratio > 1.f + k->s.clip) || (an < 0 && ratio < 1.f - k->s.clip) || (k->s.dclip > 0 && an < 0 && ratio > k->s.dclip);
      k->sCf[j] = stop ? 0.f : -an * ratio; if (k->s.crOwn > 1 && e[B4W_HIN + H] == 2.f) k->sCf[j] = 0.f; /* (crOwn 2) an act awaiting its own outcome takes no policy step yet */ }
    if (!rp) { k->out[B4O_LOSS_V] = lossV * inv; k->out[B4O_RATIO] = rsum * inv; }
#ifndef __CUDACC__
    if (!rp && b4k_dbg_u) b4k_dbg_u[0] = (float)n; if (!rp && b4k_dbg_adv) { b4k_dbg_adv[0] = (float)n; for (int j = 0; j < n; j++) b4k_dbg_adv[1 + j] = k->sAdv[j]; } // (a probe's read-out, b4_dbg_adv: each window thought's advantage at this learning step; changes nothing)
#endif
    if (rp == 2) { float R = 0; // self-imitation (B4Set sil): the return that really followed each thought inside the stretch, against what it expects there now
      for (int j = n - 1; j >= 0; j--) { const float *e = win + b4k_at(k, pos, j, n) * WS; R = (e[B4W_R] - rbar) + (e[B4W_TERM] != 0 ? 0.f : gam * R); float gp = R - k->sV[j]; if (gp < 0) gp = 0;
        float an = gp * scale; if (an > 5.f) an = 5.f; k->sdV[j] = -k->s.cVal * k->s.silV * gp * inv; k->sAdv[j] = an; k->sOp[j] = 0; k->sCf[j] = -k->s.silW * an; } }
    if (rp == 3) { // imitation (b4k_step's mode 2): the act given is made likelier on the senses given, by the weight given (in the advantage's units; under 0: less likely); nothing else learns from it
      for (int j = 0; j < n; j++) { float w = win[b4k_at(k, pos, j, n) * WS + B4W_R]; w = w > 5.f ? 5.f : w < -1.f ? -1.f : w; k->sdV[j] = 0; k->sAdv[j] = w; k->sOp[j] = 0; k->sCf[j] = -w; } }
    // episodes: a thought about to leave the window whose outcome was far from expected is kept whole (over the oldest kept)
    if (k->s.ep > 0 && n == k->s.T && !rp) for (int j = 0; j < (k->s.every > 0 ? k->s.every : 1) && j < n; j++) { const float an = k->sAdv[j]; if ((an < 0 ? -an : an) < k->s.epSal) continue;
      const float *e = win + b4k_at(k, pos, j, n) * WS; const int at = (int)k->hdr[B4H_EPPOS]; float *q = k->ep + at * B4_EPW;
      for (int s = 0; s < B4_NI; s++) { q[s] = e[B4W_X + s]; }
      for (int o = 0; o < B4_NO; o++) { q[B4_NI + o] = e[B4W_A + o]; }
      q[B4_NI + B4_NO] = an; q[B4_NI + B4_NO + 1] = 1.f;
      k->hdr[B4H_EPPOS] = (float)((at + 1) % k->s.ep); k->hdr[B4H_EPN] += 1.f; }
    int nS = 0; for (int s = 0; s < B4_NI; s++) if (k->sdv[s] > 1e-8f) k->pl[nS++] = (float)s; k->pl[B4_NI] = (float)nS;
  }
  B4_SYNC;
  const int nS = (int)k->pl[B4_NI];
  B4_PAR(e, n * B4_NO) { const int j = e / B4_NO, o = e - j * B4_NO; const float *w = win + b4k_at(k, pos, j, n) * WS; const float mu = k->smu[e]; float s2 = w[B4W_SIG] * w[B4W_SIG]; if (s2 < 1e-4f) s2 = 1e-4f;
    if (b4k_cat(k, o)) { const float sc = (w[B4W_M + o] - k->sPc[e]) / b4k_tau(k, w[B4W_SIG], b4k_cat_n(k, o)); // a choice's option: the slope of the logarithm of the chance of what it chose
      k->sdmu[e] = !rp ? (k->sCf[j] * sc + k->s.cMu * mu + 2.f * k->s.ent * (k->s.catO * ((1.f + k->s.ext * (k->sAdv[j] < 0 ? -k->sAdv[j] : 0.f)) + k->s.disO * k->hdr[B4H_AROUSAL]) + (w[B4W_M + o] > 0.5f ? k->s.catX * k->s.ext * k->sPc[(k->s.T + 3) * B4_NO + k->s.T + 2 + j] : 0.f)) * b4k_cat_open(k, o, k->sPc[e])) * inv : rp == 2 || (rp == 3 && w[B4W_MU + o] != 0) ? k->sCf[j] * sc * inv : 0.f; }
    else
    k->sdmu[e] = k->on[o] != 0 && !rp ? (k->sCf[j] * (w[B4W_M + o] - mu) / s2 + k->s.cMu * mu + k->sOp[j] * b4_tanh(mu)) * inv : k->on[o] != 0 && (rp == 2 || (rp == 3 && w[B4W_MU + o] != 0)) ? k->sCf[j] * (w[B4W_M + o] - mu) / s2 * inv : 0.f; }
  // what it predicted at each thought, from the state after it and the act: the imagination layer's units, then what the act brought
  // (felt at the next thought) and how each sense changed by the next thought; each error, in units of the sense's usual change
  B4_PAR(e, n * Z) { const int j = e / Z, i = e - j * Z; const float *w = th + k->oWz + i * HA, *a = AC + j * B4_NO; float acc = th[k->oBz + i] + b4_dot(w, SH + (j + 1) * H, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) acc += w[H + o] * a[o]; k->zzA[e] = b4_tanh(acc); }
  B4_SYNC;
  B4_PAR(j, n) { const float *wr = th + k->oWr, *a = AC + j * B4_NO; float p = th[k->oBr] + b4_dot(wr, SH + (j + 1) * H, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) p += wr[H + o] * a[o]; p += b4_dot(th + k->oWrz, k->zzA + j * Z, Z);
    const float er = p - (k->s.qT ? k->sAdv[j] : win[b4k_at(k, pos, j, n) * WS + B4W_R]); k->geR[j] = rp >= 2 ? 0.f : k->s.cRew * er * inv; if (j == n - 1 && !rp) { k->out[B4O_RERR] = er;
      if (k->s.qT && k->hdr[B4H_ENDED] == 0) { const float an = k->sAdv[j]; // its trust in the model: has what it predicted of the act just made (never yet learned from) gone with how it turned out?
        k->hdr[B4H_CAD] += 0.02f * (p * an - k->hdr[B4H_CAD]); k->hdr[B4H_CAA] += 0.02f * (p * p - k->hdr[B4H_CAA]); k->hdr[B4H_CDD] += 0.02f * (an * an - k->hdr[B4H_CDD]);
        float tr = k->hdr[B4H_CAD] / sqrtf(k->hdr[B4H_CAA] * k->hdr[B4H_CDD] + 1e-12f); tr = tr < 0 ? 0.f : tr > 1.f ? 1.f : tr; k->hdr[B4H_TRUST] = tr; } } }
  B4_PAR(e, n * nS) { const int j = e / nS, s = (int)k->pl[e - j * nS]; const float *w = th + k->oWp + s * HA, *a = AC + j * B4_NO; float p = th[k->oBp + s] + b4_dot(w, SH + (j + 1) * H, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) p += w[H + o] * a[o]; p += b4_dot(th + k->oWpz + s * Z, k->zzA + j * Z, Z);
    const float df = p - (U[(j + 1) * B4_DI + s] - U[j * B4_DI + s]), err = win[b4k_at(k, pos, j, n) * WS + B4W_PAD] != 0 ? 0.f : df / (k->sdv[s] + 0.01f); k->perrA[j * B4_NI + s] = rp >= 2 ? 0.f : k->s.cPred * err / (float)(nS * n); k->pqA[j * B4_NI + s] = err * df; }
  B4_SYNC;
  B4_PAR(j, n) { float pe = 0; for (int q = 0; q < nS; q++) pe += k->pqA[j * B4_NI + (int)k->pl[q]]; pe = nS ? pe / (float)nS : 0.f; if (j == n - 1 && !rp) { k->out[B4O_PERR] = pe; for (int s = 0; s < B4_NI; s++) k->perr[s] = k->pqA[j * B4_NI + s]; /* each sense's own share of that error (b4_surprise_each): working memory, read by nothing in the core */ } if (pe > 10.f) pe = 10.f; // its doubt: it learns to predict its own error predicting the senses (from the imagination layer as it stands: this teaches only the doubt's own weights)
    k->gU[j] = rp >= 2 ? 0.f : k->s.cUnc * ((th[k->oBu] + b4_dot(th + k->oWu, k->zzA + j * Z, Z)) - pe) * inv; }
  // back: first what reaches each thought's imagination units and its state from that thought's own heads (for every thought at once),
  // then through the core, from the last thought to the first
  b4k_mm(k->dzaA, Z, n, Z, k->perrA, 1, B4_NI, th + k->oWpz, Z, B4_NI, 0, (const float *)0);
  B4_PAR(e, n * H) { const int j = e / H, i = e - j * H; k->d0[e] = th[k->oWv + i] * k->sdV[j] + th[k->oWr + i] * k->geR[j]; }
  B4_SYNC;
  B4_PAR(e, n * Z) { const int j = e / Z, i = e - j * Z; const float zz = k->zzA[e]; k->dzaA[e] = (k->dzaA[e] + th[k->oWrz + i] * k->geR[j]) * (1.f - zz * zz); }
  if (E > 1) { B4_SYNC; B4_PAR(e, n * EN) { const int j = e / EN, r = e - j * EN, c = r / B4_NO; const float d = c == (int)k->wEx[j] ? k->sdmu[j * B4_NO + (r - c * B4_NO)] : 0.f; k->sdmuE[e] = d; if (k->s.fg > 0) k->sdmuF[e] = k->wEx[j] == (float)c ? d : 0.f; } B4_SYNC; }
  else if (k->s.fg > 0) { B4_SYNC; B4_PAR(e, n * B4_NO) { k->sdmuE[e] = k->wEx[e / B4_NO] != 0 ? k->sdmu[e] : 0.f; } B4_SYNC; } // gated fast links learn from the thoughts they acted in // each thought's policy gradient, at the expert that made it
  b4k_mm(k->d0, H, n, H, SE, 1, EN, th + k->oWmu, H, EN, 2, (const float *)0);
  B4_SYNC;
  b4k_mm(k->d0, H, n, H, k->perrA, 1, B4_NI, th + k->oWp, HA, B4_NI, 2, (const float *)0);
  B4_SYNC;
  b4k_mm(k->d0, H, n, H, k->dzaA, 1, Z, th + k->oWz, HA, Z, 2, (const float *)0);
  B4_PAR(i, H) k->dh[i] = 0;
  B4_SYNC;
  for (int j = n - 1; j >= 0; j--) { const float *hin = SH + j * H; float *dgx = k->dgxA + j * H3, *dgh = k->dghA + j * H3;
    B4_PAR(i, H) { const float d = k->dh[i] + k->d0[j * H + i], r = k->sr[j * H + i], z = k->sz[j * H + i], nn = k->sn[j * H + i], ghn = k->sghn[j * H + i];
      const float dan = d * (1.f - z) * (1.f - nn * nn), daz = d * (hin[i] - nn) * z * (1.f - z), dar = dan * ghn * r * (1.f - r);
      dgx[i] = dar; dgx[H + i] = daz; dgx[2 * H + i] = dan; dgh[i] = dar; dgh[H + i] = daz; dgh[2 * H + i] = dan * r; k->dhn[i] = d * z; }
    B4_SYNC;
    b4k_mm(k->dh, H, 1, H, dgh, 1, 0, th + k->oUh, H, H3, 1, k->dhn);
    B4_SYNC; }
  if (k->eF > 0) b4k_eye_back(k, U + k->s.eyeAt, B4_DI, n);
  // every weight's gradient: what reached its unit times what fed it, summed over the window
  { const float *one = k->one, *HO = SH + H, *N0 = (const float *)0;
    b4k_mm(g + k->oWx, H3, B4_DI, H3, U, B4_DI, 1, k->dgxA, H3, n, 0, N0); b4k_mm(g + k->oB, H3, 1, H3, one, 0, 0, k->dgxA, H3, n, 0, N0);
    b4k_mm(g + k->oUh, H, H3, H, k->dghA, H3, 1, SH, H, n, 0, N0); b4k_mm(g + k->oBnh, H, 1, H, one, 0, 0, k->dghA + 2 * H, H3, n, 0, N0);
    b4k_mm(g + k->oWmu, H, EN, H, SE, EN, 1, HO, H, n, 0, N0); for (int c = 0; c < E; c++) { b4k_mm(g + k->oSmu + c * B4_NI * B4_NO, B4_NO, B4_NI, B4_NO, U, B4_DI, 1, SE + c * B4_NO, EN, n, 0, N0); b4k_mm(g + k->oFmu + c * B4_NI * B4_NO, B4_NO, B4_NI, B4_NO, U, B4_DI, 1, k->s.fg <= 0 ? SE + c * B4_NO : E <= 1 ? k->sdmuE : k->sdmuF + c * B4_NO, EN, n, 0, N0); } b4k_mm(g + k->oBmu, EN, 1, EN, one, 0, 0, SE, EN, n, 0, N0);
    b4k_mm(g + k->oWv, H, 1, H, k->sdV, 1, 0, HO, H, n, 0, N0); b4k_mm(g + k->oSv, 1, B4_NI, 1, U, B4_DI, 1, k->sdV, 1, n, 0, N0); b4k_mm(g + k->oBv, 1, 1, 1, one, 0, 0, k->sdV, 1, n, 0, N0);
    b4k_mm(g + k->oWp, HA, B4_NI, H, k->perrA, B4_NI, 1, HO, H, n, 0, N0); b4k_mm(g + k->oWp + H, HA, B4_NI, B4_NO, k->perrA, B4_NI, 1, AC, B4_NO, n, 0, N0); b4k_mm(g + k->oBp, B4_NI, 1, B4_NI, one, 0, 0, k->perrA, B4_NI, n, 0, N0); b4k_mm(g + k->oWpz, Z, B4_NI, Z, k->perrA, B4_NI, 1, k->zzA, Z, n, 0, N0);
    b4k_mm(g + k->oWr, H, 1, H, k->geR, 1, 0, HO, H, n, 0, N0); b4k_mm(g + k->oWr + H, B4_NO, 1, B4_NO, k->geR, 1, 0, AC, B4_NO, n, 0, N0); b4k_mm(g + k->oBr, 1, 1, 1, one, 0, 0, k->geR, 1, n, 0, N0); b4k_mm(g + k->oWrz, Z, 1, Z, k->geR, 1, 0, k->zzA, Z, n, 0, N0);
    b4k_mm(g + k->oWz, HA, Z, H, k->dzaA, Z, 1, HO, H, n, 0, N0); b4k_mm(g + k->oWz + H, HA, Z, B4_NO, k->dzaA, Z, 1, AC, B4_NO, n, 0, N0); b4k_mm(g + k->oBz, Z, 1, Z, one, 0, 0, k->dzaA, Z, n, 0, N0);
    b4k_mm(g + k->oWu, Z, 1, Z, k->gU, 1, 0, k->zzA, Z, n, 0, N0); b4k_mm(g + k->oBu, 1, 1, 1, one, 0, 0, k->gU, 1, n, 0, N0); }
  B4_SYNC;
  if (E > 1) { B4_PAR(i, P) if (k->mk[i] < 0) g[i] = 0; /* between two experts' parts there is no link */ B4_SYNC; }
  // the step: the gradient's norm held to gclip, then Adam. The norm is summed in lanes in the order of the same mind WITHOUT its optional
  // parts (the base mind's weights, then its fast set), and the optional parts' blocks after them, in their fixed layout order (B4K_GNI).
  // Before this (brain_v4_math.md s.15.8, ported brain-wide 2026-11-21) a part's block shifted the fast set's places and so its lanes: the
  // norm changed in its last bit and, a life being chaotic, every life was redrawn, so a part present but silent was not the mind alone.
  // Now a part whose gradients are all 0 leaves the sum the base mind's to the bit; a mind without optional parts sums as it always did.
  if (B4_NL(k) > 0) { int sa[B4_SLOTSEG], sb[B4_SLOTSEG]; const int ns = b4k_slot_segs(k, sa, sb); // (width0) a mind with slots: the order of the mind without them, its slots' weights last
    for (int l = B4_TID; l < B4_LANES; l += B4_NT) k->lanes[l] = b4k_gn_lane(k, g, P, l, sa, sb, ns); } else {
#ifdef __CUDACC__
  for (int l = B4_TID; l < B4_LANES; l += B4_NT) { float s = 0; for (int ic = l; ic < P; ic += B4_LANES) { const int i = B4K_GNI(k, ic, P); s += g[i] * g[i]; } k->lanes[l] = s; }
#else
  { for (int l = 0; l < B4_LANES; l++) k->lanes[l] = 0; for (int ic = 0, l = 0; ic < P; ic++, l = l + 1 == B4_LANES ? 0 : l + 1) { const int i = B4K_GNI(k, ic, P); k->lanes[l] += g[i] * g[i]; } }
#endif
  }
  B4_SYNC;
  B4_SEQ { float s = 0; for (int l = 0; l < B4_LANES; l++) s += k->lanes[l]; const float nrm = sqrtf(s); if (!rp) k->out[B4O_GNORM] = nrm; k->lanes[0] = nrm > k->s.gclip ? k->s.gclip / nrm : 1.f;
    float b1 = k->hdr[B4H_B1T] * 0.9f, b2 = k->hdr[B4H_B2T] * 0.999f; if (b1 < 1e-30f) b1 = 0; if (b2 < 1e-30f) b2 = 0; k->hdr[B4H_B1T] = b1; k->hdr[B4H_B2T] = b2; k->hdr[B4H_STEPS] += 1.f; }
  B4_SYNC;
  { const float sc = k->lanes[0], c1 = 1.f / (1.f - k->hdr[B4H_B1T]), c2 = 1.f / (1.f - k->hdr[B4H_B2T]), lr = k->s.lr, lrF = k->s.lr * k->s.fast, lrM = k->s.lr * k->s.fastM;
    const int fgG = k->s.fg > 0; // the core's own turn: its fast links are kept as they are (each expert's by its own gate)
    B4_PAR(i, P) { if (fgG && i >= k->oFmu && !b4k_fg_on(k, (i - k->oFmu) / (B4_NI * B4_NO))) continue; if (g[i] == 0 && k->am[i] == 0) continue; /* a weight nothing has reached: the step would leave it as it is */ const float gi = g[i] * sc, m = 0.9f * k->am[i] + 0.1f * gi, v = 0.999f * k->av[i] + 0.001f * gi * gi; k->am[i] = m; k->av[i] = v; const int thw = k->s.frz != 0 && i < k->oFmu && i < k->oUh && (k->s.thaw & 8) != 0 && k->mk[i] == 2.f; /* (thaw bits 1, 2 and 4 were removed on 2026-11-25: only 8, the links into the core nothing has reached, stays) */ if (k->s.frz != 0 && i < k->oFmu && !thw) continue; if (k->mk[i] <= 0 && (k->s.prune > 0 || k->s.ngen > 0 || k->s.H0 > 0 || k->mk[i] < 0)) continue; /* a missing link: its moments follow the gradient where it would be (that is how it grows), and there is no weight to move */ const float st = (m * c1) / (sqrtf(v * c2) + 1e-8f);
      if (i >= k->oSmu && i < k->oBmu) { const float d = lrF * k->s.slowK * st / (1.f + k->s.cons * k->omg[i - k->oSmu]); k->th[i] -= d; k->omg[i - k->oSmu] += d < 0 ? -d : d; } // a slow direct link: stiffer the more it has taken on
      else if (i >= k->oFmu) k->th[i] -= lrF * k->s.fastF * st;
      else k->th[i] -= ((i >= k->oBmu && i < k->oWv) || (i >= k->oSv && i < k->oWp) ? lrF : i >= k->oE1 ? (i < k->oWe ? lr * k->s.eyeK : lr) : i >= k->oWp ? lrM : lr) * (thw ? k->s.thawK : 1.f) * st; }
    B4_SYNC;
    if (k->s.fastF > 0) { B4_PAR(i, E * B4_NI * B4_NO) { float f = k->th[k->oFmu + i]; if (f == 0) continue; if (fgG && !b4k_fg_on(k, i / (B4_NI * B4_NO))) continue; const float t = k->s.frz != 0 ? 0.f : k->s.kap * f / (1.f + k->s.cons * k->omg[i]); k->th[k->oSmu + i] += t; k->omg[i] += t < 0 ? -t : t; f -= t; k->th[k->oFmu + i] = f - k->s.fdec * f; } // the fast set settles into the slow (what the two say together stays the same) and fades
      B4_SYNC; } }
  if (!rp) B4_PAR(i, H) k->h[i] = SH[n * H + i]; // the state it is in now, made afresh by the weights it had
  if ((k->s.prune > 0 || k->s.ngen > 0) && !rp) { // how active each unit that feeds links has been (over minutes), and now and then the links looked over
    const float *xl = U + (n - 1) * B4_DI; float *pa = k->pact;
    B4_PAR(q, B4_NI) pa[q] += 0.002f * (xl[q] * xl[q] - pa[q]);
    B4_PAR(i, H) { const float v = SH[n * H + i]; pa[B4_NI + i] += 0.002f * (v * v - pa[B4_NI + i]); }
    B4_PAR(o, B4_NO) { const float v = AC[(n - 1) * B4_NO + o]; pa[B4_NI + H + o] += 0.002f * (v * v - pa[B4_NI + H + o]); }
    B4_PAR(i, Z) { const float v = k->zzA[(n - 1) * Z + i]; pa[B4_NI + H + B4_NO + i] += 0.002f * (v * v - pa[B4_NI + H + B4_NO + i]); }
    B4_SYNC;
    if (k->s.ngen > 0) { // growing its core (B4Set ngen)
      // Each living unit's links out that are there (to the other units' gates, the acts, the predictions, the imagination layer): a unit
      // whose every such link pruning has taken does nothing for the body any more.
      if ((int)k->hdr[B4H_STEPS] % k->s.ngen == 0) B4_PAR(u, H) { float c = 0; if (k->ua[u] != 0) { for (int i = 0; i < H3; i++) if (i % H != u && k->mk[k->oUh + i * H + u] > 0) c += 1.f; for (int o = 0; o < EN; o++) if (k->mk[k->oWmu + o * H + u] > 0) c += 1.f;
          for (int q = 0; q < B4_NI; q++) if (k->mk[k->oWp + q * HA + u] > 0) c += 1.f; for (int i = 0; i < Z; i++) if (k->mk[k->oWz + i * HA + u] > 0) c += 1.f; } k->uo[u] = c; }
      B4_SYNC;
      B4_SEQ { const float pe = k->out[B4O_PERR]; k->hdr[B4H_PEF] += 0.02f * (pe - k->hdr[B4H_PEF]); k->hdr[B4H_PES] += 0.002f * (pe - k->hdr[B4H_PES]); k->ng[0] = -1.f; k->ng[1] = -1.f;
        // A core's units are in B4_PARTS equal parts (one, unless experts split it: each expert's part is its own width). A unit is born
        // only in the part in charge (B4_PART_NOW), and only when B4_PART_MAY says so; a unit that has gone silent, or whose links out
        // are all pruned, returns to unborn in any part, down to B4_PART_FLOOR living units a part.
        if ((int)k->hdr[B4H_STEPS] % k->s.ngen == 0) { const int np = B4_PARTS(k), Hp = H / (np > 0 ? np : 1), cur = B4_PART_NOW(k); int birth = -1, death = -1;
          for (int p = 0; p < np; p++) { int nA = 0, unborn = -1, gone = -1; float least = 1e30f;
            for (int u = p * Hp; u < (p + 1) * Hp; u++) { if (k->ua[u] != 0) { nA++; const float a = pa[B4_NI + u]; if (a < least) least = a; if (gone < 0 && (a < 1e-5f || k->uo[u] == 0)) gone = u; } else if (unborn < 0) unborn = u; }
            if (gone >= 0 && nA > B4_PART_FLOOR && death < 0) death = gone;
            if (p == cur && nA > 0 && unborn >= 0 && least >= 1e-3f && B4_PART_MAY(k) && k->hdr[B4H_PEF] > k->s.ngErr && k->hdr[B4H_PEF] >= 0.95f * k->hdr[B4H_PES]) birth = unborn; }
          if (death >= 0) k->ng[1] = (float)death; else if (birth >= 0) { k->ng[0] = (float)birth; k->hdr[B4H_PES] = 1.25f * k->hdr[B4H_PEF]; } } }
      B4_SYNC;
      if (k->ng[0] >= 0) b4k_unit(k, (int)k->ng[0], 1, (uint32_t)k->in[B4I_SEED] + 2654435761U * (uint32_t)k->hdr[B4H_STEPS]);
      if (k->ng[1] >= 0) b4k_unit(k, (int)k->ng[1], 0, 0U); }
    if (k->s.prune > 0 && (int)k->hdr[B4H_STEPS] % k->s.prune == 0) {
      B4_PAR(q, B4_DI) k->wPre[q] = q < B4_NI ? pa[q] : pa[H + q];
      B4_SEQ { k->hdr[B4H_LINKS] = 0; k->hdr[B4H_LINKS_OF] = 0; }
      B4_SYNC;
      b4k_prune(k, k->oWx, B4_DI, H3, k->wPre, (const float *)0); b4k_prune(k, k->oUh, H3, H, (const float *)0, pa + B4_NI); b4k_prune(k, k->oWmu, EN, H, (const float *)0, pa + B4_NI);
      b4k_prune(k, k->oWp, B4_NI, HA, (const float *)0, pa + B4_NI); b4k_prune(k, k->oWz, Z, HA, (const float *)0, pa + B4_NI); b4k_prune(k, k->oWpz, B4_NI, Z, (const float *)0, pa + B4_NI + HA); } }
  B4_SYNC;
}

// Recognition (B4Set rec). Pattern q's error predicting what the last thought's act brought (r; returned) and how the senses changed
// (x to xn; into *es), each in its usual spread; with eta > 0 its predictor also takes a step toward what happened (a normalised
// step: eta 1 would predict this thought exactly). One thread's work.
#define B4_RECJ(k, q) (((k)->s.recCons > 0 ? (k)->recV : (k)->recW) + (q) * B4_REC_W) // the copy of pattern q that judgements read
B4_FN float b4k_rec_err(const B4K *k, float *w, const float *x, const float *a, const float *xn, float r, float eta, float *es) {
  const int NI = B4_NI, NO = B4_NO, NL = B4_REC_NL, NF = B4_REC_NF;
  float p = w[0], n2 = 1.f;
  for (int i = 0; i < NI; i++) if (x[i] != 0) { p += w[1 + i] * x[i]; n2 += x[i] * x[i]; }
  for (int o = 0; o < NO; o++) if (k->on[o] != 0) { p += w[1 + NI + o] * a[o]; n2 += a[o] * a[o]; }
  const float n2L = n2;
  for (int i = 0; i < NI; i++) if (x[i] != 0) for (int o = 0; o < NO; o++) if (k->on[o] != 0) { const float f = x[i] * a[o]; p += w[1 + NI + NO + i * NO + o] * f; n2 += f * f; }
  const float d = r - p, e = d * d / (k->hdr[B4H_RVAR] + 1e-4f);
  if (eta > 0) { const float g = eta * d / n2; w[0] += g;
    for (int i = 0; i < NI; i++) if (x[i] != 0) w[1 + i] += g * x[i];
    for (int o = 0; o < NO; o++) if (k->on[o] != 0) w[1 + NI + o] += g * a[o];
    for (int i = 0; i < NI; i++) if (x[i] != 0) for (int o = 0; o < NO; o++) if (k->on[o] != 0) w[1 + NI + NO + i * NO + o] += g * x[i] * a[o]; }
  float sum = 0;
  if (k->s.recS != 0) for (int s = 0; s < NI; s++) if (k->sdv[s] > 1e-8f) { float *ws = w + NF + s * NL; float ps = ws[0];
    for (int i = 0; i < NI; i++) if (x[i] != 0) ps += ws[1 + i] * x[i];
    for (int o = 0; o < NO; o++) if (k->on[o] != 0) ps += ws[1 + NI + o] * a[o];
    const float ds = (xn[s] - x[s]) - ps; sum += ds * ds / (k->sdv[s] + 0.01f);
    if (eta > 0) { const float g = eta * ds / n2L; ws[0] += g; for (int i = 0; i < NI; i++) if (x[i] != 0) ws[1 + i] += g * x[i]; for (int o = 0; o < NO; o++) if (k->on[o] != 0) ws[1 + NI + o] += g * a[o]; } }
  *es = k->s.recS * sum; return e;
}
// How far the senses are from where pattern q usually has them (q = E: over its whole life), in that pattern's own spreads (a mean
// over the senses); with eta > 0 the pattern's picture of its situation moves toward the senses.
B4_FN float b4k_rec_sig(const B4K *k, int q, const float *x, float eta) {
  const int NI = B4_NI; float *m = k->recM + q * 2 * NI, *v = m + NI, e = 0;
  for (int s = 0; s < NI; s++) { const float d = x[s] - m[s]; e += d * d / (v[s] + 0.02f); if (eta > 0) { m[s] += eta * d; v[s] += eta * (d * d - v[s]); } }
  return e / (float)NI;
}
// Every pattern's error on what just happened, the evidence for each against the one in charge (and for the pattern of nothing
// known), and the step of the predictor of the one in charge. One thread's work, once a thought, before b4k_experts decides.
// A pattern knows what follows its own expert's acts: what it says of the outcome of an act its expert would not have made is a
// guess. So its evidence on the outcome counts by how like its own expert's act the act made was (what that expert would have done
// is worked out from the core's state, which every expert's part keeps up, and the senses); on the senses' changes it counts whole.
B4_FN void b4k_recog(const B4K *k, const float *x, const float *a, const float *xn) {
  const int E = k->E, H = k->s.H, NI = B4_NI, NO = B4_NO, cur = (int)k->hdr[B4H_EXCUR]; float *S = k->exS, *R = k->recS, *hd = k->hdr; const float r = k->in[B4I_R], clip = 0.75f * k->s.recZ, slack = 0.f; /* (recClip 0.75 and recK 0, fixed on 2026-11-25) */ const float *th = k->th;
  hd[B4H_SGFELT] = 0;
  if (hd[B4H_EXN] == 0) return; // (b4k_experts makes the experts it is born with at its first outcome; from the next on there are patterns)
  const float enr = (r - hd[B4H_RSLOW]) * (r - hd[B4H_RSLOW]) / (hd[B4H_RVAR] + 1e-4f); float ens = 0; // the pattern of nothing known: what it usually feels, and senses that stay as they are
  if (k->s.recS != 0) { for (int s = 0; s < NI; s++) if (k->sdv[s] > 1e-8f) { const float ds = xn[s] - x[s]; ens += ds * ds / (k->sdv[s] + 0.01f); } ens *= k->s.recS; }
  float ecs = 0; const float ecr = b4k_rec_err(k, B4_RECJ(k, cur), x, a, xn, r, 0.f, &ecs);
  const int mature = S[cur * B4_EXS + 1] > 2.f * (float)(k->s.exHold > 1 ? k->s.exHold : 1); float top = 0;
  R[cur * B4_RCS + 2] = ecr + ecs; R[cur * B4_RCS + 1] += 0.05f * (ecr + ecs - R[cur * B4_RCS + 1]); R[cur * B4_RCS + 3] += 0.01f * (r - R[cur * B4_RCS + 3]); R[cur * B4_RCS] = 0;
  for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && B4_INSIT(k, q)) { float eqs = 0; const float eqr = b4k_rec_err(k, B4_RECJ(k, q), x, a, xn, r, 0.f, &eqs);
    float dd = 0, na = 0, dc = 0; // how like this expert's own act the act made was (and the act meant)
    for (int o = 0; o < NO; o++) if (k->on[o] != 0) { float mu = th[k->oBmu + q * NO + o] + b4_dot(th + k->oWmu + (q * NO + o) * H, k->h, H);
      for (int i = 0; i < NI; i++) if (x[i] != 0) mu += x[i] * (th[k->oSmu + q * NI * NO + i * NO + o] + th[k->oFmu + q * NI * NO + i * NO + o]);
      const float tm = b4_tanh(mu), u = a[o] - tm; dd += u * u; na += 1.f;
      if (k->s.recMerge) { float mc = th[k->oBmu + cur * NO + o] + b4_dot(th + k->oWmu + (cur * NO + o) * H, k->h, H); // what the one in charge meant to do (the act made is that and its exploration's noise)
        for (int i = 0; i < NI; i++) if (x[i] != 0) mc += x[i] * (th[k->oSmu + cur * NI * NO + i * NO + o] + th[k->oFmu + cur * NI * NO + i * NO + o]);
        const float uc = b4_tanh(mc) - tm; dc += uc * uc; } }
    const float wq = b4_exp(-2.f * dd / (na > 0 ? na : 1.f));
    R[q * B4_RCS + 2] = eqr + eqs; R[q * B4_RCS + 1] += 0.05f * (eqr + eqs - R[q * B4_RCS + 1]);
    float inc = 0.5f * (wq * (ecr - eqr) + (ecs - eqs)); inc = inc > clip ? clip : inc < -clip ? -clip : inc;
    float D = 0.99f * R[q * B4_RCS] + inc - slack; if (D < 0 || !mature) D = 0; R[q * B4_RCS] = D; if (D > top) top = D;
    float incA = 0.5f * wq * b4_exp(-2.f * dc / (na > 0 ? na : 1.f)) * (ecr - eqr); incA = incA > clip ? clip : incA < -clip ? -clip : incA;
    float A = 0.99f * R[q * B4_RCS + 4] + incA - slack; if (A < 0 || D <= 0) A = 0; R[q * B4_RCS + 4] = A;
    { float incS = 0.5f * (ens - eqs); incS = incS > clip ? clip : incS < -clip ? -clip : incS; float Sq = 0.99f * R[q * B4_RCS + 5] + incS - slack; if (Sq < 0) Sq = 0; R[q * B4_RCS + 5] = Sq; } } // (a pattern still young is left to learn: nothing takes over from it, and nothing is tried or registered over it, for what it does not know yet)
  // Against the pattern of nothing known, the outcome and the senses are weighed apart: a change in what acts bring leaves how the
  // senses move as it was (and the other way round), and the part that still fits must not hide the part that no longer does.
  { float inc = 0.5f * (ecr - enr); inc = inc > clip ? clip : inc < -clip ? -clip : inc; float D = 0.99f * hd[B4H_RECDN] + inc - slack; if (D < 0 || !mature) D = 0; hd[B4H_RECDN] = D; if (D > top) top = D; }
  { float inc = 0.5f * (ecs - ens); inc = inc > clip ? clip : inc < -clip ? -clip : inc; float D = 0.99f * hd[B4H_RECDS] + inc - slack; if (D < 0 || !mature) D = 0; hd[B4H_RECDS] = D; if (D > top) top = D; }
  hd[B4H_RECRUN] = top > 0 ? hd[B4H_RECRUN] + 1.f : 0.f; // for how many thoughts the evidence against the one in charge has been building
  // The one in charge learns what happened, less the more the evidence says this is another pattern's situation (so that a settled
  // pattern is not rewritten by the first thoughts of a change, before the change is recognised).
  const float n = S[cur * B4_EXS + 1]; float eta = 0.5f / (1.f + n * 0.0625f), dump = 0; if (eta < k->s.recLr) eta = k->s.recLr;
  const float cons = k->s.recCons;
  b4k_rec_err(k, k->recW + cur * B4_REC_W, x, a, xn, r, cons > 0 ? eta : eta * b4_exp(-top), &dump);
  if (cons > 0) { const float *W = k->recW + cur * B4_REC_W; float *V = k->recV + cur * B4_REC_W; // the slow copy: the fast one while young; then it follows slowly, and not while there is evidence against it
    if (!mature) for (int i = 0; i < B4_REC_W; i++) V[i] = W[i]; else { const float c = cons * b4_exp(-top); for (int i = 0; i < B4_REC_W; i++) V[i] += c * (W[i] - V[i]); } }
}
// Whether no stored pattern but the one in charge has a picture of the senses that has fitted them lately better than knowing nothing (by more than lim).
B4_FN int b4k_rec_nolook(const B4K *k, int cur, float lim) { for (int q = 0; q < k->E; q++) if (q != cur && k->exS[q * B4_EXS] != 0 && k->recS[q * B4_RCS + 5] > lim) return 0; return 1; }
// Situations (B4Set sit): the look now, how far it is from each stored situation's picture, and whether the situation has changed.
// One thread's work, once a thought, between b4k_recog and b4k_experts (which carries out what is wanted here).
B4_FN void b4k_sit(const B4K *k, const float *xn) {
  const int K = k->s.sit, NI = B4_NI, E = k->E, cur = (int)k->hdr[B4H_EXCUR]; float *G = k->sitS + K * B4_SITS, *f = k->sitF; const float Z = k->s.sitZ;
  for (int s = 0; s < NI; s++) f[s] += 0.05f * ((xn[s] > 0.02f || xn[s] < -0.02f ? 1.f : 0.f) - f[s]);
  if (G[4] == 0) { G[4] = 1.f; G[0] = 0; k->sitS[0] = 1.f; for (int q = 0; q < E; q++) k->exSit[q] = 0; for (int s = 0; s < NI; s++) { k->sitM[s] = f[s]; k->sitM[NI + s] = 0; } } // its first thought: one situation, every expert it is born with in it
  const int cs = (int)G[0]; float *C = k->sitS + cs * B4_SITS, *mc = k->sitM + cs * 2 * NI; float dc = 0, bd = 1e30f; int bq = -1;
  for (int q = 0; q < K; q++) if (k->sitS[q * B4_SITS] != 0) { const float *m = k->sitM + q * 2 * NI; float d = 0; for (int s = 0; s < NI; s++) { const float u = f[s] - m[s]; d += u * u / (m[NI + s] + 0.01f); }
    if (q == cs) dc = d; else if (d < bd) { bd = d; bq = q; } }
  G[3] += 0.1f * (dc - G[3]); C[1] += 1.f; C[2] = (float)(cur + 1);
  const int young = C[1] < 300.f; int to = -1, fresh = 0;
  if (G[3] > Z) { G[1] += 1.f;
    if (bq >= 0 && bd < 0.5f * Z) to = bq; // a situation it knows: back to it
    else if (!young && G[1] >= 64.f) { fresh = 1; for (int q = 0; q < K; q++) if (k->sitS[q * B4_SITS] == 0) { to = q; break; } // it looks like nothing known, and has for a while: a new situation
      if (to < 0) { float least = 1e30f; for (int q = 0; q < K; q++) if (q != cs && k->sitS[q * B4_SITS + 1] < least) { least = k->sitS[q * B4_SITS + 1]; to = q; } // no room: the situation it has been in least makes way (its experts belong to none)
        if (to >= 0) { for (int q = 0; q < E; q++) if ((int)k->exSit[q] == to) k->exSit[q] = -1.f; G[4] -= 1.f; } } } }
  else G[1] = 0;
  if (G[3] <= Z || young) { const float n = C[1]; float eta = 1.f / n; if (eta < 0.002f) eta = 0.002f; for (int s = 0; s < NI; s++) { const float u = f[s] - mc[s]; mc[s] += eta * u; mc[NI + s] += eta * (u * u - mc[NI + s]); } } // where it fits (or is still new), its picture follows the look
  if (to < 0) return;
  float *T = k->sitS + to * B4_SITS; int want = -1;
  if (fresh) { for (int i = 0; i < B4_SITS; i++) T[i] = 0; T[0] = 1.f; for (int s = 0; s < NI; s++) { k->sitM[to * 2 * NI + s] = f[s]; k->sitM[to * 2 * NI + NI + s] = 0; } G[4] += 1.f; G[6] += 1.f; }
  else { const int e = (int)T[2] - 1; float most = -1.f; if (e >= 0 && e < E && k->exS[e * B4_EXS] != 0 && (int)k->exSit[e] == to) want = e; // the expert last in charge there, if it still has it; else the most practised of its experts
    else for (int q = 0; q < E; q++) if (k->exS[q * B4_EXS] != 0 && (int)k->exSit[q] == to && k->exS[q * B4_EXS + 1] > most) { most = k->exS[q * B4_EXS + 1]; want = q; } }
  k->hdr[B4H_RECRUN] = G[1]; G[0] = (float)to; G[1] = 0; G[2] = want >= 0 ? (float)(want + 1) : -1.f; G[3] = 0; G[5] += 1.f; // (the thoughts made since the look changed were made in the new situation: they are its expert's to learn from)
}
// Who is in charge (B4Set ex). One thread's work: called inside a B4_SEQ block, once a thought, after what the last act brought is in.
B4_FN void b4k_experts(const B4K *k) {
  const int E = k->E, H = k->s.H; float *S = k->exS, *hd = k->hdr; const float r = k->in[B4I_R];
  if (hd[B4H_EXN] == 0) { for (int q = 0; q < E; q++) S[q * B4_EXS] = k->s.exGrow && q > 0 ? 0.f : 1.f; hd[B4H_EXN] = k->s.exGrow ? 1.f : (float)E; hd[B4H_RMID] = hd[B4H_RSLOW]; } // its first thought: the experts it is born with
  int cur = (int)hd[B4H_EXCUR], md = (int)hd[B4H_EXMODE]; const int hold = k->s.exHold > 1 ? k->s.exHold : 1;
  hd[B4H_RMID] += 0.02f * (r - hd[B4H_RMID]); hd[B4H_EXAGE] += 1.f; hd[B4H_EXSUM] += r; S[cur * B4_EXS + 1] += 1.f;
  for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0) { if (q == cur) S[q * B4_EXS + 2] = 0; else { S[q * B4_EXS + 2] += 1.f; } } // lost by disuse
  const float age = hd[B4H_EXAGE], sd = sqrtf(hd[B4H_RVAR] + 1e-8f), z = (hd[B4H_RSLOW] - hd[B4H_RMID]) / (sd * 0.1005f + 1e-6f); // 0.1005: the spread of a running mean at rate 0.02, of draws with spread 1
  int pick = 0, nxt = -1, par = -1, freeS = -1, sitNew = 0; // pick: this expert's turn is over, another is to be chosen; par: a new expert is to be added, starting from this one
  for (int q = E - 1; q >= 0; q--) if (S[q * B4_EXS] == 0) freeS = q;
  const int room = freeS >= 0 && k->s.exGrow && z > k->s.exZnew; // the fall is deep, and there is room for another
  const int rec = k->s.rec > 0;
  if (rec) { const float *R = k->recS, dn = hd[B4H_RECDN] > hd[B4H_RECDS] ? hd[B4H_RECDN] : hd[B4H_RECDS]; int bq = -1, junk = 0;
    hd[B4H_RECHOT] *= 1.f - 0.25f / (float)hold; // recent changes of the one in charge: each raises what the next needs (hysteresis), and none follows another inside the hold-down
    const float hys = 1.f + k->s.recHys * hd[B4H_RECHOT], zc = k->s.recZ * hys, zn = k->s.recNew * hys; const int held = age < 0.f; /* (recHold, a hold-down after a change, was 0: removed on 2026-11-25) */ float bd = zc;
    // Recognition decides (b4k_recog summed the evidence). A pattern found not to fit is marked for two turns' length (its fourth
    // number counts the thoughts down): it is not tried again while the mark lasts, and when every pattern is marked none fits.
    const int low = z > k->s.exZ && age >= (float)hold; // what it has felt lately is clearly below what it usually feels (as without recognition): the slower sign that the one in charge does not fit, for where its pattern is too vague to be caught out
    for (int q = 0; q < E; q++) if (S[q * B4_EXS + 3] > 0) S[q * B4_EXS + 3] -= 1.f;
    hd[B4H_RECCALM] = dn < 0.5f * k->s.recZ ? hd[B4H_RECCALM] + 1.f : 0.f; // once the one in charge has gone a quarter of a turn with nothing against it, it fits: the trouble is over, and the marks with it (the next trouble is another situation's)
    if (hd[B4H_RECCALM] * 4.f >= (float)hold) { for (int q = 0; q < E; q++) S[q * B4_EXS + 3] = 0;
      const int from = (int)hd[B4H_RECFROM] - 1; if (from >= 0 && from < E && from != cur) { float *T = k->recT + from * E; for (int q = 0; q < E; q++) T[q] *= 0.8f; T[cur] += 1.f; } // the trouble that began under "from" ended with this one in charge: it followed it (older followings fade)
      if (from >= 0 && from < E && from != cur && hd[B4H_RMID] >= hd[B4H_RSLOW]) { float *g = k->recG + from * (B4_NI + 1); const float n = g[B4_NI], rate = n < 9.f ? 1.f / (n + 1.f) : 0.1f; // and things went no worse than usual after: where "from" handed over is where its part ends, its subgoal
        for (int s = 0; s < B4_NI; s++) g[s] += rate * (k->recB[s] - g[s]); g[B4_NI] = n + 1.f; hd[B4H_SGN] += 1.f; }
      hd[B4H_RECFROM] = 0; }
   
    const int sitOn = k->s.sit > 0, want = sitOn ? (int)k->sitS[k->s.sit * B4_SITS + 2] : 0;
    if (!held && want == 0) for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && B4_INSIT(k, q) && R[q * B4_RCS] > bd) { bd = R[q * B4_RCS]; bq = q; }
    int twin = bq >= 0 && k->s.recMerge && R[bq * B4_RCS + 4] >= 0.5f * R[bq * B4_RCS];
    if (want != 0) { k->sitS[k->s.sit * B4_SITS + 2] = 0; // the situation has changed (b4k_sit): its expert takes charge, or a new situation's new expert
      if (want > 0 && want - 1 != cur) nxt = want - 1;
      else if (want < 0) { par = cur; sitNew = 1;
        if (freeS < 0) { float wr = 1e30f; int worst = -1; for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && k->exSit[q] < 0) { worst = q; break; } // no room: an expert whose situation is gone makes way; else the one under which things went worst, of those not the last in charge of their situation; else of any
          if (worst < 0) for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && (int)k->sitS[(int)k->exSit[q] * B4_SITS + 2] - 1 != q && R[q * B4_RCS + 3] < wr) { wr = R[q * B4_RCS + 3]; worst = q; }
          if (worst < 0) for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && R[q * B4_RCS + 3] < wr) { wr = R[q * B4_RCS + 3]; worst = q; }
          freeS = worst; S[worst * B4_EXS] = 0; S[worst * B4_EXS + 1] = 0; hd[B4H_EXN] -= 1.f; hd[B4H_EXLOST] += 1.f; } } }
    else if (twin) { // it fits better, but its expert would have done the same: one skill held twice. The less practised is lost (and the other is in charge)
      const int lose = S[bq * B4_EXS + 1] > S[cur * B4_EXS + 1] ? cur : bq; S[lose * B4_EXS] = 0; S[lose * B4_EXS + 1] = 0; hd[B4H_EXN] -= 1.f; hd[B4H_EXLOST] += 1.f; hd[B4H_RECMERGE] += 1.f;
      if (lose == cur) nxt = bq; else k->recS[bq * B4_RCS] = 0; }
    else if (bq >= 0) { nxt = bq; hd[B4H_RECSW] += 1.f; hd[B4H_RECDIR] += 1.f; } // a stored pattern fits what is happening clearly better than the one in charge: its expert takes over
    else if ((!held && dn > zc) || low) { // the one in charge fits worse than knowing nothing (or things go badly): of the patterns not marked, the likeliest (by the evidence, then by how well things went while it was in charge) is given charge, and its own predictions then judge it
      float be = -1e30f; int worst = -1; float wr = 1e30f; S[cur * B4_EXS + 3] = 2.f * (float)hold; if (!(dn > zc) || held) hd[B4H_RECLOW] += 1.f;
      junk = 0; // (recPrune, losing a practised pattern stuck at chance, was removed on 2026-11-25)
      for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && q != cur && (B4_INSIT(k, q) || k->exSit[q] < 0)) { if (S[q * B4_EXS + 3] <= 0 && B4_INSIT(k, q)) { const float sc = R[q * B4_RCS] * 1e3f + R[q * B4_RCS + 3]; if (sc > be) { be = sc; bq = q; } } if (R[q * B4_RCS + 3] < wr) { wr = R[q * B4_RCS + 3]; worst = q; } }
      if (bq >= 0) { nxt = bq; hd[B4H_RECSW] += 1.f; }
      else if (((!held && dn > zn) || (low && z > k->s.exZnew)) && k->s.exGrow && (freeS >= 0 || worst >= 0)) { float bf = 1e30f; hd[B4H_RECNEW] += 1.f; // none it knows fits: a new pattern, its expert started from the nearest one's
        for (int q = 0; q < E; q++) if (S[q * B4_EXS] != 0 && R[q * B4_RCS + 1] < bf) { bf = R[q * B4_RCS + 1]; par = q; }
        if (freeS < 0) { freeS = worst; if (par == worst) par = cur; S[worst * B4_EXS] = 0; S[worst * B4_EXS + 1] = 0; hd[B4H_EXN] -= 1.f; hd[B4H_EXLOST] += 1.f; } }
      if (junk && (nxt >= 0 || par >= 0) && S[cur * B4_EXS] != 0) { S[cur * B4_EXS] = 0; S[cur * B4_EXS + 1] = 0; hd[B4H_EXN] -= 1.f; hd[B4H_EXLOST] += 1.f; hd[B4H_RECPRUNE] += 1.f; } } } // stuck at chance: lost as another takes charge // no room: the pattern under which things went worst makes way (a brain's patterns grow and shrink with its life)
  else if (md == 0) { if (z > k->s.exZ && age >= (float)hold) { md = 1; for (int q = 0; q < E; q++) S[q * B4_EXS + 3] = 0; S[cur * B4_EXS + 3] = hd[B4H_RMID] + 1e6f; pick = 1; } } // trouble: how the one in charge has done lately is its turn's result
  else if (age >= (float)hold) { const float tr = hd[B4H_EXSUM] / age;
    if (tr > hd[B4H_RSLOW] - 0.5f * k->s.exZ * sd / sqrtf(age)) { md = 0; hd[B4H_RMID] = hd[B4H_RSLOW]; } // this turn went about as usual: it stays, and the trouble is over
    else if (md == 1) { S[cur * B4_EXS + 3] = tr + 1e6f; pick = 1; }
    else if (z < 0.5f * k->s.exZ) md = 0; // settled, and what is usual has come down to how things are
    else if (room && S[cur * B4_EXS + 1] > 8.f * (float)hold) par = cur; } // settled on an old expert that still does not fit: a new one (an expert still new itself is left to learn)
  if (pick) { int best = cur; float bl = -1.f, br = -1e30f;
    for (int q = 0; q < E; q++) { if (S[q * B4_EXS] == 0) continue;
      if (S[q * B4_EXS + 3] < 5e5f) { if (S[q * B4_EXS + 1] > bl) { bl = S[q * B4_EXS + 1]; nxt = q; } } // not yet tried: the most experienced first
      else if (S[q * B4_EXS + 3] - 1e6f > br) { br = S[q * B4_EXS + 3] - 1e6f; best = q; } }
    if (nxt < 0) { md = 2; if (room) par = best; else nxt = best; } // every expert has had its turn: the best stays, or none fits and a new one is added
    else S[nxt * B4_EXS + 3] = 1e6f; }
  if (par >= 0) { // a new expert: it starts from a share of its parent's direct links, and learns this
    float *th = k->th; const int nS = B4_NI * B4_NO; nxt = freeS; md = 2; for (int q = 0; q < B4_FGS; q++) k->fgS[nxt * B4_FGS + q] = 0; // (its gate, B4Set fg, unset)
    for (int i = 0; i < nS; i++) { th[k->oSmu + nxt * nS + i] = 0.f * th[k->oSmu + par * nS + i]; k->am[k->oSmu + nxt * nS + i] = 0; k->av[k->oSmu + nxt * nS + i] = 0;
      th[k->oFmu + nxt * nS + i] = 0.f * th[k->oFmu + par * nS + i]; k->am[k->oFmu + nxt * nS + i] = 0; k->av[k->oFmu + nxt * nS + i] = 0; k->omg[nxt * nS + i] = 0; } // its fast set too; and none of its links is stiff yet
    for (int o = 0; o < B4_NO; o++) { th[k->oBmu + nxt * B4_NO + o] = 0.f * th[k->oBmu + par * B4_NO + o]; k->am[k->oBmu + nxt * B4_NO + o] = 0; k->av[k->oBmu + nxt * B4_NO + o] = 0; }
    for (int i = 0; i < B4_NO * H; i++) { th[k->oWmu + nxt * B4_NO * H + i] = 0; k->am[k->oWmu + nxt * B4_NO * H + i] = 0; k->av[k->oWmu + nxt * B4_NO * H + i] = 0; }
    if (k->s.exWhole) { for (int i = 0; i < nS; i++) th[k->oSmu + nxt * nS + i] = th[k->oSmu + par * nS + i]; for (int o = 0; o < B4_NO; o++) th[k->oBmu + nxt * B4_NO + o] = th[k->oBmu + par * B4_NO + o]; for (int i = 0; i < B4_NO * H; i++) { th[k->oWmu + nxt * B4_NO * H + i] = th[k->oWmu + par * B4_NO * H + i]; k->mk[k->oWmu + nxt * B4_NO * H + i] = k->mk[k->oWmu + par * B4_NO * H + i]; } } // (B4Set exWhole) its parent whole (2, its fast links too, was removed on 2026-11-25)
    if (rec) { float *w = k->recW + nxt * B4_REC_W; for (int i = 0; i < B4_REC_W; i++) w[i] = 0; for (int i = 0; i < B4_RCS; i++) k->recS[nxt * B4_RCS + i] = 0; w[0] = hd[B4H_RSLOW];
      if (k->s.recCons > 0) { const float *wc = k->recW + cur * B4_REC_W; float *v = k->recV + nxt * B4_REC_W; if (nxt != cur && S[cur * B4_EXS] != 0) for (int i = 0; i < B4_REC_W; i++) w[i] = wc[i]; for (int i = 0; i < B4_REC_W; i++) v[i] = w[i]; } /* (the fast copy of the one in charge has been learning this situation since the evidence began) */
      for (int q = 0; q < E; q++) { k->recT[nxt * E + q] = 0; k->recT[q * E + nxt] = 0; } for (int s = 0; s <= B4_NI; s++) k->recG[nxt * (B4_NI + 1) + s] = 0; for (int s = 0; s < 2 * B4_NI; s++) k->recM[nxt * 2 * B4_NI + s] = 0; } // its pattern starts as the pattern of nothing known
    if (rec && k->s.sit > 0) { k->exSit[nxt] = k->sitS[k->s.sit * B4_SITS];
      if (sitNew && k->s.sitCopy) { // a new situation's expert starts as the one that has acted in it so far (its direct links; on a shared core its links from the core too), and its pattern as that one's
        for (int i = 0; i < nS; i++) { th[k->oSmu + nxt * nS + i] = th[k->oSmu + cur * nS + i]; th[k->oFmu + nxt * nS + i] = th[k->oFmu + cur * nS + i]; }
        for (int o = 0; o < B4_NO; o++) th[k->oBmu + nxt * B4_NO + o] = th[k->oBmu + cur * B4_NO + o];
        if (k->s.exShare) for (int i = 0; i < B4_NO * H; i++) th[k->oWmu + nxt * B4_NO * H + i] = th[k->oWmu + cur * B4_NO * H + i];
        for (int i = 0; i < B4_REC_W; i++) k->recW[nxt * B4_REC_W + i] = k->recW[cur * B4_REC_W + i]; if (k->s.recCons > 0) for (int i = 0; i < B4_REC_W; i++) k->recV[nxt * B4_REC_W + i] = k->recW[cur * B4_REC_W + i]; } }
    S[nxt * B4_EXS] = 1.f; S[nxt * B4_EXS + 1] = 0; S[nxt * B4_EXS + 2] = 0; S[nxt * B4_EXS + 3] = 0; hd[B4H_EXN] += 1.f; hd[B4H_EXSPAWN] += 1.f; }
  if (rec && nxt >= 0 && nxt != cur) { // the thoughts made while the evidence against the old one built were made in the new one's situation: they are the new one's to learn from, and no longer teach the old one's acts what does not hold where it fits
    const int fill = (int)hd[B4H_FILL], WS = k->WS; int back = (int)hd[B4H_RECRUN] + 1; if (back > fill) back = fill;
    for (int j = 0; j < back; j++) k->win[b4k_entry(k, fill - 1 - j, fill) * WS + B4W_EX] = (float)nxt + (k->s.fg > 0 && !b4k_fg_on(k, nxt) ? 0.5f : 0.f); }
  if (nxt >= 0) { if (nxt != cur && rec && k->s.recCons > 0 && S[cur * B4_EXS] != 0 && S[cur * B4_EXS + 1] > 2.f * (float)hold) { float *w = k->recW + cur * B4_REC_W; const float *v = k->recV + cur * B4_REC_W; for (int i = 0; i < B4_REC_W; i++) w[i] = v[i]; } // the pattern that leaves charge is its slow copy again
    if (nxt != cur) { hd[B4H_EXSW] += 1.f; if (rec) { hd[B4H_RECHOT] += 1.f; if (hd[B4H_RECFROM] == 0) { hd[B4H_RECFROM] = (float)(cur + 1); for (int s = 0; s < B4_NI; s++) k->recB[s] = k->in[B4I_X + s]; } } cur = nxt; } hd[B4H_EXAGE] = 0; hd[B4H_EXSUM] = 0; if (rec) { for (int q = 0; q < E; q++) k->recS[q * B4_RCS] = 0; hd[B4H_RECDN] = 0; hd[B4H_RECDS] = 0; hd[B4H_RECRUN] = 0; hd[B4H_RECCALM] = 0; hd[B4H_RMID] = hd[B4H_RSLOW]; md = 0; } }
  hd[B4H_EXCUR] = (float)cur; hd[B4H_EXMODE] = (float)md;
}
// One thought: take in what the last act brought, learn, then act on what it senses now.
B4_FN void b4k_step(const B4K *k) {
  const int H = k->s.H, T = k->s.T, WS = k->WS; const int fill = (int)k->hdr[B4H_FILL], mode = (int)k->in[B4I_MODE], ended = k->hdr[B4H_ENDED] != 0; const float *th = k->th;
  // Imitation (mode 2; brain4.h b4_imitate): not a thought of its life. On the senses given, in the state it is in, the act given (as a
  // drive) is made likelier by a direct step of the policy (for a choice: the slope of the logarithm of that option's chance, so the
  // other options fall as it rises), times the weight given in the reward's place. The window, its state, its value and its models
  // are left as they are. What it did before (for the core's input) is given in the noise's place.
  // With no act given and the end's flag set, every choice is drawn toward even chances instead (what is not known stays open).
  if (mode == 2) { float *e = k->imW;
    B4_PAR(i, WS) e[i] = i < B4_NI ? k->in[B4I_X + i] : i >= B4W_HIN + H ? 0.f : i >= B4W_HIN ? k->h[i - B4W_HIN] : 0.f;
    B4_SYNC;
    B4_SEQ { for (int o = 0; o < B4_NO; o++) { const int on = k->in[B4I_DRV_ON + o] != 0; float m = 0, a = 0, d = 0;
        if (b4k_cat(k, o)) { int lo = o, hi = o, take = -1; while (lo > 0 && k->on[lo - 1] == k->on[o]) lo--; while (hi + 1 < B4_NO && k->on[hi + 1] == k->on[o]) hi++;
          for (int q = lo; q <= hi; q++) if (k->in[B4I_DRV_ON + q] != 0 && (take < 0 || k->in[B4I_DRV + q] > k->in[B4I_DRV + take])) take = q;
          d = take >= 0 ? 1.f : 0.f; m = take == o ? 1.f : 0.f; a = take < 0 ? 0.f : m > 0.5f ? 1.f : -1.f;
          if (take < 0 && k->in[B4I_TERM] != 0) { d = 1.f; m = 1.f / (float)(hi - lo + 1); } } // (no act given, and asked to keep open: the choice is drawn toward even chances)
        else if (k->on[o] != 0 && on) { a = k->in[B4I_DRV + o]; a = a > 0.999f ? 0.999f : a < -0.999f ? -0.999f : a; m = 0.5f * logf((1.f + a) / (1.f - a)); d = 1.f; }
        e[B4W_M + o] = m; e[B4W_MU + o] = d; /* (in this row: whether the output was given) */ e[B4W_A + o] = a; e[B4W_AP + o] = k->in[B4I_XI + o]; }
      e[B4W_R] = k->in[B4I_R]; e[B4W_SIG] = k->in[B4I_SIG]; e[B4W_TERM] = 1.f; e[B4W_PAD] = 1.f; e[B4W_EX] = k->E > 1 ? k->hdr[B4H_EXCUR] + (k->s.fg > 0 && !b4k_fg_on(k, (int)k->hdr[B4H_EXCUR]) ? 0.5f : 0.f) : k->s.fg > 0 ? k->hdr[B4H_FG] : 0.f; }
    B4_SYNC;
    b4k_learn(k, e, 1, 1, k->in + B4I_X, 3);
    return; }
  // After an end, a new episode: the thought before this one keeps the outcome and the end it was given, and is marked (B4W_PAD) so
  // that the senses that follow it, which are another episode's, are not what it should have predicted.
  B4_SEQ { if (fill > 0 && ended) { k->win[b4k_entry(k, fill - 1, fill) * WS + B4W_PAD] = 1.f; }
    if (fill > 0 && !ended) { float *prev = k->win + b4k_entry(k, fill - 1, fill) * WS; prev[B4W_R] = k->in[B4I_R]; prev[B4W_TERM] = k->in[B4I_TERM]; k->hdr[B4H_RBAR] += 0.01f * (k->in[B4I_R] - k->hdr[B4H_RBAR]);
      // arousal: how far what it has felt lately runs below what it usually feels, in units of how much that varies (0 to 3); it widens its exploration (things got worse: try other things)
      { const float r = k->in[B4I_R], dv = r - k->hdr[B4H_RSLOW]; k->hdr[B4H_RFAST] += 0.05f * (r - k->hdr[B4H_RFAST]); k->hdr[B4H_RSLOW] += 0.002f * dv; k->hdr[B4H_RVAR] += 0.01f * (dv * dv - k->hdr[B4H_RVAR]);
        float ar = (k->hdr[B4H_RSLOW] - k->hdr[B4H_RFAST]) / sqrtf(k->hdr[B4H_RVAR] + 1e-4f); ar = ar < 0 ? 0.f : ar > 3.f ? 3.f : ar;
        k->hdr[B4H_AROUSAL] = ar; }
      if (k->E > 1 && mode == 0 && k->s.rec <= 0) b4k_experts(k);
      if (k->s.fg > 0 && mode == 0) { // the fast links' gate (B4Set fg): a turn's end. With several experts: the gate of the expert that made the last thought (what is felt now is its act's outcome)
        int gc = k->E > 1 ? (int)prev[B4W_EX] : 0; if (!(gc >= 0 && gc < k->E)) gc = 0; float *G = k->E > 1 ? k->fgS + gc * B4_FGS : k->hdr + B4H_FG, *GK = k->E > 1 ? G + 5 : k->hdr + B4H_FGK; // G: on, age, sum, m0, m1 (in the header these five are in a row)
        const float age = G[1] + 1.f, sum = G[2] + k->in[B4I_R]; G[1] = age; G[2] = sum;
        if (age >= (float)k->s.fg) { const int cur = G[0] != 0, P0 = k->s.fgP > 1 ? k->s.fgP : 1, PM = k->s.fgPmax > P0 ? (k->s.fgPmax < 4096 ? k->s.fgPmax : 4096) : P0; const float m = sum / age, z = k->s.fgZ;
          int P = (int)(GK[0] / 1024.f), since = (int)GK[0] - P * 1024, next; float e0 = G[3], e1 = G[4];
          if (P <= 0) { if (!cur) { e0 = m; next = 1; since = 0; } else { e1 = m; since++; if (since < 1) next = 1; else { P = P0; since = 0; next = e1 > e0 + z; } } } // each way's first turn (the fast links' first try: fgF turns)
          else { const int was = e1 > e0 + z; if (cur) e1 += 0.5f * (m - e1); else e0 += 0.5f * (m - e0); const int best = e1 > e0 + z;
            if (cur != was) { P = best != was ? P0 : (2 * P > PM ? PM : 2 * P); since = 0; next = best; } // a try of the other way: it takes charge, or is tried more rarely
            else if (best != was) { P = P0; since = 0; next = best; } // the one in charge has fallen under what the other last showed
            else { since++; next = since >= P ? !best : best; } }
          G[0] = next ? 1.f : 0.f; GK[0] = (float)(P * 1024 + (since < 1023 ? since : 1023)); G[3] = e0; G[4] = e1; G[1] = 0; G[2] = 0; } } } } // (none of this at a new episode's first thought: what it is given there is no outcome)
  if (fill > 0 && !ended) { const float *prev = k->win + b4k_entry(k, fill - 1, fill) * WS; B4_PAR(s, B4_NI) { const float d = k->in[B4I_X + s] - prev[B4W_X + s]; k->sdv[s] += 0.01f * (d * d - k->sdv[s]); } }
  B4_SYNC;
  if (k->E > 1 && k->s.rec > 0 && mode == 0 && fill > 0 && !ended) { // recognition: every pattern against what just happened, then who is in charge (after the sync: it reads the senses' usual changes)
    B4_SEQ { const float *prev = k->win + b4k_entry(k, fill - 1, fill) * WS; b4k_recog(k, prev + B4W_X, prev + B4W_A, k->in + B4I_X); if (k->s.sit > 0) b4k_sit(k, k->in + B4I_X); b4k_experts(k); if (k->hdr[B4H_SGFELT] != 0) k->win[b4k_entry(k, fill - 1, fill) * WS + B4W_R] += k->hdr[B4H_SGFELT]; }
    B4_SYNC; }
  const int phase = (int)k->hdr[B4H_PHASE];
  B4_SYNC; // (B23, native/findings/brain_v4_bugs.md) every thread has read the phase before thread 0 writes the next one below (GPU: with no learning step
           // between, no barrier stood between this read and that write, so a late warp could read the new phase and learn alone; the CPU: nothing)
  if (fill > 0 && (phase == 0 || mode == 1)) b4k_learn(k, k->win, (int)k->hdr[B4H_POS], fill, k->in + B4I_X, 0);
  if (k->s.crRev > 0 && mode == 0 && fill > 1 && !ended) { const float dr = k->in[B4I_R] - k->hdr[B4H_RSLOW]; if (dr * dr > k->s.crRev * k->s.crRev * (k->hdr[B4H_RVAR] + 1e-4f)) { B4_SYNC; b4k_learn(k, k->win, (int)k->hdr[B4H_POS], fill, k->in + B4I_X, 1); B4_SEQ { k->hdr[B4H_REPLAYS] += 1.f; } } } // (crRev) a surprising outcome: the window learned from once more (counted with the replays)
  // [Replay (seg) was removed: no window is kept for being lived through again; only sil (below) and crRev (off) re-learn a window.]
  // Self-imitation (B4Set sil): now and then a kept stretch is lived again as a teacher (b4k_learn's third way); every window's length
  // of thoughts the window is scored, and kept if it felt better than usual and better than the least of what is kept.
  if (k->s.sil > 0 && mode == 0 && fill == T) { const int S = k->s.sil, SW = T * WS + 1, posNow = (int)k->hdr[B4H_POS]; float *ss = k->silS; const uint32_t sd = (uint32_t)k->in[B4I_SEED];
    int have = 0; for (int q = 0; q < S; q++) if (ss[q] > 0) have++;
    const float u = (float)(b4_hash(sd ^ 0x3c6ef372U) >> 8) * 5.9604645e-8f; int pickS = -1; if (have > 0) { int r = (int)(b4_hash(sd ^ 0x5be0cd19U) % (uint32_t)have); for (int q = 0; q < S; q++) if (ss[q] > 0 && r-- == 0) { pickS = q; break; } }
    const int sgPos = pickS >= 0 ? (int)k->silB[pickS * SW + T * WS] : 0, age = (int)ss[S];
    B4_SYNC; // every thread has read what it needs before any of it is written
    if (pickS >= 0 && u < k->s.silP) { float *sg = k->silB + pickS * SW;
      b4k_learn(k, sg, sgPos - 1 < 0 ? T - 1 : sgPos - 1, T - 1, sg + b4k_at(k, sgPos, T - 1, T) * WS + B4W_X, 2);
      B4_SEQ { ss[S + 1] += 1.f; } }
    B4_SEQ { int slot = -1;
      if (age >= T) { float sc = 0; const float rbar = k->hdr[B4H_RBAR]; for (int j = 0; j < T; j++) sc += k->win[b4k_at(k, posNow, j, T) * WS + B4W_R] - rbar; sc = sc / sqrtf((float)T * (k->hdr[B4H_VARD] + 0.01f));
        int lo = 0; for (int q = 0; q < S; q++) { if (ss[q] > 0) { ss[q] -= k->s.silD; if (ss[q] < 0) ss[q] = 0; } if (ss[q] < ss[lo]) lo = q; }
        if (sc > 0 && sc > ss[lo]) { slot = lo; ss[lo] = sc; } ss[S] = 0; }
      ss[S + 2] = (float)slot; ss[S] += 1.f; }
    B4_SYNC;
    if (ss[S + 2] >= 0) { float *sg = k->silB + (int)ss[S + 2] * SW; B4_PAR(i, T * WS) sg[i] = k->win[i]; B4_SEQ { sg[T * WS] = (float)posNow; } }
    B4_SYNC; }
  B4_SEQ { k->hdr[B4H_PHASE] = (float)((phase + 1) % (k->s.every > 0 ? k->s.every : 1)); k->hdr[B4H_ENDED] = mode == 1 ? 1.f : 0.f; }
  B4_SYNC;
  if (mode == 1) return; // an end (its death): it took in what came and learned; there is nothing to do after
  const int pos = (int)k->hdr[B4H_POS]; float *e = k->win + pos * WS; const float sig = k->in[B4I_SIG] * (1.f + k->s.ar * k->hdr[B4H_AROUSAL]); const float *prevA = fill > 0 ? k->win + b4k_entry(k, fill - 1, fill) * WS + B4W_A : k->ak;
  B4_SEQ { if (fill == 0) for (int o = 0; o < B4_NO; o++) k->ak[o] = 0; }
  B4_SYNC;
  B4_PAR(o, B4_NO) e[B4W_AP + o] = prevA[o];
  B4_PAR(i, H) e[B4W_HIN + i] = k->h[i];
  B4_PAR(s, B4_NI) e[B4W_X + s] = k->in[B4I_X + s];
  B4_SYNC;
  b4k_nz(k, e + B4W_X, e + B4W_AP); if (k->eF > 0) b4k_eye_fwd(k, e + B4W_X + k->s.eyeAt, 0, 1, k->eNowP, k->eNowI, k->eNow); b4k_gru(k, e + B4W_HIN, T); b4k_heads(k, T);
  // Imagination: before it acts it tries K acts in its head (the one its exploration drew, and others drawn the same way), follows each
  // `depth` thoughts ahead by its own predictions (how its senses will change, what it will feel; after the first, acting as it usually
  // would), and takes the one it expects most from: what it predicts it will feel on the way, and the value of where that leaves it.
  // Everything it uses here it learned from its own life; while its predictions are poor the choice is as good as a draw.
  const int Z = k->s.Z, K = k->s.plan > B4_PLAN_MAX ? B4_PLAN_MAX : k->s.plan, D = k->s.depth < 1 ? 1 : k->s.depth; const float *hoT = k->sho + T * H, *muT = k->smu + T * B4_NO;
  B4_SEQ { k->imSc[B4_PLAN_MAX + 1] = 0; k->imSc[B4_PLAN_MAX + 2] = 0; if (k->s.cat > 0) b4k_cat_draw(k, muT, sig, (uint32_t)k->in[B4I_SEED], 0, k->sPc + T * B4_NO, k->sPc + (T + 1) * B4_NO, 1); } // (its choices drawn: row T of sPc)
  B4_SYNC;
  if (K > 1 && fill >= 2) {
    const uint32_t seed = (uint32_t)k->in[B4I_SEED];
    B4_SEQ { int nS = 0; for (int s = 0; s < B4_NI; s++) if (k->sdv[s] > 1e-8f) k->pl[nS++] = (float)s; k->pl[B4_NI] = (float)nS; }
    B4_SYNC;
    const int nS = (int)k->pl[B4_NI], M = k->s.ep; const float sdNow = sqrtf(k->hdr[B4H_VARD] + 0.01f);
    B4_PAR(q, M) { const float *ee = k->ep + q * B4_EPW; float d = -1.f; if (ee[B4_NI + B4_NO + 1] != 0) { d = 0; for (int s = 0; s < B4_NI; s++) { const float u = e[B4W_X + s] - ee[s]; d += u * u; } } k->epD[q] = d; }
    B4_SYNC;
    for (int c = 0; c < K; c++) {
      B4_PAR(o, B4_NO) { float m = 0; if (k->on[o] != 0) m = muT[o] + sig * (c == 0 ? k->in[B4I_XI + o] : b4_gauss(seed, c, o)); k->imM[c * B4_NO + o] = m; k->imA[o] = k->on[o] != 0 ? b4_tanh(m) : 0.f; }
      if (k->s.cat > 0) { B4_SYNC; B4_SEQ { float *mc = k->imM + c * B4_NO; if (c > 0) b4k_cat_draw(k, muT, sig, seed, c, k->sPc + (T + 1) * B4_NO, k->sPc + (T + 2) * B4_NO, 0); /* (an imagined draw, in the working rows after the window's) */
          for (int o = 0; o < B4_NO; o++) if (b4k_cat(k, o)) { mc[o] = c > 0 ? k->sPc[(T + 1) * B4_NO + o] : k->sPc[T * B4_NO + o]; k->imA[o] = mc[o] > 0.5f ? 1.f : -1.f; } } }
      B4_PAR(s, B4_NI) k->imX[s] = e[B4W_X + s];
      B4_SEQ { k->imSc[c] = 0; k->imU[c] = 0; }
      B4_SYNC;
      if (M > 0 && k->s.epK != 0) { // what acts like this one brought in moments like this one
        B4_PAR(q, M) { float w = 0; if (k->epD[q] >= 0) { const float *ee = k->ep + q * B4_EPW; float da = 0; for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) { const float u = k->imA[o] - ee[B4_NI + o]; da += u * u; } w = b4_exp(-(k->s.epKx * k->epD[q] + k->s.epKa * da)); } k->epWt[q] = w; }
        B4_SYNC;
        B4_SEQ { float num = 0, den = 0; for (int q = 0; q < M; q++) { num += k->epWt[q] * k->ep[q * B4_EPW + B4_NI + B4_NO]; den += k->epWt[q]; } k->imSc[c] += k->s.epK * sdNow * num / (den + 1.f); }
        B4_SYNC; }
      if (k->s.qT) { b4k_imag(k, hoT, k->imA); // the model of an act's worth, asked directly
        B4_SEQ { const float *wr = th + k->oWr; float r = th[k->oBr] + b4_dot(wr, hoT, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) r += wr[H + o] * k->imA[o]; r += b4_dot(th + k->oWrz, k->zz, Z); k->imSc[c] += r; }
        B4_SYNC; }
      else for (int d = 0; d < D; d++) { const float *hs = d == 0 ? hoT : k->sho + ((d - 1) & 1) * H; const int slot = d & 1; float disc = 1; for (int q = 0; q < d; q++) disc *= k->s.gamma;
        b4k_imag(k, hs, k->imA);
        B4_PAR(q, nS) { const int s = (int)k->pl[q]; const float *w = th + k->oWp + s * (H + B4_NO); float p = th[k->oBp + s] + b4_dot(w, hs, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) p += w[H + o] * k->imA[o]; p += b4_dot(th + k->oWpz + s * Z, k->zz, Z); float v = k->imX[s] + p; v = v > 2.f ? 2.f : v < -2.f ? -2.f : v; k->imBase[s] = v; }
        B4_SEQ { const float *wr = th + k->oWr; float r = th[k->oBr] + b4_dot(wr, hs, H); for (int o = 0; o < B4_NO; o++) if (k->on[o] != 0) r += wr[H + o] * k->imA[o]; r += b4_dot(th + k->oWrz, k->zz, Z); k->imSc[c] += disc * r; if (d == 0 && k->s.unc != 0) { float u = th[k->oBu] + b4_dot(th + k->oWu, k->zz, Z); u = u < 0 ? 0.f : u > 10.f ? 10.f : u; k->imU[c] = k->s.unc * sdNow * u; } }
        B4_SYNC;
        B4_PAR(q, nS) { const int s = (int)k->pl[q]; k->imX[s] = k->imBase[s]; }
        B4_SYNC;
        b4k_nz(k, k->imX, k->imA); if (k->eF > 0) b4k_eye_fwd(k, k->imX + k->s.eyeAt, 0, 1, k->eNowP, k->eNowI, k->eNow); b4k_gru(k, hs, slot); b4k_heads(k, slot);
        B4_SEQ { if (d == D - 1) k->imSc[c] += disc * k->s.gamma * k->sV[slot]; }
        B4_PAR(o, B4_NO) k->imA[o] = k->on[o] != 0 ? b4_tanh(k->smu[slot * B4_NO + o]) : 0.f; // what it would usually do there
        B4_SYNC; }
    }
    B4_SEQ { // how far to trust it: has what it expected of its acts (each against the others it imagined) gone with how they turned out (the outcome against what the state promised)?
      if (fill > 0 && !ended && !k->s.qT) { const float dl = (k->in[B4I_R] - k->hdr[B4H_RBAR]) + k->s.gamma * k->sV[T] - k->hdr[B4H_PV], ap = k->hdr[B4H_APRED];
        k->hdr[B4H_CAD] += 0.02f * (ap * dl - k->hdr[B4H_CAD]); k->hdr[B4H_CAA] += 0.02f * (ap * ap - k->hdr[B4H_CAA]); k->hdr[B4H_CDD] += 0.02f * (dl * dl - k->hdr[B4H_CDD]);
        float tr = k->hdr[B4H_CAD] / sqrtf(k->hdr[B4H_CAA] * k->hdr[B4H_CDD] + 1e-12f); tr = tr < 0 ? 0.f : tr > 1.f ? 1.f : tr; k->hdr[B4H_TRUST] = tr; }
      int best = 0; float mean = 0; for (int c = 0; c < K; c++) { mean += k->imSc[c]; if (k->imSc[c] + k->imU[c] > k->imSc[best] + k->imU[best]) best = c; } mean /= (float)K;
      const float u = (float)(b4_hash(seed ^ 0x5bd1e995U) >> 8) * 5.9604645e-8f; if (!(u < k->s.trustK * k->hdr[B4H_TRUST])) best = 0;
      k->imSc[B4_PLAN_MAX + 1] = (float)best; k->imSc[B4_PLAN_MAX + 2] = k->imSc[best] - k->imSc[0]; k->hdr[B4H_APRED] = k->imSc[best] - mean; k->hdr[B4H_PV] = k->sV[T]; }
    B4_SYNC;
  }
  const int pick = (int)k->imSc[B4_PLAN_MAX + 1];
  B4_PAR(o, B4_NO) { const float mu = k->smu[T * B4_NO + o]; float m = 0, a = 0;
    if (b4k_cat(k, o)) { m = pick > 0 ? k->imM[pick * B4_NO + o] : k->sPc[T * B4_NO + o]; a = m > 0.5f ? 1.f : -1.f; } // one of a choice's options: taken (1) or not (-1)
    else
    if (k->on[o] != 0) { m = pick > 0 ? k->imM[pick * B4_NO + o] : mu + sig * k->in[B4I_XI + o]; a = b4_tanh(m); if (k->in[B4I_DRV_ON + o] != 0) { m = mu + (k->in[B4I_DRV + o] - b4_tanh(mu)); a = k->in[B4I_DRV + o]; } }
    e[B4W_MU + o] = mu; e[B4W_M + o] = m; e[B4W_A + o] = a; k->out[B4O_A + o] = a; }
  B4_PAR(i, H) k->h[i] = k->sho[T * H + i];
  B4_SEQ { e[B4W_SIG] = sig; e[B4W_R] = 0; e[B4W_TERM] = 0; e[B4W_PAD] = 0; if (k->s.crOwn > 0) e[B4W_HIN + H] = 0; e[B4W_EX] = k->E > 1 ? k->hdr[B4H_EXCUR] + (k->s.fg > 0 && !b4k_fg_on(k, (int)k->hdr[B4H_EXCUR]) ? 0.5f : 0.f) : k->s.fg > 0 ? k->hdr[B4H_FG] : 0.f; k->out[B4O_EXCUR] = k->hdr[B4H_EXCUR]; k->out[B4O_EXN] = k->E > 1 ? k->hdr[B4H_EXN] : 1.f; k->out[B4O_EXSW] = k->hdr[B4H_EXSW]; k->out[B4O_V] = k->sV[T]; k->out[B4O_PICK] = (float)pick; k->out[B4O_TRUST] = k->hdr[B4H_TRUST]; k->out[B4O_AROUSAL] = k->hdr[B4H_AROUSAL]; k->out[B4O_LINKS] = k->hdr[B4H_LINKS]; k->out[B4O_LINKS_OF] = k->hdr[B4H_LINKS_OF]; k->out[B4O_UNITS] = k->hdr[B4H_UNITS]; k->out[B4O_GAIN] = k->imSc[B4_PLAN_MAX + 2]; k->hdr[B4H_POS] = (float)((pos + 1) % T); k->hdr[B4H_FILL] = (float)(fill < T ? fill + 1 : T); }
  B4_SYNC;
}
#endif
