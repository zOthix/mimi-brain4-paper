// libbrain4's memory of what was SHOWN (native/findings/brain_v4_image.md s.6g; generic, beside the mind, off unless asked for).
// The skill library learns from what its own tries brought; this learns from being shown. When the right act for a situation is
// revealed (a label after a guess; what a demonstrator did and was paid for; a correction), the pair (the situation as it was
// sensed, the act shown) is written AT ONCE, whole, as one entry. Nothing is averaged in and no try of my own is needed.
//   Read by likeness: at a situation the entries nearest to it (squared distance over the senses, each sense with a weight of its
//   own, 1 at first) say which act was shown there. k=1: the nearest entry; more: the k nearest vote, each by its trust over its
//   distance. Entries as near as the nearest one always vote together (the same situation shown twice).
//   LEARNING WHY IT FAILED (the user: "the learning of why something failed is very very important"). When what it recalled is
//   then shown to be wrong, the entry it went by is not deleted. If there is no entry yet with the act shown, the situation is a
//   new thing and is simply written. If the misleading entry was the SAME situation (as near as can be) with another act, the
//   world changed or the showing was unsure: its trust is halved (it votes less) and the new showing stands beside it. Else the
//   senses are compared: the situation, the entry that misled it, and the nearest entry that holds the act now shown. A sense in
//   which the situation was nearer the misleading entry than the right one told them apart the wrong way; one that had them the
//   right way round told them apart well. The same comparison is made when the recall was right (the nearest entry of another act
//   in the misleading one's place): each sense keeps the mean of how well it told them apart over the latest comparisons, and
//   is weighed by it (exp(lr x the mean over its own spread), the weights' mean 1). From failures alone the weights follow each failure's chance and
//   the reading gets worse (measured, s.6g); with the successes beside them it is what on average tells things apart.
//   b4w_clear forgets the entries and keeps the weights: what was learned about telling things apart is not one problem's.
// Nothing here knows any task; the caller says what the key is (the senses; an eye's features) and maps what is shown to a token.
#ifndef BRAIN4_SHOWN_H
#define BRAIN4_SHOWN_H
#include <stdint.h>
#include <stdio.h>
typedef struct B4W { int ownT; /* (ownT 1; for whoever makes the key from b4w_cmp) no lesson from a showing whose right entry is not of the situation's own time: when the recall was wrong and the nearest entry holding the act shown is FARTHER than the entry that misled, that "right" entry is most likely another thing that once had the same act (an older problem's), and bringing the situation toward it teaches noise; the comparison is then not offered. 0: every comparison is offered, as before. */ float hl, stale; /* WHAT IS STALE (s.6h; both 0: off, the reading as it was). A memory that is never cleared holds entries of a world that has since changed (the same acts shown for other situations). hl: an entry counts as farther the older it is: its distance times 1 + (showings since it was written or last made fresh) / hl. stale (0..1): an entry that misled a recall (another situation's, shown wrong) has its trust multiplied by this, and an entry's distance is divided by its trust, so what keeps misleading fades by its own failures and nothing is deleted. */ int nr, qHas, triOn; float *raw, *qraw, *tri; char *hasRaw; /* (b4w_raw) each entry's situation as sensed, the last asked one's, and the last comparison's three */ int ni, cap, n, k, hasQ; float lr, conf; float *x, *w, *q, *trust, *g; int gn; int *tok; long *at; long t;
  long nWrite, nSame, nAsk, nAns, nFail, nSharp, nDoubt, nNew; } B4W; // x: cap x ni keys; w: each sense's weight; g, gn: each sense's mean of how well it told the right entry from the other, and over how many comparisons; q: the situation last asked about // counts: entries written, showings of an entry already held, readings, readings answered, recalls then shown wrong, of those sharpened, entries doubted, wrong for want of any entry with the act
B4W *b4w_new(int ni, int cap, int k, float lr, float conf); // cap entries (the least trusted, then the oldest, makes room); lr: how sharply a sense is weighed by how well it has told entries apart (0: all senses 1); conf: a reading answers only when its nearest other act is this share farther (0: always)
void b4w_free(B4W *m);
void b4w_reset(B4W *m);                                  // everything forgotten, the weights 1 again
void b4w_clear(B4W *m);                                  // the entries forgotten, the weights kept
int b4w_recall(B4W *m, const float *key, float *conf);   // the act shown at the likest situations (-1: nothing kept, or not sure enough); the key is remembered as the situation asked about
int b4w_peek(const B4W *m, const float *key, float *conf, int *entry, float *dist); // the same, nothing remembered or counted
void b4w_shown(B4W *m, const float *key, int tok, float sure); // the right act for the situation (NULL: the one last asked about) was shown to be tok; sure: its trust (1: a label; under 1: an act seen to pay another)
int b4w_io(B4W *m, FILE *f, int wr);
// THE KEY TAUGHT BY THE SAME COMPARISON (s.6h). Weighing senses cannot help where no fixed sense tells things apart (pictures): what must
// sharpen there is whatever MAKES the key (an eye's filters). For that the memory keeps, beside each entry's key, the situation as it was
// sensed (b4w_raw; b4w_see gives it for the situation last asked about), and after each showing offers the comparison it made as three
// situations: the one shown, the nearest entry holding the act shown, and the entry that misled it (when the recall was right: the nearest
// entry of another act). The caller moves its key-maker so the first is nearer the second and farther from the third (b4_eye_shown does it
// for a mind's eye), then has every entry's key made again (b4w_rekey). The situations as sensed are not saved with the memory.
void b4w_raw(B4W *m, int nr);                            // keep situations as sensed, nr numbers each (0: stop)
void b4w_see(B4W *m, const float *raw);                  // the situation last asked about (b4w_recall), as it was sensed
int b4w_cmp(const B4W *m, const float **q, const float **right, const float **other); // the last showing's comparison: 0 none was made; 1 the recall had been right (or silent); 2 it had been wrong
void b4w_rekey(B4W *m, void (*key)(void *ctx, const float *raw, float *out), void *ctx); // every entry's key (and the last asked situation's) made again from what was sensed
#endif
