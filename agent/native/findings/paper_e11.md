# Paper E11: compute per thought (FLOPs, memory) of the benchmark agent

Branch paper-e1 (native/src = e002b2bc). Written 2026-11-26 by the E11 count worker (read-only analysis of the core plus one
instrumented copy of `b4_gym_lib` in /tmp on lab-server; helper sources in `native/gym/e11/`: dims.c, dims2.c, patch.py, model.py,
rss*.py/sh, run.sh, live.sh). Counting rule: a multiply-add = 2 FLOPs; tanh, sigmoid, exp = 1 each, listed apart.
The instrumented run: m3 (`native/minds/v4_meta3.b4`), held-out ten x 2 lives (seeds from 800000), 12,000 thoughts, 1 thread,
D+thaw+sil with EVO as the second way (`--mset force=1`) and the failure memory: 240,000 thoughts in 124 s (lab-server, loaded; the
wall time for the paper comes from `paper-e11-time.sh` instead). The measured run gives only rates and sparsity; FLOPs are counted from code.

## Dims and parameters
NI 24 senses, NO 3 acts, core input 27, GRU H=64, imagination Z=32, window T=48, 4 expert heads on one core (2.42 alive on average in
the run). P = 23,882 reproduced exactly: Wx 5,184; Uh 12,288; GRU biases 256; 4 expert heads x 339 = 1,356; value 89; sense
prediction 1,632; outcome 68; imagination 2,976; doubt 33. 18,156 act in a thought; 4,709 only in the update.

## FLOPs per thought (measured sparsity / dense bound)
- forward (GRU + heads, `b4k_gru`, `b4k_heads`): 28.1 k / 36.5 k (the recurrent product is 87-91%); 195 transcendentals.
- recognition of the other experts (`b4k_recog`): 1.6 k / 6.5 k.
- arbiter with force=1 (`ctl_add`; planner never runs): 1.5 k.
- update (`b4k_learn`, truncated BPTT over the full 48-thought window, recomputed forward, Adam over P): 5.02 M / 6.42 M per update;
  measured rate 0.3138 updates a thought (D every=3, EVO every=4, EVO lived 23.5% of thoughts) -> 1,574 k / 2,013 k a thought.
- self-imitation replay (silP 0.025; measured 0.0229 a thought): 112 k / 144 k.
- failure memory (key, one slot lookup, sector bias): about 0.1-0.15 k (estimate; nonzero sectors not measured).
- **total about 1.72 M FLOPs a thought measured, 2.20 M dense bound** (learning ~98%; acting alone ~31 k); about 3.9 k
  transcendentals a thought. Without self-imitation subtract 0.11-0.14 M.

## Memory per living agent
- mind block 845,112 B (with sil; 764,428 B without): weights, two Adam moments, mask, gradient scratch (5 x 95,528 B), window 20,160 B,
  self-imitation stretches 80,684 B, header/recognition/scratch 266,628 B. Saved mind 499,936 B with sil (419,252 B without).
- failure memory at slots=65,536: 44 B a slot = 2,883,584 B (the 8-B timestamp is allocated though unused at keep=1).
- arbiter + planner object (allocated by b4m_adopt even at force=1, never run): 1,460,560 B (heap delta).
- total about 5.19 MB an agent (3.73 MB without the unused planner object).

## Not determined
Peak RSS of one agent in isolation (the gym process peaks 10.4-10.8 MB, set by start-up); sparsity is the gym's (denser senses move the
total toward the dense bound); b4_exp counted as 1 (it is a ~20-op polynomial: ~+5% in primitive ops); the GPU path; D-alone lives.
