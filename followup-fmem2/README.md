# Follow-up: revised failure memory (failure memory v2), Section 7.4 and Supplement S18

This folder holds what the paper's follow-up reports and nothing else. The follow-up was run **after** all pre-registered
runs of the paper had been read, on a later core; it is not a confirmatory result. Original branch and commit: see
`PROVENANCE.md` (branch `playmix-brain4-fmem2`, commit cd37138a).

| path | what |
|---|---|
| `native/src/brain4_fmem.h` | the failure memory with the v2 switches `sa` (the weight of a "nothing changed" write learned from the agent's own counts), `pc` (paid outcomes stored where an action's outcome is chancy) and `ad` (every output leaned); each switch at 0 gives the store as before, bit for bit |
| `native/src/brain4_pmath.h` | the portable math header the store includes (same as `agent-current/`) |
| `native/tests/b4_fmem2_probe.c` | unit probe of the three switches |
| `native/gym/fmem2.sh` | the runner used for the lives (probe, bit checks, lives per suite/arm/mind/block, verdict) |
| `native/gym/fmem2-verdict.py` | the verdict reader of rule `fmem2` (standard library only) |
| `native/findings/brain_v4_failmem-s17.md` | the rule and prediction (written before any life), the amendment made before the full read, and the reads (section 17 of the lab notes) |
| `native/results/fmem2/blind/{nofm,fm,sa,pc,ad,saad}/` | blind-family lives (8 sealed families), minds c1-c6 x blocks 8710000, 8720000, 8730000 |
| `native/results/fmem2/ho/{saad,pc}/` | held-out-family lives (10 families), same minds and blocks |
| `native/results/fmem2/e1cur/{fm,nofm}/` | the E1-CURRENT held-out lives reused as the `fm`/`nofm` baselines (identical to `agent-current/native/results/paper/e1cur/`) |
| `native/results/fmem2/minds/*.sha256` | hashes of the six minds (E1-CURRENT c1-c6, in `agent-current/native/results/paper/e1cur/`) |
| `native/results/fmem2/verdict-fm2full.txt` | the committed verdict (6 minds x 3 blocks) |

Arms: `nofm` no failure memory, `fm` the original memory, `sa`/`pc`/`ad` one switch each, `saad` = `sa`+`ad` (the
candidate named in the amended rule before the full read). `all` (all three switches) has no full-read files, so the
verdict prints it as missing.

## Reproduce the verdict (seconds, no training)

```bash
cd followup-fmem2
python3 native/gym/fmem2-verdict.py
```

Expected (and committed in `native/results/fmem2/verdict-fm2full.txt`):

- blind families, pooled score: `fm` 0.0626 (0.063), `saad` 0.1178 (0.118), `nofm` 0.0668;
  `BLIND saad - fm +0.0552 (se 0.0017)`
- held-out families: `fm` 0.4580, `saad` 0.4594; `HO saad - fm score +0.0015 (se 0.0019)`, maze +0.0037 (se 0.0021),
  detour -0.0031 (se 0.0205)
- `VERDICT PASS fmem2 blind +0.0552 (se 0.0017) held-out +0.0015 (se 0.0019) maze +0.0037 (0.0021) detour -0.0031 (0.0205)`

The committed file was printed with Python 3.11. With Python 3.12 or later one per-family table cell (`fm`, cuecorner)
prints 0.001 instead of 0.002, because `sum()` over floats became compensated in Python 3.12; every score, difference and
the VERDICT line are identical.

The probe builds on its own: `cc -O2 -I native/src native/tests/b4_fmem2_probe.c -lm -o b4_fmem2_probe && ./b4_fmem2_probe`
(ends `PASS fmem2-probe (0 failed)`).

## Re-running the lives

`fmem2.sh` was run inside the full research core at the commit in `PROVENANCE.md` (the E1-CURRENT core line with later bug
fixes and the 8 sealed blind families), which is not released as a separate snapshot here; it needs that core's `native/`
tree (`meta5-toolcause.sh`, `b4-recommended.sh`, the gym and CMake targets). The minds go in
`native/results/fmem2/minds/` (copy `c1.b4`..`c6.b4` from `agent-current/native/results/paper/e1cur/` and check the
hashes). Per mind: `native/gym/fmem2.sh mind c1` (about 50 min on 16 threads), then `native/gym/fmem2.sh verdict`.
The full core at that commit is available to the editor and reviewers on request.
