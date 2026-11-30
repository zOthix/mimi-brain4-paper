# Provenance

This repository is a fresh copy, not the research repository's history. Each snapshot folder was copied unchanged
(apart from the release edits listed below) from the commit named here. Commit hashes refer to the authors' private
research repository; rules were committed there before the runs they govern, and the authors can show that history to
editors and reviewers on request.

| folder | source commit | branch | experiments |
|---|---|---|---|
| `agent/` | 7d8fdd1ec841b9cf06f438c70471edf7c8658e02 | paper-e1 (core = e002b2bc, the headline commit, + scripts) | E1, E2, E5, E11, E15 |
| `agent-current/` | 246b2e93d5ecdfc5fa0e80f0a0beabceffe3db65 | paper-e1-cur | E1-CURRENT |
| `baselines/` | d8ff28c1ca55f858c1edcda595496cbdcb82627f | paper-e34 | E2 baseline scores, E3, E4, R1, R2 |
| `matches/` | b3ba2ba3823c8a0d932382c74cfff65e2cd0165c | paper-e6-stack (core 04aa8bb3) | E6 cell c, R3 |
| `matches/` (E6 rule, scripts of cells a/b, verdict, results e6-lib, e6-table3) | ec20f05d611a411d3d565fc4b5ff6a647ea7f053 | paper-e6 | E6 |
| `matches/native/results/fight/e6-rt` | dc424c7383bc71e0dd2a9fd69df236b060b35092 | paper-e6-rt | E6 cell d |
| `matches/native/results/fight/e6-port` | 7536bd2066774cc5993bb027c06ac28bd28dbbda | paper-e6-port | E6 cell e |
| `matches/cores/cell-a-b_paper-e6_95bb84d0.patch` | 95bb84d0e9bf0d86f7e9adbc1ac5cb388b81be07 | paper-e6 core | E6 cells a, b |
| `matches/cores/cell-d_paper-e6-rt.patch` | dc424c73 (core 6c958b60) | paper-e6-rt | E6 cell d |
| `matches/cores/cell-e_paper-e6-port.patch` | 7536bd20 (core 14ce7422) | paper-e6-port | E6 cell e |
| `fewshot/` | fc0817a1d13040b2cee478b214ea94d7624b471f | paper-e8 | E8 |
| `fewshot/native/results/paper/e8/i1..i3` | job outputs of commit 91048103 (`commit.txt` in each folder) | paper-e8 | E8 |
| `xland/` | a8b0f04c7f1347eeaadf0149d74b3b0dece4605a | paper-e9c | E9c |
| `rules/p0-runplan.md` | e438bb771b811c20835c0eec4db15c1509c226cd | paper-2026-11 | pre-registration plan |
| `figures/` | ec9ba2a497c20d3623407ce69d98012d93d64f2c | paper-rewrite-2026-11-27 | figures |
| `followup-fmem2/` | cd37138abc6ac1a5dce512ebd30a7d141440fdb3 | playmix-brain4-fmem2 (rule and switches 52185791, verdict 07b3b7a3; lives of jobs 3615-3620) | follow-up of Section 7.4 (not pre-registered in the paper's plan; own rule `fmem2`) |

The patches in `matches/cores/` turn `matches/native` (src, fight, gym, CMakeLists.txt) into the core of that cell:
`cp -r matches cell-d && cd cell-d && git apply cores/cell-d_paper-e6-rt.patch` (or `patch -p1`).

## Release edits (no numerical code changed)

1. Only the paths each experiment needs were copied. The research repository also holds a game engine and other
   research lines; those files are not part of the paper and were left out. `native/CMakeLists.txt` was filtered
   mechanically to drop the targets that build them (the libbrain4, GPU, gym and tool targets are unchanged).
2. Host names, user names and absolute home paths in notes, logs and scripts were replaced by neutral labels
   (`lab-server`, `aws-host-N`, `host-laptop`, `job-runner`, `jobq`, `<worktree:NAME>/`, `~/`). Folder names that carried an AWS
   private host name were renamed the same way.
3. Three baseline verdict scripts (`paper_e3.py`, `paper_r1_verdict.py`, `paper_r2.py`) read the agent's verdict
   files with `git show origin/paper-e1:...`; they now read the same files from `../agent/`.
4. Large binaries left out are listed in the README ("Not included").
5. `followup-fmem2/` holds only the follow-up's files (not a full core snapshot); `brain4_pmath.h` is the copy already in
   `agent-current/`; `native/findings/brain_v4_failmem-s17.md` is section 17 of the lab notes `brain_v4_failmem.md`; the
   E1-CURRENT minds are not duplicated (hashes only).
