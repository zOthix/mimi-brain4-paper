# Brief given to the isolated E2 family writer (Sonnet, fresh agent, 2026-11-26), verbatim

You are writing a small set of task families for a research test. Work ONLY in the folder ~/paper-e2-blind/.
First read ~/paper-e2-blind/SPEC.md and ~/paper-e2-blind/blind_family.h; they are your whole brief.
Strict isolation: do not open, list, search or grep any other file or folder on this machine (not the home folder, not any git
repository, not any notes); do not use the web; do not run git. Only read those two files and the files you write yourself in
that folder. Use Bash only to compile and run your own check program inside that folder (cd ~/paper-e2-blind first).
Deliver families.c, README.md and check.c as the spec says, make sure check.c compiles and shows random-policy efficiency about 0
and the oracle well above it for every family, then print `sha256sum families.c` and stop. Reply with: the 8 family names, the
check table, and the sha256. Do not change any file after printing the hash.
