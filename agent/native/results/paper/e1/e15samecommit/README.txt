E15 same-commit repeat (paper lead #5, 2026-11-27): job 2781, laptop RTX 3080 GPU, $0, 1236 s.
Re-raising of seed 460000 by native/gym/meta5-hold.sh raise e15sc 460000 at fe91d643 (the original raising's commit; detached
worktree paper-e15sc on lab-server), threads 6 (original: unknown, laptop nproc 16).
sha256 e15sc.b4  e1d611bcb241d6c327a199faaf1df4e8931fd160320dbf69e35cb9d488f96a67
original         7f3e1ffddc0841a2389e2195fef888c979fa057477bedb3acf4898de5791f8cc (native/minds/v4_meta3_s2.b4)
-> DIFFERS. Curves part from round 0: mean_eff 0.1423 (original 0.0309; frozen-core laptop repeat 0.0431; T4 0.0274).
Last round efficiency 0.916 (original 0.854). So the earlier DIFFERS (2780) was NOT only a code change: GPU raising is not
repeatable run to run at one commit on one GPU (thread count not isolated).
