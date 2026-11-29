#!/usr/bin/env python3
"""The fixed sight encoder for fice.py: PCA of grey 48x32 frames, fitted on frames alone (no state, no reward).
usage: fice_fit.py out.npz collected.npz [collected.npz ...]   (collected: fice.py --collect)
Prints the variance kept and, as a check only, how well a straight-line readout of the first K features gives where the two
fighters are (R2 on the last fifth of each file's frames; the readout is not kept or used)."""
import sys
import numpy as np

K = 32
out, files = sys.argv[1], sys.argv[2:]
X, L, split = [], [], []
for f in files:
    z = np.load(f); fr = z["frames"].reshape(len(z["frames"]), -1).astype(np.float32) / 255.0
    X.append(fr); L.append(z["labels"].astype(np.float32)); n = len(fr); split.append(np.arange(n) >= int(n * 0.8))
X, L, test = np.concatenate(X), np.concatenate(L), np.concatenate(split)
mean = X[~test].mean(0); U, S, Vt = np.linalg.svd(X[~test] - mean, full_matrices=False)
comp = Vt[:K]; proj = (X - mean) @ comp.T; scale = proj[~test].std(0) + 1e-6
np.savez(out, mean=mean.astype(np.float32), comp=comp.astype(np.float32), scale=scale.astype(np.float32))
var = (S ** 2) / (S ** 2).sum()
print("frames %d (fit %d, check %d); variance kept: 5 %.3f  13 %.3f  32 %.3f" % (len(X), (~test).sum(), test.sum(), var[:5].sum(), var[:13].sum(), var[:32].sum()))
Z = np.clip(proj / scale, -3, 3)
names = ["my x", "my y", "their x", "their y", "my hp", "their hp"]
for k in (5, 13, 32):
    A = np.c_[Z[:, :k], np.ones(len(Z))]; r2 = []
    for j in range(6):
        w = np.linalg.lstsq(A[~test].T @ A[~test] + 1e-3 * np.eye(k + 1), A[~test].T @ L[~test, j], rcond=None)[0]
        e = L[test, j] - A[test] @ w; r2.append(1 - e.var() / (L[test, j].var() + 1e-9))
    print("K %2d  R2: " % k + "  ".join("%s %.2f" % (n, v) for n, v in zip(names, r2)))
