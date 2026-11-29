#!/usr/bin/env python3
"""Paper E8 (c): prototypical network (Snell et al. 2017, arXiv 1703.05175 s.3.1) as the like-for-like end-to-end baseline at our eye's 14 x 14 input.
Rule paper-e8 (native/findings/paper_e8.md). Same pixels as ours (28 x 28 file, 2 x 2 means at 14). Trained on Lake's BACKGROUND alphabets 0-24 only (the pool our eye
is raised on; alphabets 25-29 validate, never trained); rotation classes (each character x 0/90/180/270 degrees is a class) as Snell's; 60-way episodes, 5 query points
a class, the training shot matched to the test shot (1 and 5); Adam 1e-3 halved every 2,000 episodes; 12,000 episodes; the checkpoint with the best validation
(5-way, same shot, 400 fixed episodes on alphabets 25-29) is kept. Encoder: four blocks of 3x3 conv with 64 filters, batch norm, ReLU, then 2x2 max-pool;
at 14 x 14 the fourth pool is left out (14 -> 7 -> 3 -> 1 after three pools, a fourth would leave nothing): this is the one change, forced by the size.
Read on the Vinyals test classes (vinyals_test.bin, 1,692 rotated classes), 2,000 problems a cell, one query a class (as our read), Euclidean distance.
usage: paper-e8-protonet.py --bg background.bin --test vinyals_test.bin --side 14|28 --seed S --out FILE.json [--episodes 12000] [--eval-problems 2000]"""
import argparse, json, struct, hashlib, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--bg", required=True); ap.add_argument("--test", required=True); ap.add_argument("--side", type=int, default=14)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", required=True); ap.add_argument("--episodes", type=int, default=12000)
ap.add_argument("--eval-problems", type=int, default=2000); ap.add_argument("--shots", default="1,5"); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
def load(path):
    b = open(path, "rb").read(); assert b[:4] == b"OMG1"; nA, nC, per, side = struct.unpack("<4i", b[4:20]); al = np.frombuffer(b, "<i4", nC, 20)
    px = np.frombuffer(b, np.uint8, nC * per * side * side, 20 + 4 * nC).reshape(nC, per, side, side); return al, px, hashlib.sha256(b).hexdigest()[:16]
def shrink(x, side):  # x: (..., 28, 28) float 0..1
    return x if side == 28 else x.reshape(*x.shape[:-2], side, 2, side, 2).mean((-3, -1)) if side == 14 else None
def block(i, o, pool): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), *( [nn.MaxPool2d(2)] if pool else []))
def encoder(side): return nn.Sequential(block(1, 64, 1), block(64, 64, 1), block(64, 64, 1), block(64, 64, side == 28), nn.Flatten())
def embed(net, x): return net(x.reshape(-1, 1, x.shape[-2], x.shape[-1]))
def episode_logits(net, sup, qry):  # sup (N,K,S,S) qry (N,Q,S,S) -> logits (N*Q, N): query rows class-major
    N, K = sup.shape[:2]; zs = embed(net, sup).reshape(N, K, -1); zq = embed(net, qry); return -torch.cdist(zq, zs.mean(1)) ** 2
torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.RandomState(a.seed)
al, px, shb = load(a.bg); tal, tpx, sht = load(a.test)
keep = np.where(al <= 24)[0]; val = np.where((al >= 25) & (al <= 29))[0]
def tens(p): return shrink(torch.from_numpy(p.astype(np.float32) / 255.).to(dev), a.side)
def rots(X): return torch.stack([torch.rot90(X, r, (-2, -1)) for r in range(4)], 1).reshape(-1, *X.shape[1:])  # class id = char * 4 + rot
TR = rots(tens(px[keep])); VA = rots(tens(px[val])); TE = tens(tpx)  # TE: already the 1,692 rotated classes
def draw(X, N, K, Q, g):  # g: torch CPU generator; N distinct classes, K support + Q query drawings each, all distinct
    cl = torch.randperm(X.shape[0], generator=g)[:N]; pm = torch.rand(N, 20, generator=g).argsort(1)[:, :K + Q]; im = X[cl.to(dev)[:, None], pm.to(dev)]
    return im[:, :K], im[:, K:]
def val_acc(net, K):
    net.eval(); g = torch.Generator().manual_seed(777); ok = 0
    with torch.no_grad():
        for _ in range(400): s, q = draw(VA, 5, K, 1, g); ok += (episode_logits(net, s, q).argmax(1).cpu() == torch.arange(5)).sum().item()
    net.train(); return ok / 2000
res = {"side": a.side, "seed": a.seed, "episodes": a.episodes, "bg_sha": shb, "test_sha": sht, "train_chars": int(len(keep)), "cells": {}, "train": {}}
for K in [int(k) for k in a.shots.split(",")]:
    torch.manual_seed(a.seed * 100 + K); net = encoder(a.side).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); sch = torch.optim.lr_scheduler.StepLR(opt, 2000, 0.5)
    best, bst = -1, None; t0 = time.time(); g = torch.Generator().manual_seed(a.seed * 1000 + K)
    for ep in range(1, a.episodes + 1):
        s, q = draw(TR, 60, K, 5, g); lg = episode_logits(net, s, q); y = torch.arange(60, device=dev).repeat_interleave(5)
        loss = F.cross_entropy(lg, y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if ep % 500 == 0:
            v = val_acc(net, K)
            if v > best: best = v; bst = {k: t.clone() for k, t in net.state_dict().items()}; bep = ep
            print(f"shot {K} ep {ep} loss {loss.item():.4f} val {v:.4f} best {best:.4f}@{bep} {time.time()-t0:.0f}s", flush=True)
    net.load_state_dict(bst); net.eval(); res["train"][str(K)] = {"best_val": best, "best_episode": bep}
    for way in (5, 20):
        # a fresh generator per cell and shot, the same problems for every seed
        g = torch.Generator().manual_seed(910000 + way * 10 + K); acc = []
        with torch.no_grad():
            for _ in range(a.eval_problems):
                s, q = draw(TE, way, K, 1, g); acc.append((episode_logits(net, s, q).argmax(1).cpu() == torch.arange(way)).float().mean().item())
        acc = np.array(acc); res["cells"][f"{way}_{K}"] = {"right": float(acc.mean()), "se": float(acc.std(ddof=1) / np.sqrt(len(acc))), "problems": len(acc)}
        print(f"TEST way {way} shot {K} side {a.side} seed {a.seed}: right {acc.mean():.4f} se {acc.std(ddof=1)/np.sqrt(len(acc)):.4f}", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
